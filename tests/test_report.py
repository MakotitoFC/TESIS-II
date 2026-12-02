import json

import pytest

for m in ("pandas", "sklearn", "xgboost", "optuna", "matplotlib", "docx", "openpyxl", "reportlab", "PIL"):
    pytest.importorskip(m)

from app.core.config import get_config
from app.core.db import init_db
from app.ml import evaluate, explain, train
from app.report import build
from app.services import ingest
from app.services.synth import make_synthetic


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rep")
    cfg = get_config()
    old = dict(cfg["paths"])
    cfg["paths"].update({"db": str(tmp / "t.sqlite"), "data_processed": str(tmp / "proc"), "runs": str(tmp)})
    init_db()
    clean, log = ingest.clean_and_standardize(make_synthetic(n_days=240, stations=2))
    ds_id = ingest.save_dataset(clean, "demo", "test", "n/a", log, provenance="simulado")
    paths = dict(cfg["paths"])
    for model in ("rf", "xgb"):
        rd = tmp / f"t{model}"
        rd.mkdir()
        (rd / "cfg.json").write_text(json.dumps({"run_id": f"t{model}", "run_dir": str(rd), "dataset_id": ds_id, "model": model, "depth": "sm_10",
                                                 "quick": True, "trials": 1, "stride": 4, "paths": paths}))
        train.main(str(rd / "cfg.json"))
    ev = tmp / "eval_e1"
    ev.mkdir()
    (ev / "cfg.json").write_text(json.dumps({"eval_id": "e1", "out_dir": str(ev), "runs_dir": str(tmp), "run_ids": ["trf", "txgb"], "dataset_id": ds_id, "paths": paths}))
    evaluate.main(str(ev / "cfg.json"))
    ex = tmp / "explain_x1"
    ex.mkdir()
    (ex / "cfg.json").write_text(json.dumps({"explain_id": "x1", "out_dir": str(ex), "runs_dir": str(tmp), "run_id": "trf", "dataset_id": ds_id, "paths": paths}))
    explain.main(str(ex / "cfg.json"))
    out = tmp / "report_p1"
    out.mkdir()
    (out / "cfg.json").write_text(json.dumps({"report_id": "p1", "out_dir": str(out), "runs_dir": str(tmp), "eval_id": "e1", "explain_ids": ["x1"],
                                              "formats": ["docx", "pdf", "xlsx"], "paths": paths}))
    build.main(str(out / "cfg.json"))
    yield out
    cfg["paths"].update(old)


@pytest.fixture(scope="module")
def sim_report(pipeline):
    """Simulacion (2 escenarios, ambos hibridos) + informe combinado con ML + informe solo de simulacion."""
    pytest.importorskip("torch")
    from app.sim import run as sim_run
    from app.sim import site as site_mod

    tmp = pipeline.parent
    cfg = get_config()
    paths = dict(cfg["paths"])
    ds_id = json.loads((tmp / "eval_e1" / "cfg.json").read_text())["dataset_id"]
    site = site_mod.build_site("Demo", "dataset", site_mod.climate_from_dataset(ds_id, "SINT-1", -14.0), -14.0, -75.7, "tomate", {"sand": 40, "clay": 20}, None, None, 0.9)
    sd = tmp / "sim_s1"
    sd.mkdir()
    (sd / "cfg.json").write_text(json.dumps({"sim_id": "s1", "out_dir": str(sd), "site_id": site["site_id"], "mpc_mode": "fast", "hybrids": ["xgb_ga", "mpc_lstm"], "cal_factor": 1.2, "seed": 3,
                                             "scenarios": [{"climate": "normal", "quota_factor": 1.0}, {"climate": "normal", "quota_factor": 0.6}], "imin": 0.5, "imax": 4.0,
                                             "quota_mm_day": None, "kwh_m3": 0.4, "price_kwh": 0.12, "paths": paths}))
    sim_run.main(str(sd / "cfg.json"))
    res = {}
    for name, extra in (("both", {"eval_id": "e1", "explain_ids": ["x1"]}), ("simonly", {"eval_id": None, "explain_ids": []})):
        o = tmp / f"report_{name}"
        o.mkdir()
        (o / "cfg.json").write_text(json.dumps({"report_id": name, "out_dir": str(o), "runs_dir": str(tmp), "sim_ids": ["s1"], "formats": ["docx", "pdf", "xlsx"], "paths": paths, **extra}))
        build.main(str(o / "cfg.json"))
        res[name] = o
    return res


def _text(path):
    from docx import Document
    d = Document(path)
    return "\n".join(p.text for p in d.paragraphs), d


def test_combined_report_has_simulation_section_with_honest_reading(sim_report):
    import re
    txt, d = _text(sim_report["both"] / "informe.docx")
    assert "SIMULACIÓN DEL RIEGO (FAO-56, MPC E HÍBRIDOS)" in txt and "Resultados simulados (provenance: simulado)" in txt
    assert "ajustados" in txt and "Resumen por condición" in txt and "XGBoost + AG" in txt and "MPC + LSTM-Attention" in txt  # lectura honesta incl. hibridos y resumen por condicion
    assert "Riego ajustado (mm)" in " ".join(c.text for t in d.tables for c in t.rows[0].cells)  # se muestra bruto Y ajustado
    nums = sorted({int(n) for n in re.findall(r"Tabla (\d+)\.", txt)})
    assert nums == list(range(1, max(nums) + 1))  # numeracion continua entre ML y simulacion
    figs_ = sorted({int(n) for n in re.findall(r"Figura (\d+)\.", txt)})
    assert figs_ == list(range(1, max(figs_) + 1))
    man = json.loads((sim_report["both"] / "manifest.json").read_text("utf-8"))
    assert "simulado" in man["provenance"] and any(f.startswith("figures/fig_sim0_") for f in man["files"])
    cells = " ".join(c.text for t in d.tables for r in t.rows for c in r.cells)
    assert "Sobre-riego del calendario (SUPUESTO)" in cells and "Entrenamiento de los híbridos" in txt


def test_manuscript_comparison_never_backs_the_manuscript_numbers(sim_report):
    from openpyxl import load_workbook
    wb = load_workbook(sim_report["both"] / "tablas.xlsx")
    cells = [str(c.value) for ws in wb for row in ws.iter_rows() for c in row if c.value]
    allv = " ".join(cells)
    assert "Cifras del manuscrito frente a las de la simulación" in allv and "no comparable" in allv
    assert any("NO respalda esta cifra" in c for c in cells) and any("SIN RESPALDO" in c for c in cells)  # comparables -> 'NO respalda'; de campo -> 'SIN RESPALDO'
    claims = [r for ws in wb for r in ws.iter_rows(values_only=True) if r and r[0] and "MEDIDO 32,4" in str(r[0])]
    assert claims and "SIN RESPALDO" in str(claims[0][1])  # el ahorro medido jamas sale de una simulacion
    v = json.loads((sim_report["both"] / "valores_manuscrito.json").read_text("utf-8"))
    assert v["simulacion"] and all(x["provenance"] == "simulado" for x in v["simulacion"])
    s0 = v["simulacion"][0]
    assert {"mpc", "xgb_ga", "mpc_lstm"} <= set(s0["ahorro_pct"]["umbral"]) and s0["lectura"]  # ahorro frente al umbral siempre presente


def test_simulation_only_report_has_no_ml_sections_and_stays_simulated(sim_report):
    txt, d = _text(sim_report["simonly"] / "informe.docx")
    assert "Resultados de la simulación del riego" in txt and "SIMULADOS (provenance «simulado»)" in txt and "VALORES PARA EL MANUSCRITO" in txt
    assert "Validación cruzada anidada" not in txt and "Evaluación en la partición de prueba" not in txt  # sin secciones de ML
    man = json.loads((sim_report["simonly"] / "manifest.json").read_text("utf-8"))
    assert man["provenance"] == "simulado" and "informe.pdf" in man["files"] and (sim_report["simonly"] / "informe.pdf").read_bytes()[:4] == b"%PDF"
    from PIL import Image
    im = Image.open(sim_report["simonly"] / "figures" / "fig_sim0_ahorro.png")
    assert round(im.info["dpi"][0]) == 600


def test_article_templates_follow_ingeniare_and_reuse_no_unbacked_numbers(sim_report, tmp_path):
    from docx import Document
    from app.report import articles
    res = articles.generate(sim_report["both"].parent, tmp_path / "ent")
    assert set(res) == {"plantilla.docx", "plantilla mejorada.docx"}
    for name, v in res.items():
        au = v["auditoria"]
        assert au["cumple"], (name, [k for k, ok in au["checks"].items() if not ok])  # papel Carta, Calibri, titulos, resumen <= 250, sin cifras sin respaldo...
        assert au["paginas_estimadas"] <= 25 and au["referencias"] <= 50 and au["campos_por_completar"] >= 8 and au["tablas"] >= 4 and au["figuras"] >= 3
        assert max(v["palabras_resumen"]) <= 250
    p, m = res["plantilla.docx"]["auditoria"], res["plantilla mejorada.docx"]["auditoria"]
    assert m["palabras"] > p["palabras"] and m["tablas"] >= p["tablas"] and m["referencias"] >= p["referencias"]  # la mejorada es mas completa
    base = Document(tmp_path / "ent" / "plantilla.docx")
    txt_b = "\n".join(x.text for x in base.paragraphs)
    txt_m = "\n".join(x.text for x in Document(tmp_path / "ent" / "plantilla mejorada.docx").paragraphs)
    for t in ("2.1 Balance hídrico", "2.4 Estrategias de riego", "3.5 Resiliencia"):
        assert t in txt_b and t in txt_m
    for t in ("2.5 Protocolo de validación", "2.7 Arquitectura de software", "3.6 Evaluación estadística", "3.7 Híbridos", "LIMITACIONES Y AMENAZAS", "DISPONIBILIDAD DE DATOS Y CÓDIGO"):
        assert t in txt_m and t not in txt_b  # solo la mejorada trae la estructura ampliada
    # regla de Ingeniare: la 'Fuente' va ENCIMA de cada figura y la leyenda debajo
    body, n_fig = base.paragraphs, 0
    for i, par in enumerate(body):
        if "graphicData" in par._p.xml:
            n_fig += 1
            assert body[i - 1].text.startswith("Fuente:") and body[i + 1].text.startswith("Figura "), (body[i - 1].text[:40], body[i + 1].text[:40])
    assert n_fig >= 3
    assert any(r.font.superscript and r.text.startswith("(") for par in body for r in par.runs)  # citas en superindice entre parentesis
    assert "BORRADOR" in base.sections[0].header.paragraphs[0].text and "simulado" in base.sections[0].header.paragraphs[0].text  # rotulo de demostracion
    assert "provenance: simulado" in " ".join(par.text for par in body)  # cada fuente declara el origen de los datos
    assert "36,8" not in txt_b.split("NOTAS PARA EL AUTOR")[0] and "171 ms" not in txt_m.split("NOTAS PARA EL AUTOR")[0]  # cifras de campo del borrador original: solo en las notas


def test_report_api_requires_something_and_valid_references(pipeline):
    from fastapi.testclient import TestClient
    from app.main import app
    with TestClient(app) as c:
        assert c.post("/report/start", json={}).status_code == 422  # ni evaluacion ni simulacion
        assert c.post("/report/start", json={"explain_ids": ["x1"], "sim_ids": ["s1"]}).status_code == 422  # explicabilidad sin evaluacion
        assert c.post("/report/start", json={"sim_ids": ["nope"]}).status_code == 404
        assert c.post("/report/start", json={"sim_ids": ["../x"]}).status_code == 400
        assert c.get("/report").status_code == 200


def test_files_and_figures_600dpi(pipeline):
    from PIL import Image
    man = json.loads((pipeline / "manifest.json").read_text("utf-8"))
    assert {"informe.docx", "informe.pdf", "tablas.xlsx", "valores_manuscrito.json"} <= set(man["files"])
    pngs = list((pipeline / "figures").glob("*.png"))
    assert len(pngs) >= 4
    for p in pngs:
        im = Image.open(p)
        assert round(im.info["dpi"][0]) == 600 and im.size[0] >= 3700  # 6.3 in x 600 dpi
    assert (pipeline / "informe.pdf").read_bytes()[:4] == b"%PDF"


def test_word_follows_ingeniare_format_and_keeps_provenance(pipeline):
    from docx import Document
    from docx.shared import Inches, Pt
    d = Document(pipeline / "informe.docx")
    s = d.sections[0]
    assert s.page_width == Inches(8.5) and s.page_height == Inches(11)  # Carta
    assert d.styles["Normal"].font.name == "Calibri" and d.styles["Normal"].font.size == Pt(12)
    txt = "\n".join(p.text for p in d.paragraphs)
    assert "Tabla 1." in txt and "Figura 1." in txt and "Fuente:" in txt
    assert "provenance de los datos: simulado" in txt and "«simulado»" in txt  # la etiqueta no se oculta
    assert "Hallazgo:" in txt and "Implicación:" in txt and "Limitación:" in txt
    assert any(r.font.size == Pt(16) and r.bold for p in d.paragraphs for r in p.runs)  # titulo/secciones 16 pt
    assert len(d.tables) >= 8 and all(c.paragraphs[0].runs[0].bold for c in d.tables[0].rows[0].cells)  # encabezados en negrita


def test_manuscript_values_flag_unbacked_claims(pipeline):
    v = json.loads((pipeline / "valores_manuscrito.json").read_text("utf-8"))
    assert v["K_pliegues_externos"] >= 1 and v["B_bootstrap"] == 500 and v["provenance"] == "simulado"
    assert "permutación" in v["metodo_explicabilidad"]  # el manuscrito dice SHAP: se avisa de la diferencia
    from openpyxl import load_workbook
    wb = load_workbook(pipeline / "tablas.xlsx")
    assert wb.sheetnames[0] == "Resumen" and len(wb.sheetnames) >= 8
    allv = " ".join(str(c.value) for ws in wb for row in ws.iter_rows() for c in row if c.value)
    assert "SIN RESPALDO" in allv and "36,8" in allv  # cifras del manuscrito marcadas como no respaldadas
