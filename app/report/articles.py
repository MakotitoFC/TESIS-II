"""Reune los resultados del motor, genera las dos plantillas del articulo (Word) y las audita contra la guia de Ingeniare."""
import json
import re
from pathlib import Path

from . import article, figs

FORBIDDEN = ["36,8", "32,4", "171 ms", "2,4 ha", "93,1", "44,2", "2,1 temporadas", "240 msg"]  # cifras de campo del borrador original, sin respaldo


def _ld(p: Path):
    return json.loads(p.read_text("utf-8"), parse_constant=lambda c: None)


def _latest(runs_dir: Path, pat, ok=lambda r: True):
    cands = sorted((d for d in runs_dir.glob(pat) if (d / "results.json").exists()), key=lambda d: d.stat().st_mtime, reverse=True)
    for d in cands:
        r = _ld(d / "results.json")
        if ok(r):
            return d.name.split("_", 1)[1], r
    return None, None


def collect(runs_dir: Path, eval_id=None, sim_id=None, explain_ids=()):
    """Si no se indican ids se usan las corridas mas recientes (la simulacion terminada con mas escenarios y hibridos)."""
    runs_dir = Path(runs_dir)
    ev = _ld(runs_dir / f"eval_{eval_id}" / "results.json") if eval_id else _latest(runs_dir, "eval_*")[1]
    sm = None
    if sim_id:
        sm = _ld(runs_dir / f"sim_{sim_id}" / "results.json")
    else:
        done = [(len(r["scenarios"]), len(r.get("hybrids") or {}), d) for d in runs_dir.glob("sim_*") if (d / "results.json").exists() and (r := _ld(d / "results.json"))["status"] == "done"]
        if done:
            sm = _ld(max(done, key=lambda x: (x[0], x[1], x[2].stat().st_mtime))[2] / "results.json")
    runs, exs = [], []
    if ev:
        runs = [_ld(runs_dir / rid / "results.json") for rid in ev["runs"] if (runs_dir / rid / "results.json").exists()]
        ids = list(explain_ids) or [d.name.split("_", 1)[1] for d in sorted(runs_dir.glob("explain_*"), key=lambda d: d.stat().st_mtime, reverse=True)]
        exs = [x for x in (_ld(runs_dir / f"explain_{i}" / "results.json") for i in ids if (runs_dir / f"explain_{i}" / "results.json").exists()) if x["depth"] == ev["depth"]][:1]
    return {"ev": ev, "runs": runs, "ex": exs, "sm": sm}


def generate(runs_dir: Path, out_dir: Path, **ids):
    """Escribe plantilla.docx y plantilla mejorada.docx en out_dir. Devuelve las estadisticas y la auditoria de cada archivo."""
    out_dir, ctx = Path(out_dir), collect(runs_dir, **ids)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {}
    for variant, name in (("plantilla", "plantilla.docx"), ("mejorada", "plantilla mejorada.docx")):
        info = article.build_article(variant, ctx, out_dir / name, out_dir / f"_work_{variant}")
        res[name] = {**info, "auditoria": audit(out_dir / name)}
    return res


def audit(path: Path) -> dict:
    """Comprueba la guia de Ingeniare y que no se hayan colado las cifras sin respaldo del borrador original."""
    from docx import Document
    from docx.shared import Inches, Pt

    d = Document(path)
    s = d.sections[0]
    body = [p for p in d.paragraphs]
    txt = "\n".join(p.text for p in body)
    cut = txt.find("NOTAS PARA EL AUTOR")
    main = txt[:cut] if cut > 0 else txt
    h1 =[p.text for p in body if p.runs and p.runs[0].font.size == Pt(16) and p.runs[0].bold and p.text.isupper()]
    nums = lambda pat: sorted({int(n) for n in re.findall(pat, txt)})
    tabs, figs_ = nums(r"Tabla (\d+)\. "), nums(r"Figura (\d+)\. ")
    in_text_brackets = [m for m in re.findall(r"\[(\d{1,2})\]", main) if m]
    pages_est = round(len(main.split()) / 480 + len(figs_) * 0.45 + len(tabs) * 0.35 + 1.2, 1)
    abs_words = [len(re.findall(r"\S+", re.sub(r"\[Completar[^\]]*\]|\[To complete[^\]]*\]", "", t))) for t in (article.ABS_ES, article.ABS_EN)]
    checks = {
        "papel Carta": s.page_width == Inches(8.5) and s.page_height == Inches(11),
        "margenes de 1 in": all(abs(m.inches - 1) < 0.01 for m in (s.left_margin, s.right_margin, s.top_margin, s.bottom_margin)),
        "Calibri 12 pt": d.styles["Normal"].font.name == "Calibri" and d.styles["Normal"].font.size == Pt(12),
        "titulo 16 pt negrita": bool(body[0].runs) and body[0].runs[0].font.size == Pt(16) and body[0].runs[0].bold,
        "titulo en ingles 14 pt": bool(body[1].runs) and body[1].runs[0].font.size == Pt(14),
        "secciones 16 pt en mayusculas": all(x in h1 for x in ("INTRODUCCIÓN", "MATERIALES Y MÉTODOS", "RESULTADOS Y DISCUSIÓN", "CONCLUSIONES", "REFERENCIAS")),
        "subsecciones 14 pt": any(p.runs and p.runs[0].font.size == Pt(14) and p.text.startswith("2.1") for p in body),
        "tablas y figuras numeradas sin saltos": tabs == list(range(1, len(tabs) + 1)) and figs_ == list(range(1, len(figs_) + 1)),
        "citas en superindice (no entre corchetes en el texto)": not in_text_brackets or all(int(x) <= 60 for x in in_text_brackets) and any(r.font.superscript for p in body for r in p.runs),
        "resumen y abstract <= 250 palabras": all(w <= 250 for w in abs_words),
        "al menos 3 palabras clave": article.KW_ES.count(",") >= 2,
        "sin cifras de campo sin respaldo": not [f for f in FORBIDDEN if f in main],
        "referencias <= 50": len(re.findall(r"^\[\d+\] ", txt, flags=re.M)) <= 50,
        "encabezado de borrador": any("BORRADOR" in p.text for p in s.header.paragraphs),
    }
    return {"cumple": all(checks.values()), "checks": checks, "paginas_estimadas": pages_est, "limite_paginas": 25, "palabras": len(main.split()),
            "campos_por_completar": len(re.findall(r"\[(?:Completar|completar|To complete|Nombre|ORCID|Institución|Departamento|Ciudad|País|correo|día|mes|URL|fuente|sección|No se incluyeron|Insertar)[^\]]*\]", txt)),
            "tablas": len(tabs), "figuras": len(figs_), "imagenes": len(d.inline_shapes), "referencias": len(re.findall(r"^\[\d+\] ", txt, flags=re.M))}
