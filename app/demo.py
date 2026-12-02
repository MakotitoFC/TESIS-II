"""Demostracion de extremo a extremo (datos SINTETICOS, provenance 'simulado'): entrena, evalua, explica, simula, genera el informe y las plantillas.

Sirve para comprobar que el motor funciona instalado. Los resultados NO tienen valor cientifico; las plantillas salen rotuladas como demostracion.
"""
import json
import time
from pathlib import Path

from .core.config import get_config, path_of
from .core.db import init_db


def _write(path: Path, obj):
    path.mkdir(parents=True, exist_ok=True)
    (path / "cfg.json").write_text(json.dumps(obj), "utf-8")
    return str(path / "cfg.json")


def _quiet(fn, *a, **k):
    """Ejecuta un modulo sin imprimir sus lineas internas de progreso (la demostracion muestra solo los pasos)."""
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def run_demo(say=print, with_torch=None) -> dict:
    from .ml import evaluate, explain, train
    from .report import articles, build
    from .services import ingest
    from .services.synth import make_synthetic
    from .sim import run as sim_run
    from .sim import site as site_mod

    t0 = time.time()
    torch_ok = with_torch if with_torch is not None else bool(__import__("importlib").util.find_spec("torch"))
    paths = {k: str(path_of(k)) for k in ("db", "data_processed", "runs")}
    runs = path_of("runs")
    init_db()
    say("1/7 datos sinteticos (2 estaciones, 240 dias; provenance simulado)")
    clean, log = ingest.clean_and_standardize(make_synthetic(n_days=240, stations=2))
    ds_id = ingest.save_dataset(clean, "DEMO", "generador interno (solo demostracion)", "n/a", log, provenance="simulado")
    models = [("rf", 4), ("xgb", 4)] + ([("lstm_attn", 8)] if torch_ok else [])
    ids = {}
    for m, stride in models:
        say(f"2/7 entrenando {m} (modo rapido)")
        rid = f"demo_{m}"
        rd = runs / rid
        rd.mkdir(parents=True, exist_ok=True)
        _quiet(train.main, _write(rd, {"run_id": rid, "run_dir": str(rd), "dataset_id": ds_id, "model": m, "depth": "sm_10", "quick": True, "trials": 2, "stride": stride, "paths": paths}))
        ids[m] = rid
    say("3/7 evaluacion en la particion de prueba")
    evd = runs / "eval_demo"
    _quiet(evaluate.main, _write(evd, {"eval_id": "demo", "out_dir": str(evd), "runs_dir": str(runs), "run_ids": list(ids.values()), "dataset_id": ds_id, "paths": paths}))
    say("4/7 explicabilidad (importancia por permutacion)")
    exd = runs / "explain_demo"
    _quiet(explain.main, _write(exd, {"explain_id": "demo", "out_dir": str(exd), "runs_dir": str(runs), "run_id": ids["rf"], "dataset_id": ds_id, "paths": paths}))
    say("5/7 simulacion del riego (FAO-56, MPC e hibridos; modo rapido)")
    site = site_mod.build_site("Demo", "dataset DEMO", site_mod.climate_from_dataset(ds_id, "SINT-1", -14.0), -14.0, -75.7, "tomate", {"sand": 40, "clay": 20}, None, None, 0.9)
    smd = runs / "sim_demo"
    scn = [{"climate": "normal", "quota_factor": 1.0}, {"climate": "arido", "quota_factor": 0.6}, {"climate": "arido", "quota_factor": 0.6, "sensor_noise": 0.02, "delay_h": 6}]
    _quiet(sim_run.main, _write(smd, {"sim_id": "demo", "out_dir": str(smd), "site_id": site["site_id"], "scenarios": scn, "mpc_mode": "fast", "hybrids": ["xgb_ga"] + (["mpc_lstm"] if torch_ok else []),
                              "cal_factor": 1.2, "seed": 42, "imin": 0.5, "imax": 4.0, "quota_mm_day": None, "kwh_m3": 0.4, "price_kwh": 0.12, "paths": paths}))
    say("6/7 informe (Word, PDF, Excel y figuras a 600 DPI)")
    rp = runs / "report_demo"
    _quiet(build.main, _write(rp, {"report_id": "demo", "out_dir": str(rp), "runs_dir": str(runs), "eval_id": "demo", "explain_ids": ["demo"], "sim_ids": ["demo"], "formats": ["docx", "pdf", "xlsx"], "paths": paths}))
    say("7/7 plantillas del articulo (formato Ingeniare)")
    out = Path(get_config()["paths"].get("entregables", "entregables"))
    out = (path_of("runs").parent / out) if not out.is_absolute() else out
    art = articles.generate(runs, out, eval_id="demo", sim_id="demo", explain_ids=["demo"])
    return {"segundos": round(time.time() - t0, 1), "dataset": ds_id, "informe": str(rp), "plantillas": str(out), "articulos": art}
