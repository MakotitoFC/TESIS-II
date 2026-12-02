"""Estudio Optuna (Fase 7) sobre la CV INTERNA del tramo de desarrollo. Nunca toca validacion, prueba ni pliegues externos.

La busqueda promedia >= 2 pliegues walk-forward (purga 72 h): la UI no puede saltarse la CV interna.
Escribe results.json de forma atomica tras cada ensayo (monitoreo en vivo) y registra los ensayos en SQLite.

Uso: python -m app.ml.tune --config runs/tune_<id>/cfg.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import psutil

from ..core.config import get_config
from ..core.db import connect
from . import cv
from . import space as space_mod
from .features import prepare
from .train import GAP_INNER_H, NN, dataset_provenance, emit, eval_h, fit_predict

NOTE = ("El espacio afinado se calcula con datos de desarrollo que incluyen los periodos de los pliegues externos de la Fase 2: "
        "usarlo como espacio de partida (no como valores fijos) mantiene la validacion anidada, pero puede dar una estimacion levemente optimista.")


def atomic_write(path: Path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cv.jsonable(obj), ensure_ascii=False), "utf-8")
    tmp.replace(path)


def main(cfg_path):
    cfg = json.loads(Path(cfg_path).read_text("utf-8"))
    get_config()["paths"].update(cfg.get("paths", {}))
    sysc, t0 = get_config(), time.time()
    out, tid, model, depth, quick = Path(cfg["out_dir"]), cfg["tune_id"], cfg["model"], cfg["depth"], cfg["quick"]
    ctx = {"seed": cfg["seed"], "n_jobs": sysc["resources"]["n_jobs"], "quick": quick}
    if model in NN:
        try:
            import torch  # noqa: F401
        except ImportError:
            emit(stage="error", msg="Falta PyTorch (CPU) para LSTM/LSTM-Attention")
            raise SystemExit(2)
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        space = space_mod.validate_space(model, cfg["space"]) if cfg.get("space") else space_mod.default_space(model, quick)
    except ValueError as e:
        emit(stage="error", msg=f"espacio de busqueda invalido: {e}")
        raise SystemExit(2)

    from ..services.ingest import load_dataset
    try:
        prep = prepare(load_dataset(cfg["dataset_id"]), depth, sysc["time"]["horizons_h"], sysc["time"]["window_h"], stride=cfg["stride"])
    except ValueError as e:
        emit(stage="error", msg=str(e))
        raise SystemExit(2)
    part = cv.partition(prep.total_h, sysc["splits"]["dev"], sysc["splits"]["val"], sysc["time"]["gap_h"])
    dev = cv.dev_idx(prep.ot, part)
    inner, _ = cv.wf_folds(prep.ot, dev, float(prep.ot[dev].min()), float(prep.ot[dev].max()), sysc["splits"]["inner_folds"] + 1, GAP_INNER_H, min_tr=40, min_va=15)
    if len(inner) < 2:
        emit(stage="error", msg=f"Datos insuficientes: la CV interna requiere >= 2 pliegues validos (hay {len(inner)})")
        raise SystemExit(2)
    hs = prep.eval_horizons
    h_obj = 24 if 24 in hs else hs[0]

    def score_of(ev):
        return float(ev[h_obj]["rmse"]) if cfg["metric"] == "rmse_24" else float(np.mean([m["rmse"] for m in ev.values()]))

    sampler = optuna.samplers.RandomSampler(seed=cfg["seed"]) if cfg["sampler"] == "random" else optuna.samplers.TPESampler(seed=cfg["seed"])
    pruner = (optuna.pruners.HyperbandPruner(min_resource=1, max_resource=len(inner), reduction_factor=3) if cfg["pruner"] == "hyperband"
              else optuna.pruners.MedianPruner(n_startup_trials=2))
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
    prov = dataset_provenance(cfg["dataset_id"])
    con = connect()
    with con:
        con.execute("INSERT OR REPLACE INTO runs(id,kind,model,status,config_json,started_at) VALUES(?,?,?,?,?,datetime('now'))",
                    (tid, "tune", model, "running", json.dumps(cfg)))

    def objective(trial):
        p, sc = space_mod.suggest_from_space(trial, space), []
        for j, g in enumerate(inner):
            P, _ = fit_predict(model, p, prep, g["train"], g["val"], ctx, es_val=g["val"])
            sc.append(score_of(eval_h(prep, g["val"], P)))
            trial.report(float(np.mean(sc)), j)
            if trial.should_prune():
                trial.set_user_attr("folds", sc)
                raise optuna.TrialPruned()
        trial.set_user_attr("folds", sc)
        return float(np.mean(sc))

    rows, stopped = [], None

    def snapshot(status, importance=None):
        done = [r for r in rows if r["value"] is not None]
        best = min(done, key=lambda r: r["value"]) if done else None
        run, hist = float("inf"), []
        for r in rows:
            if r["value"] is not None:
                run = min(run, r["value"])
            hist.append(None if run == float("inf") else run)
        front = space_mod.pareto_front([(r["seconds"], r["value"]) for r in done]) if done else []
        res = {"tune_id": tid, "status": status, "model": model, "depth": depth, "dataset_id": cfg["dataset_id"], "provenance": prov,
               "metric": cfg["metric"], "objective_h": h_obj if cfg["metric"] == "rmse_24" else "media de horizontes", "sampler": cfg["sampler"],
               "pruner": cfg["pruner"], "quick": quick, "n_trials_planned": cfg["trials"], "space": space, "trials": rows, "best": best,
               "history_best": hist, "pareto": [done[i]["number"] for i in front], "importance": importance,
               "importance_note": (f"Con {len(done)} ensayos completos la importancia fANOVA es poco fiable (se recomiendan >= 20): tomela solo como orientativa."
                                   if importance and len(done) < 20 else None),
               "narrowed_space": space_mod.narrow(space, best["params"]) if best else None, "stopped_by": stopped,
               "n_inner_folds": len(inner), "inner_fold_val_ranges_h": [f["val_range_h"] for f in inner],
               "dev_end_h": part["dev_end"], "max_origin_h": float(prep.ot[dev].max()), "notes": [NOTE],
               "seconds": round(time.time() - t0, 1)}
        atomic_write(out / "results.json", res)
        return res

    snapshot("running")
    emit(stage="start", inner_folds=len(inner), trials=cfg["trials"], provenance=prov)
    for k in range(cfg["trials"]):
        if time.time() - t0 > cfg["timeout_s"]:
            stopped = "timeout"
            break
        ts = time.time()
        study.optimize(objective, n_trials=1)
        t = study.trials[-1]
        row = {"number": t.number, "value": t.value, "state": t.state.name, "params": t.params, "seconds": round(time.time() - ts, 2),
               "ram_mb": round(psutil.Process().memory_info().rss / 1e6), "folds": t.user_attrs.get("folds", [])}
        rows.append(row)
        with con:
            con.execute("INSERT INTO trials(run_id,outer_fold,trial,value,params_json,state,seconds) VALUES(?,?,?,?,?,?,?)",
                        (tid, -1, t.number, t.value, json.dumps(t.params), t.state.name, row["seconds"]))
        snapshot("running")
        emit(stage="trial", number=t.number, of=cfg["trials"], value=t.value, state=t.state.name, seconds=row["seconds"], ram_mb=row["ram_mb"])
    importance = None
    if sum(1 for r in rows if r["value"] is not None) >= 3:
        try:
            importance = {k: float(v) for k, v in optuna.importance.get_param_importances(study).items()}
        except Exception:  # pocos ensayos o parametros constantes
            importance = None
    snapshot("stopped" if stopped else "done", importance)
    with con:
        con.execute("UPDATE runs SET status=?, finished_at=datetime('now'), peak_ram_mb=? WHERE id=?",
                    ("stopped" if stopped else "done", max((r["ram_mb"] for r in rows), default=0), tid))
    con.close()
    emit(stage="done", trials=len(rows), seconds=round(time.time() - t0, 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    main(ap.parse_args().config)
