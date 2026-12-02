"""Prepara una corrida para inferencia: intervalos conformes (split, calibrados en VALIDACION), cobertura empirica en PRUEBA,
detector de entradas fuera de distribucion (Mahalanobis) y parametros de respaldo.

Uso: python -m app.ml.infer_prep --config runs/infer_<id>/cfg.json   (escribe runs/<run_id>/infer.json)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..core.config import get_config
from ..core.db import connect
from . import cv
from .explain import Wrap
from .features import prepare
from .train import dataset_provenance, emit

LEVEL = 0.9


def conformal_q(res_abs, level=LEVEL):
    """Cuantil conforme 'split': ceil((n+1)*level)/n de los residuos absolutos de calibracion."""
    n = len(res_abs)
    return float(np.quantile(res_abs, min(1.0, np.ceil((n + 1) * level) / n), method="higher"))


def main(cfg_path):
    cfg = json.loads(Path(cfg_path).read_text("utf-8"))
    get_config()["paths"].update(cfg.get("paths", {}))
    sysc, t0 = get_config(), time.time()
    rd = Path(cfg["runs_dir"]) / cfg["run_id"]
    res = json.loads((rd / "results.json").read_text("utf-8"))
    ds_id = cfg["dataset_id"]
    if res.get("target") != "delta" or (res["model"] in ("lstm", "lstm_attn") and "scaler" not in res):
        emit(stage="error", msg="Corrida antigua (sin objetivo delta o sin escalador): reentrene el modelo antes de preparar la inferencia")
        raise SystemExit(2)
    from ..services.ingest import load_dataset
    prep = prepare(load_dataset(ds_id), res["depth"], sysc["time"]["horizons_h"], sysc["time"]["window_h"], stride=1)
    part = cv.partition(prep.total_h, sysc["splits"]["dev"], sysc["splits"]["val"], sysc["time"]["gap_h"])
    dev, val = cv.dev_idx(prep.ot, part), cv.val_idx(prep.ot, part)
    test = np.flatnonzero((prep.ot >= part["test_start"]) & (prep.ot + 72 <= part["total_h"] + 1e-6))
    if len(val) < 30 or len(test) < 30:
        emit(stage="error", msg=f"Muestras insuficientes para calibrar (val {len(val)}, prueba {len(test)})")
        raise SystemExit(2)
    emit(stage="calibrate", n_val=int(len(val)), n_test=int(len(test)))

    def preds(idx):
        w = Wrap(rd, res, prep, idx, dev)
        return w.predict(w.base), w

    Pv, _ = preds(val)
    obs_v = prep.Y[val][:, prep.hcols]
    q = [conformal_q(np.abs(Pv[:, i] - obs_v[:, i])) for i in range(len(prep.eval_horizons))]
    Pt, wt = preds(test)
    obs_t = prep.Y[test][:, prep.hcols]
    cover = [float(np.mean(np.abs(Pt[:, i] - obs_t[:, i]) <= q[i])) for i in range(len(q))]

    # --- fuera de distribucion: Mahalanobis sobre las variables tabulares de desarrollo ---
    Xd = prep.X[dev][:: max(1, len(dev) // 5000)].astype("float64")
    mu = Xd.mean(0)
    cov = np.cov(Xd.T)
    f = cov.shape[0]
    inv = np.linalg.inv(cov + (1e-3 * np.trace(cov) / f) * np.eye(f))

    def dist(X):
        z = X.astype("float64") - mu
        return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", z, inv, z), 0))

    thr = float(np.quantile(dist(Xd), 0.99))
    ood_rate = float(np.mean(dist(prep.X[test]) > thr))

    con = connect()
    row = con.execute("SELECT theta_cc,theta_pmp,p_depletion,root_depth_m FROM stations WHERE dataset_id=? ORDER BY code LIMIT 1", (ds_id,)).fetchone()
    con.close()
    soil_default = dict(zip(["theta_cc", "theta_pmp", "p_depletion", "root_depth_m"], row)) if row and None not in row else None
    fill = prep.X[dev].mean(0) if res["model"] not in ("lstm", "lstm_attn") else np.zeros(len(prep.seq_cols))
    out = {"run_id": cfg["run_id"], "model": res["model"], "depth": res["depth"], "provenance": dataset_provenance(ds_id),
           "seq_cols": prep.seq_cols, "feat_names": prep.feat_names, "horizons": prep.eval_horizons, "level": LEVEL,
           "q": q, "coverage_test": cover, "mean_width": [2 * x for x in q], "n_cal": int(len(val)), "n_test": int(len(test)),
           "ood": {"mu": mu.tolist(), "inv": inv.tolist(), "thr": thr, "rate_test": ood_rate},
           "fill": [float(x) for x in fill], "thr_fallback": float(np.quantile(prep.y0[val], 0.25)), "soil_default": soil_default,
           "window_h": prep.window_h, "seconds": round(time.time() - t0, 1)}
    (rd / "infer.json").write_text(json.dumps(cv.jsonable(out), ensure_ascii=False), "utf-8")
    emit(stage="done", coverage=cover, ood_rate_test=ood_rate, seconds=out["seconds"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    main(ap.parse_args().config)
