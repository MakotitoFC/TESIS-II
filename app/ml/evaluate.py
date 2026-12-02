"""Evaluacion sobre la particion de PRUEBA (15 %, cronologica final): metricas con IC por bootstrap de bloques,
decision de riego (confusion, ROC, PR), pruebas estadisticas (Diebold-Mariano HLN, Friedman, Wilcoxon-Holm).

Uso: python -m app.ml.evaluate --config runs/eval_<id>/cfg.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..core.config import get_config
from ..core.db import connect
from . import cv
from .features import prepare
from .train import NN, dataset_provenance, emit

B_BOOT = 500


def load_predictor(run_dir: Path, res: dict, prep):
    if res["model"] in NN:
        import torch

        from . import nn
        net = nn._build(res["model"], len(prep.seq_cols), res["final_params"])
        net.load_state_dict(torch.load(run_dir / "model.pt", weights_only=True))
        sc = res["scaler"]
        fit = {"net": net, "mu": np.array(sc["mu"], "float32"), "sd": np.array(sc["sd"], "float32"), "ymu": sc["ymu"], "ysd": sc["ysd"]}
        return lambda idx: nn.predict_nn(prep, fit, idx)[0][:, prep.hcols]
    import joblib
    m = joblib.load(run_dir / "model.joblib")
    delta = res.get("target") == "delta"  # corridas antiguas predecian el nivel absoluto
    return lambda idx: m.predict(prep.X[idx]).reshape(len(idx), -1) + (prep.y0[idx][:, None] if delta else 0)


def boot_ci(err2, block, rng):
    n = len(err2)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(B_BOOT, nb))
    idx = ((starts[:, :, None] + np.arange(block)[None, None, :]).reshape(B_BOOT, -1)[:, :n]) % n
    r = np.sqrt(err2[idx].mean(1))
    return [float(x) for x in np.percentile(r, [2.5, 97.5])]


def dm_test(e1, e2, h, stride):
    """Diebold-Mariano con correccion HLN, perdida cuadratica. stat > 0: el modelo 1 es PEOR."""
    from scipy import stats

    d = e1 ** 2 - e2 ** 2
    n, dbar = len(d), float(d.mean())
    k = int(np.ceil((h - 1) / stride))
    s = float(np.var(d))
    for lag in range(1, k + 1):
        s += 2 * float(np.mean((d[lag:] - dbar) * (d[:-lag] - dbar)))
    if s <= 0 or n < 10:
        return {"stat": None, "p": None}
    he = k + 1
    stat = dbar / np.sqrt(s / n) * np.sqrt((n + 1 - 2 * he + he * (he - 1) / n) / n)
    return {"stat": float(stat), "p": float(2 * (1 - stats.t.cdf(abs(stat), n - 1)))}


def holm(ps):
    order = np.argsort(ps)
    adj, prev = [None] * len(ps), 0.0
    for rank, i in enumerate(order):
        prev = max(prev, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = prev
    return adj


def decision_stats(obs_low, pred_low):
    tp, fp = int(np.sum(pred_low & obs_low)), int(np.sum(pred_low & ~obs_low))
    fn, tn = int(np.sum(~pred_low & obs_low)), int(np.sum(~pred_low & ~obs_low))
    pr, rc = tp / (tp + fp) if tp + fp else float("nan"), tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * pr * rc / (pr + rc) if pr == pr and rc == rc and pr + rc > 0 else float("nan")
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": pr, "recall": rc, "f1": f1, "mcc": float((tp * tn - fp * fn) / den) if den else float("nan")}


def thresholds(prep, idx, val, ds_id):
    """Umbral de riego: MAD de la metadata si esta completa; si no, percentil 25 de la humedad en VALIDACION (no en prueba)."""
    con = connect()
    rows = con.execute("SELECT theta_cc,theta_pmp,p_depletion FROM stations WHERE dataset_id=? ORDER BY code", (ds_id,)).fetchall()
    con.close()
    if rows and all(None not in r for r in rows):
        mad = np.array([r[0] - r[2] * (r[0] - r[1]) for r in rows])
        return mad[prep.st[idx]], "MAD de la metadata (theta_CC - p*(theta_CC - theta_PMP))"
    y0 = prep.X[val, prep.feat_names.index("y_lag0")]
    return np.full(len(idx), float(np.quantile(y0, 0.25))), "percentil 25 de la humedad en la particion de validacion (sin metadata de suelo)"


def main(cfg_path):
    cfg = json.loads(Path(cfg_path).read_text("utf-8"))
    get_config()["paths"].update(cfg.get("paths", {}))
    sysc = get_config()
    t0, out_dir = time.time(), Path(cfg["out_dir"])
    runs = []
    for rid in cfg["run_ids"]:
        rd = Path(cfg["runs_dir"]) / rid
        runs.append((rid, rd, json.loads((rd / "results.json").read_text("utf-8"))))
    depth, ds_id = runs[0][2]["depth"], cfg["dataset_id"]
    from ..services.ingest import load_dataset
    df = load_dataset(ds_id)
    prep = prepare(df, depth, sysc["time"]["horizons_h"], sysc["time"]["window_h"], stride=1)
    stride = 1
    part = cv.partition(prep.total_h, sysc["splits"]["dev"], sysc["splits"]["val"], sysc["time"]["gap_h"])
    test = np.flatnonzero((prep.ot >= part["test_start"]) & (prep.ot + 72 <= part["total_h"] + 1e-6))
    if len(test) > 6000:
        stride = 3
        test = test[::3]
    if len(test) < 30:
        emit(stage="error", msg=f"Muestras de prueba insuficientes ({len(test)}): la serie es corta para la brecha de 240 h")
        raise SystemExit(2)
    val = cv.val_idx(prep.ot, part)
    hs, hc = prep.eval_horizons, prep.hcols
    obs = prep.Y[test][:, hc]
    preds = {"persistencia": np.repeat(prep.X[test, prep.feat_names.index("y_lag0")][:, None], len(hs), 1)}
    for rid, rd, res in runs:
        emit(stage="predict", model=res["model"])
        preds[res["model"]] = load_predictor(rd, res, prep)(test)
    rng = np.random.default_rng(sysc["seed"])
    block = max(1, 24 // stride)
    names = list(preds)

    metrics_out = {}
    for m in names:
        metrics_out[m] = {}
        for i, h in enumerate(hs):
            e = preds[m][:, i] - obs[:, i]
            met = cv.metrics(obs[:, i], preds[m][:, i])
            met["rmse_ci95"] = boot_ci(e ** 2, block, rng)
            metrics_out[m][str(h)] = met
    emit(stage="metrics_done")

    # ---- decision de riego ----
    thr, thr_src = thresholds(prep, test, val if len(val) else test, ds_id)
    from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve
    cls = {"threshold_source": thr_src, "threshold_mean": float(thr.mean()), "by_horizon": {}}
    for i, h in enumerate(hs):
        if h not in (1, 24, 72):
            continue
        y_low = obs[:, i] < thr
        entry = {"n_pos": int(y_low.sum()), "n_neg": int((~y_low).sum()), "models": {}}
        if y_low.sum() < 5 or (~y_low).sum() < 5:
            entry["note"] = "clases desbalanceadas en prueba (< 5 casos): no se calculan ROC/PR"
        for m in names:
            d = decision_stats(y_low, preds[m][:, i] < thr)
            if "note" not in entry:
                score = thr - preds[m][:, i]
                fpr, tpr, _ = roc_curve(y_low, score)
                p_, r_, _ = precision_recall_curve(y_low, score)
                sel = lambda a: [float(a[j]) for j in np.unique(np.linspace(0, len(a) - 1, 60).astype(int))]
                d.update(auc=float(auc(fpr, tpr)), ap=float(average_precision_score(y_low, score)),
                         roc={"fpr": sel(fpr), "tpr": sel(tpr)}, pr={"precision": sel(p_), "recall": sel(r_)})
            entry["models"][m] = d
        cls["by_horizon"][str(h)] = entry

    # ---- pruebas estadisticas ----
    stats_out = {"dm": {}, "friedman": {}, "wilcoxon_holm": {}, "notes": []}
    for i, h in enumerate(hs):
        stats_out["dm"][str(h)] = {f"{a} vs {b}": dm_test(preds[a][:, i] - obs[:, i], preds[b][:, i] - obs[:, i], h, stride)
                                   for ai, a in enumerate(names) for b in names[ai + 1:]}
    from scipy import stats as sps
    ms = [r[2]["model"] for r in runs]
    common = sorted(set.intersection(*[{f["fold"] for f in r[2]["folds"]} for r in runs]))
    if len(common) >= 3:
        for h in hs:
            mat = {r[2]["model"]: [next(f for f in r[2]["folds"] if f["fold"] == k)["metrics"][str(h)]["rmse"] for k in common] for r in runs}
            if len(ms) >= 3:
                try:
                    c, p = sps.friedmanchisquare(*mat.values())
                    stats_out["friedman"][str(h)] = {"chi2": float(c), "p": float(p), "blocks": len(common)}
                except ValueError:
                    pass
            pairs, ps_ = [], []
            for ai, a in enumerate(ms):
                for b in ms[ai + 1:]:
                    try:
                        ps_.append(float(sps.wilcoxon(mat[a], mat[b]).pvalue))
                        pairs.append(f"{a} vs {b}")
                    except ValueError:
                        pass
            if ps_:
                stats_out["wilcoxon_holm"][str(h)] = {p: {"p": x, "p_holm": q} for p, x, q in zip(pairs, ps_, holm(ps_))}
        if len(common) < 6:
            stats_out["notes"].append(f"Solo {len(common)} bloques (pliegues): con n=5 el Wilcoxon exacto no puede dar p < 0.0625; Friedman tiene baja potencia.")
    else:
        stats_out["notes"].append("Menos de 3 pliegues comunes: se omiten Friedman y Wilcoxon (solo Diebold-Mariano).")

    # ---- interpretacion ----
    interp = []
    for h in (24, 72):
        if h not in hs:
            continue
        r = {m: metrics_out[m][str(h)]["rmse"] for m in names}
        best = min(r, key=r.get)
        interp.append(f"t+{h} h: menor RMSE = {best} ({r[best]:.4f}); persistencia = {r['persistencia']:.4f}"
                      + (" -> ningun modelo supera a la persistencia, el pronostico no aporta valor." if best == "persistencia" else
                         f" -> {best} reduce el error un {100 * (1 - r[best] / r['persistencia']):.0f} % frente a persistencia."))
        for k, v in stats_out["dm"][str(h)].items():
            if v["p"] is not None and best in k.split(" vs "):
                other = [x for x in k.split(" vs ") if x != best][0]
                interp.append(f"  DM {k}: p = {v['p']:.3f} ({'diferencia significativa' if v['p'] < 0.05 else 'no concluyente'} frente a {other}).")
    prov = min((dataset_provenance(ds_id),), key=lambda x: x)
    results = {"eval_id": cfg["eval_id"], "runs": cfg["run_ids"], "depth": depth, "provenance": prov, "n_test": int(len(test)),
               "horizons": hs, "models": names, "metrics": metrics_out, "classification": cls, "stats": stats_out,
               "interpretation": interp, "test_window_h": [float(part["test_start"]), float(part["total_h"])],
               "seconds": round(time.time() - t0, 1)}
    (out_dir / "results.json").write_text(json.dumps(cv.jsonable(results), ensure_ascii=False), "utf-8")
    con = connect()
    with con:
        for rid, _, res in runs:
            for h in hs:
                for mn, v in metrics_out[res["model"]][str(h)].items():
                    if mn != "rmse_ci95":
                        con.execute("INSERT INTO metrics(run_id,fold,horizon_h,depth_cm,name,value,provenance) VALUES(?,?,?,?,?,?,?)",
                                    (rid, -1, h, int(depth.split("_")[1]), "test_" + mn, v, prov))
        con.execute("INSERT INTO reports(kind,path) VALUES('evaluation',?)", (str(out_dir / "results.json"),))
    con.close()
    emit(stage="done", seconds=results["seconds"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    main(ap.parse_args().config)
