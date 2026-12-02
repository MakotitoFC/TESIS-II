"""Entrenamiento: RF / XGBoost / LSTM / LSTM-Attention con CV anidada 5x3 + Optuna, sin fuga temporal.

Uso: python -m app.ml.train --config runs/<id>/cfg.json
Emite lineas 'PROGRESS {json}' que la UI lee por SSE.
"""
import argparse
import hashlib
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

GAP_INNER_H = 72  # purga interna: objetivos de train no se solapan con los de val
NN = ("lstm", "lstm_attn")


def emit(**kw):
    print("PROGRESS " + json.dumps(kw, ensure_ascii=False), flush=True)


DEFAULTS = {"rf": {"n_estimators": 50, "max_depth": 12, "min_samples_leaf": 3, "max_features": "sqrt"},
            "xgb": {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 5, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0},
            "lstm": {"hidden": 32, "layers": 1, "dropout": 0.2, "lr": 0.003, "wd": 1e-5, "batch": 64}}
DEFAULTS["lstm_attn"] = DEFAULTS["lstm"]


def fit_predict(model, params, prep, tr, va, ctx, fixed_epochs=None, es_val=None):
    """Devuelve (P en horizontes de evaluacion, info). ctx: seed, n_jobs, quick."""
    if model in NN:
        from . import nn
        epochs = 3 if ctx["quick"] else 40
        fit = nn.fit_nn(prep, model, params, tr, es_val, epochs, 5, ctx["n_jobs"], ctx["seed"], fixed_epochs=fixed_epochs)
        P, att = nn.predict_nn(prep, fit, va)
        fit["attention"] = att
        return P[:, prep.hcols], fit
    if model == "rf":
        from sklearn.ensemble import RandomForestRegressor
        m = RandomForestRegressor(**params, n_jobs=ctx["n_jobs"], random_state=ctx["seed"])
    else:
        from xgboost import XGBRegressor
        m = XGBRegressor(**params, tree_method="hist", n_jobs=ctx["n_jobs"], random_state=ctx["seed"])
    # objetivo = CAMBIO de humedad respecto a hoy (delta); se suma y_t al predecir. Evita extrapolar el nivel absoluto.
    m.fit(prep.X[tr], prep.Y[tr][:, prep.hcols] - prep.y0[tr][:, None])
    return m.predict(prep.X[va]).reshape(len(va), -1) + prep.y0[va][:, None], {"model": m}


def eval_h(prep, va, P):
    obs = prep.Y[va][:, prep.hcols]
    return {int(h): cv.metrics(obs[:, i], P[:, i]) for i, h in enumerate(prep.eval_horizons)}


def dataset_provenance(ds_id):
    con = connect()
    rows = con.execute("SELECT meta_json FROM stations WHERE dataset_id=?", (ds_id,)).fetchall()
    con.close()
    vals = {json.loads(r[0] or "{}").get("provenance", "retrospectivo") for r in rows}
    for v in ("simulado", "retrospectivo", "experimental"):  # el mas conservador gana
        if v in vals:
            return v
    return "retrospectivo"


def interpret(res):
    t, agg = [], res["aggregate"]
    hs = sorted(int(h) for h in agg)
    a, b = agg[str(hs[0])]["rmse"]["mean"], agg[str(hs[-1])]["rmse"]["mean"]
    if len(hs) >= 2 and a > 0:
        t.append(f"El RMSE pasa de {a:.4f} (t+{hs[0]} h) a {b:.4f} (t+{hs[-1]} h), {100 * (b - a) / a:+.0f} %: "
                 + ("crece despacio, conserva informacion util a largo plazo." if (b - a) / a < 1 else "crece rapido; el pronostico largo es poco fiable."))
    r2, pb = agg[str(hs[-1])]["r2"]["mean"], agg[str(hs[-1])]["pbias"]["mean"]
    t.append(f"R2 a t+{hs[-1]} h = {r2:.2f}: " + ("explica la mayor parte de la variabilidad." if r2 > 0.8 else "explica solo parte de la variabilidad."))
    t.append(f"PBias a t+{hs[-1]} h = {pb:+.1f} %: " + ("subestima la humedad (riesgo de regar de mas)." if pb < -3 else "sobreestima la humedad (riesgo de estres hidrico)." if pb > 3 else "sesgo bajo."))
    if res.get("skipped_outer"):
        t.append(f"Se descartaron {len(res['skipped_outer'])} pliegue(s) externo(s) por pocas muestras tras la brecha de {res['gap_outer_h']} h.")
    return t


def main(cfg_path: str):
    cfg = json.loads(Path(cfg_path).read_text("utf-8"))
    get_config()["paths"].update(cfg.get("paths", {}))
    sysc = get_config()
    ctx = {"seed": sysc["seed"], "n_jobs": sysc["resources"]["n_jobs"], "quick": cfg["quick"]}
    run_id, model, depth, quick = cfg["run_id"], cfg["model"], cfg["depth"], cfg["quick"]
    run_dir = Path(cfg["run_dir"])
    t_start = time.time()
    try:  # espacio afinado (Fase 7) o el de por defecto; siempre se re-afina DENTRO de cada pliegue (no se fijan valores)
        space_cfg = space_mod.validate_space(model, cfg["space"]) if cfg.get("space") else space_mod.default_space(model, quick)
    except ValueError as e:
        emit(stage="error", msg=f"espacio de busqueda invalido: {e}")
        raise SystemExit(2)
    if model in NN:
        try:
            import torch  # noqa: F401
        except ImportError:
            emit(stage="error", msg="Falta PyTorch (CPU) para LSTM/LSTM-Attention")
            raise SystemExit(2)
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    from ..services.ingest import load_dataset
    try:
        prep = prepare(load_dataset(cfg["dataset_id"]), depth, sysc["time"]["horizons_h"], sysc["time"]["window_h"], stride=cfg["stride"])
    except ValueError as e:
        emit(stage="error", msg=str(e))
        raise SystemExit(2)
    prov = dataset_provenance(cfg["dataset_id"])
    sp, gap_o = sysc["splits"], sysc["time"]["gap_h"]
    part = cv.partition(prep.total_h, sp["dev"], sp["val"], gap_o)
    dev = cv.dev_idx(prep.ot, part)
    outer, skipped = cv.wf_folds(prep.ot, dev, float(prep.ot[dev].min()), part["dev_end"], sp["outer_folds"] + 1, gap_o)
    emit(stage="start", n_samples=int(len(prep.ot)), n_dev=int(len(dev)), outer_folds=len(outer), skipped=skipped, provenance=prov)
    if not outer:
        emit(stage="error", msg="Datos insuficientes: ningun pliegue externo valido tras la brecha de 240 h")
        raise SystemExit(2)

    con = connect()
    with con:
        con.execute("INSERT OR REPLACE INTO runs(id,kind,model,status,config_json,config_hash,started_at) VALUES(?,?,?,?,?,?,datetime('now'))",
                    (run_id, "train", model, "running", json.dumps(cfg), hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]))

    folds_res, best_params, best_inner, best_epochs, scatter = [], None, float("inf"), None, None
    for fi, f in enumerate(outer):
        tr, va = f["train"], f["val"]
        inner, _ = cv.wf_folds(prep.ot, tr, float(prep.ot[tr].min()), float(prep.ot[tr].max()), sp["inner_folds"] + 1, GAP_INNER_H, min_tr=40, min_va=15)
        params, score, ep_fixed = DEFAULTS[model], float("nan"), None
        if inner:
            def objective(trial):
                p, sc, eps = space_mod.suggest_from_space(trial, space_cfg), [], []
                for j, g in enumerate(inner):
                    P, info = fit_predict(model, p, prep, g["train"], g["val"], ctx, es_val=g["val"])
                    sc.append(float(np.mean([m["rmse"] for m in eval_h(prep, g["val"], P).values()])))
                    if model in NN:
                        eps.append(info["best_epoch"])
                    trial.report(float(np.mean(sc)), j)
                    if trial.should_prune():
                        raise optuna.TrialPruned()
                if eps:
                    trial.set_user_attr("epochs", int(np.median(eps)))
                return float(np.mean(sc))

            study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=ctx["seed"]),
                                        pruner=optuna.pruners.MedianPruner(n_startup_trials=2))
            for k in range(cfg["trials"]):
                study.optimize(objective, n_trials=1)
                ok = [t for t in study.trials if t.value is not None]
                emit(stage="trial", fold=f["fold"], trial=k + 1, of=cfg["trials"], best=study.best_value if ok else None,
                     ram_mb=round(psutil.Process().memory_info().rss / 1e6))
            if ok:
                params, score = study.best_params, study.best_value
                ep_fixed = study.best_trial.user_attrs.get("epochs")
            with con:
                for t in study.trials:
                    con.execute("INSERT INTO trials(run_id,outer_fold,trial,value,params_json,state,seconds) VALUES(?,?,?,?,?,?,?)",
                                (run_id, f["fold"], t.number, t.value, json.dumps(t.params), t.state.name,
                                 (t.datetime_complete - t.datetime_start).total_seconds() if t.datetime_complete else None))
        # reentrenar en outer_train (NN: epocas fijas, sin mirar outer_val) y evaluar UNA vez en outer_val
        P, info = fit_predict(model, params, prep, tr, va, ctx, fixed_epochs=ep_fixed or (3 if quick else 20))
        res = eval_h(prep, va, P)
        folds_res.append({"fold": f["fold"], "n_train": int(len(tr)), "n_val": int(len(va)), "inner_folds": len(inner),
                          "inner_score": score, "params": params, "metrics": res})
        if score == score and score < best_inner:
            best_inner, best_params, best_epochs = score, params, ep_fixed
        if fi == len(outer) - 1:
            i24 = prep.eval_horizons.index(24) if 24 in prep.eval_horizons else 0
            k = min(300, len(va))
            scatter = {"h": prep.eval_horizons[i24], "obs": prep.Y[va][:k, prep.hcols[i24]].tolist(), "pred": P[:k, i24].tolist()}
        emit(stage="fold_done", fold=f["fold"], done=fi + 1, of=len(outer), rmse_mean=float(np.mean([m["rmse"] for m in res.values()])))

    agg = {str(h): {mn: cv.mean_sd_ci([fr["metrics"][h][mn] for fr in folds_res]) for mn in ("rmse", "mae", "r2", "pbias")}
           for h in prep.eval_horizons}

    # modelo final: todo el 70 % de desarrollo; el 15 % de validacion solo para early stopping/reporte
    final_params = best_params or DEFAULTS[model]
    vi = cv.val_idx(prep.ot, part)
    vv = vi if len(vi) else dev[-20:]
    P, info = fit_predict(model, final_params, prep, dev, vv, ctx, es_val=vv if model in NN else None)
    val_metrics = eval_h(prep, vi, P) if len(vi) else {}
    extra = {}
    if model in NN:
        import torch
        torch.save(info["net"].state_dict(), run_dir / "model.pt")
        extra["curve"] = info["curve"]
        extra["scaler"] = {"mu": [float(x) for x in info["mu"]], "sd": [float(x) for x in info["sd"]],
                           "ymu": info["ymu"], "ysd": info["ysd"]}
        if info.get("attention") is not None:
            extra["attention"] = [float(x) for x in info["attention"]]
        imp = []
    else:
        import joblib
        joblib.dump(info["model"], run_dir / "model.joblib")
        m = info["model"]
        imp = sorted(zip(prep.feat_names, [float(x) for x in m.feature_importances_]), key=lambda x: -x[1])[:15]

    results = {"run_id": run_id, "model": model, "depth": depth, "provenance": prov, "quick": quick, "target": "delta",
               "horizons": prep.eval_horizons, "outer_folds_effective": len(outer), "skipped_outer": skipped,
               "gap_outer_h": gap_o, "gap_inner_h": GAP_INNER_H, "trials": cfg["trials"], "stride": cfg["stride"],
               "folds": folds_res, "aggregate": agg, "final_params": final_params, "val_metrics_final": val_metrics,
               "importance": imp, "scatter": scatter, "seconds": round(time.time() - t_start, 1),
               "peak_ram_mb": round(psutil.Process().memory_info().rss / 1e6), **extra}
    results["interpretation"] = interpret(results)
    (run_dir / "results.json").write_text(json.dumps(cv.jsonable(results), ensure_ascii=False), "utf-8")
    with con:
        for fr in folds_res:
            for h, ms in fr["metrics"].items():
                for mn, v in ms.items():
                    con.execute("INSERT INTO metrics(run_id,fold,horizon_h,depth_cm,name,value,provenance) VALUES(?,?,?,?,?,?,?)",
                                (run_id, fr["fold"], h, int(depth.split("_")[1]), mn, v, prov))
        con.execute("UPDATE runs SET status='done', finished_at=datetime('now'), peak_ram_mb=? WHERE id=?", (results["peak_ram_mb"], run_id))
    con.close()
    emit(stage="done", seconds=results["seconds"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    main(ap.parse_args().config)
