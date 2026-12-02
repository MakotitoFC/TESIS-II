"""Explicabilidad ligera (CPU) sobre la particion de prueba, para los 4 modelos:
- importancia por permutacion de GRUPOS de variables (+ fidelidad: curvas de borrado),
- mapas de atencion (LSTM-Attention): curva por rezago y mapa hora-del-dia x rezago,
- mascaras: estres observado, alerta predicha y ventanas de atencion relevantes,
- explicacion local por ablacion (una muestra).
Grad-CAM++ no aplica a series tabulares; SHAP/IG quedan fuera del MVP para no sumar peso.

Uso: python -m app.ml.explain --config runs/explain_<id>/cfg.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..core.config import get_config
from ..core.db import connect
from . import cv
from .evaluate import thresholds
from .features import prepare
from .train import NN, dataset_provenance, emit

N_REP = 5
MAX_N = 1500


def groups_for(prep, is_nn):
    names = prep.seq_cols if is_nn else prep.feat_names
    out = {}
    for i, n in enumerate(names):
        if n in ("hsin", "hcos", "dsin", "dcos"):
            g = "tiempo"
        elif n.startswith("y_lag"):
            g = prep.depth_col
        elif n.startswith("P_sum"):
            g = "PRECTOT"
        else:
            g = next((n[:-len(s)] for s in ("_now", "_lag24", "_m24") if n.endswith(s)), n)
        out.setdefault(g, []).append(i)
    return out


class Wrap:
    def __init__(self, rd: Path, res: dict, prep, idx, dev):
        self.prep, self.idx, self.is_nn = prep, idx, res["model"] in NN
        self.y0 = prep.y0[idx][:, None]
        if self.is_nn:
            import torch

            from . import nn
            net = nn._build(res["model"], len(prep.seq_cols), res["final_params"])
            net.load_state_dict(torch.load(rd / "model.pt", weights_only=True))
            net.eval()
            sc = res["scaler"]
            self.net, self.ymu, self.ysd = net, sc["ymu"], sc["ysd"]
            self.base = nn._batch(prep, idx, np.array(sc["mu"], "float32"), np.array(sc["sd"], "float32"))
            self.fill = np.zeros(self.base.shape[2], "float32")  # media de entrenamiento = 0 tras estandarizar
        else:
            import joblib
            self.m = joblib.load(rd / "model.joblib")
            self.base = prep.X[idx]
            self.fill = prep.X[dev].mean(0)

    def predict(self, arr, att=False):
        if self.is_nn:
            import torch
            out, ats = [], []
            with torch.no_grad():
                for i in range(0, len(arr), 256):
                    p, a = self.net(torch.from_numpy(arr[i:i + 256]))
                    out.append(p.numpy())
                    if a is not None:
                        ats.append(a.numpy())
            P = (np.concatenate(out) * self.ysd + self.ymu)[:, self.prep.hcols] + self.y0
            return (P, np.concatenate(ats) if ats else None) if att else P
        P = self.m.predict(arr).reshape(len(arr), -1) + self.y0
        return (P, None) if att else P

    def permuted(self, cols, rng):
        a, perm = self.base.copy(), rng.permutation(len(self.base))
        if self.is_nn:
            a[:, :, cols] = a[perm][:, :, cols]
        else:
            a[:, cols] = a[perm][:, cols]
        return a

    def mean_ablated(self, cols):
        """Reemplaza columnas por su media de entrenamiento en TODAS las filas (metodo distinto a la permutacion)."""
        a = self.base.copy()
        if self.is_nn:
            a[:, :, cols] = self.fill[cols]
        else:
            a[:, cols] = self.fill[cols]
        return a

    def ablated_one(self, i, cols):
        a = self.base[i:i + 1].copy()
        if self.is_nn:
            a[:, :, cols] = self.fill[cols]
        else:
            a[:, cols] = self.fill[cols]
        return a


def rmse(P, obs):
    return float(np.sqrt(((P - obs) ** 2).mean(0)).mean())


def main(cfg_path):
    cfg = json.loads(Path(cfg_path).read_text("utf-8"))
    get_config()["paths"].update(cfg.get("paths", {}))
    sysc = get_config()
    t0, out_dir = time.time(), Path(cfg["out_dir"])
    rd = Path(cfg["runs_dir"]) / cfg["run_id"]
    res = json.loads((rd / "results.json").read_text("utf-8"))
    ds_id, depth = cfg["dataset_id"], res["depth"]
    from ..services.ingest import load_dataset
    prep = prepare(load_dataset(ds_id), depth, sysc["time"]["horizons_h"], sysc["time"]["window_h"], stride=1)
    part = cv.partition(prep.total_h, sysc["splits"]["dev"], sysc["splits"]["val"], sysc["time"]["gap_h"])
    dev, val = cv.dev_idx(prep.ot, part), cv.val_idx(prep.ot, part)
    test = np.flatnonzero((prep.ot >= part["test_start"]) & (prep.ot + 72 <= part["total_h"] + 1e-6))
    if len(test) > MAX_N:
        test = test[::int(np.ceil(len(test) / MAX_N))]
    if len(test) < 30:
        emit(stage="error", msg=f"Muestras de prueba insuficientes ({len(test)})")
        raise SystemExit(2)
    w = Wrap(rd, res, prep, test, dev)
    obs = prep.Y[test][:, prep.hcols]
    rng = np.random.default_rng(sysc["seed"])
    base_P = w.predict(w.base)
    base = rmse(base_P, obs)
    groups = groups_for(prep, w.is_nn)
    emit(stage="importance", groups=len(groups))

    imp = []
    for g, cols in groups.items():
        d = [rmse(w.predict(w.permuted(cols, rng)), obs) - base for _ in range(N_REP)]
        imp.append({"group": g, "importance": float(np.mean(d)), "sd": float(np.std(d))})
    imp.sort(key=lambda x: -x["importance"])
    order = [x["group"] for x in imp]

    def curve(seq):
        out, cols = [], []
        for k, g in enumerate(seq, 1):
            cols = cols + groups[g]
            # fidelidad con un metodo DISTINTO al del ranking (media en vez de permutacion) para no confirmarse a si mismo
            out.append({"k": k, "added": g, "rmse": rmse(w.predict(w.mean_ablated(cols)), obs)})
        return out

    deletion = {"base_rmse": base, "most_important_first": curve(order), "least_important_first": curve(order[::-1])}
    auc_top = float(np.mean([c["rmse"] for c in deletion["most_important_first"]]))
    auc_bot = float(np.mean([c["rmse"] for c in deletion["least_important_first"]]))

    agree = None
    if not w.is_nn and hasattr(w.m, "feature_importances_"):
        from scipy.stats import spearmanr
        gain = {g: float(sum(w.m.feature_importances_[c] for c in cols)) for g, cols in groups.items()}
        if len(gain) >= 3:
            # acuerdo entre el ranking por permutacion y la ganancia interna del arbol (agregada por grupo)
            agree = {"spearman": float(spearmanr([gain[g] for g in order], list(range(len(order)))[::-1])[0]), "gain": gain}

    # ---- atencion ----
    attention = None
    if res["model"] == "lstm_attn":
        emit(stage="attention")
        _, A = w.predict(w.base, att=True)
        mean_a = A.mean(0)
        hour = (np.round(np.arctan2(prep.X[test, prep.feat_names.index("hsin")], prep.X[test, prep.feat_names.index("hcos")]) * 24 / (2 * np.pi)) % 24).astype(int)
        heat = np.zeros((24, A.shape[1] // 3))
        for h in range(24):
            if (hour == h).any():
                heat[h] = A[hour == h][:, :A.shape[1] // 3 * 3].mean(0).reshape(-1, 3).sum(1)
        csum = np.cumsum(mean_a[::-1])
        top = np.argsort(-mean_a)[:3]
        attention = {"mean": [float(x) for x in mean_a], "lags": list(range(-A.shape[1] + 1, 1)),
                     "mass_last_24h": float(mean_a[-24:].sum()), "top_lags": [int(t - A.shape[1] + 1) for t in top],
                     "relevant_lags_80pct": int(np.searchsorted(csum, 0.8) + 1), "heat": heat.tolist(), "heat_bin_h": 3}

    # ---- mascaras (estacion 0 de la prueba) ----
    thr, thr_src = thresholds(prep, test, val if len(val) else test, ds_id)
    h24 = prep.eval_horizons.index(24) if 24 in prep.eval_horizons else 0
    s0 = np.flatnonzero(prep.st[test] == prep.st[test][0])
    step = max(1, len(s0) // 600)
    s0 = s0[::step]
    masks = {"threshold_source": thr_src, "h": prep.eval_horizons[h24],
             "t_target_h": [float(prep.ot[test][i] + prep.eval_horizons[h24]) for i in s0],
             "obs": [float(obs[i, h24]) for i in s0], "pred": [float(base_P[i, h24]) for i in s0], "thr": [float(thr[i]) for i in s0],
             "stress": [bool(obs[i, h24] < thr[i]) for i in s0], "alert": [bool(base_P[i, h24] < thr[i]) for i in s0]}

    # ---- explicacion local: la muestra con mayor alerta (thr - pred) a 24 h ----
    j = int(np.argmax(thr - base_P[:, h24]))
    local = []
    for g, cols in groups.items():
        a = w.ablated_one(j, cols)
        if w.is_nn:
            import torch
            with torch.no_grad():
                p, _ = w.net(torch.from_numpy(a))
            pj = float((p.numpy() * w.ysd + w.ymu)[0, prep.hcols[h24]] + w.y0[j, 0])
        else:
            pj = float(w.m.predict(a).reshape(1, -1)[0, h24] + w.y0[j, 0])
        local.append({"group": g, "delta_pred": pj - float(base_P[j, h24])})
    local.sort(key=lambda x: -abs(x["delta_pred"]))

    # ---- interpretacion ----
    tot = sum(max(x["importance"], 0) for x in imp) or 1.0
    interp = [f"Variables más influyentes: " + ", ".join(f"{x['group']} ({100 * max(x['importance'], 0) / tot:.0f} %)" for x in imp[:3]) + "."]
    rel = imp[0]["importance"] / base if base > 0 else 0.0
    if rel < 0.02:
        interp.append(f"AVISO: la variable más influyente solo mueve el RMSE un {100 * rel:.1f} % del error base. El modelo apenas usa las variables "
                      "más allá de la humedad actual (se parece a la persistencia); no sobreinterprete este ranking.")
    gap = (auc_top - auc_bot) / base if base > 0 else 0.0
    interp.append(f"Fidelidad: reemplazar por su media primero las variables «más importantes» da un RMSE medio de {auc_top:.4f}, frente a {auc_bot:.4f} si se parte por las menos importantes"
                  + (" -> el ranking es coherente con el comportamiento del modelo." if gap > 0.05 else
                     " -> diferencia insignificante (< 5 % del error base): no se puede afirmar que el ranking sea fiable."))
    if attention:
        uni = 1.0 / len(attention["mean"])
        interp.append(f"Atención: {100 * attention['mass_last_24h']:.0f} % del peso cae en las últimas 24 h; se necesitan {attention['relevant_lags_80pct']} h para cubrir el 80 %; rezagos más pesados: {attention['top_lags']} h."
                      + (" AVISO: la atencion es casi uniforme (el maximo es < 3x el reparto parejo); el modelo no aprendio un patron temporal claro, no hay que leer picos." if max(attention["mean"]) < 3 * uni else ""))
    interp.append(f"Muestra local de mayor alerta a 24 h: el factor que más cambia la predicción es {local[0]['group']} ({local[0]['delta_pred']:+.4f} m³/m³ al reemplazarlo por su media).")
    prov = dataset_provenance(ds_id)
    results = {"explain_id": cfg["explain_id"], "run_id": cfg["run_id"], "model": res["model"], "depth": depth, "provenance": prov,
               "n_test": int(len(test)), "base_rmse": base, "importance": imp, "deletion": deletion, "agreement": agree,
               "attention": attention, "masks": masks, "local": local, "interpretation": interp,
               "limits": ["El modelo predice el CAMBIO respecto a la humedad actual: la importancia mide lo que cada variable aporta SOBRE la persistencia, no el peso total de la humedad actual.",
                          "Importancia por permutacion mide dependencia del modelo, no causalidad.",
                          "Se permutan grupos de variables dentro de la prueba; variables correlacionadas se reparten la importancia.",
                          "Atencion no equivale a explicacion causal."],
               "seconds": round(time.time() - t0, 1)}
    (out_dir / "results.json").write_text(json.dumps(cv.jsonable(results), ensure_ascii=False), "utf-8")
    con = connect()
    with con:
        con.execute("INSERT INTO reports(kind,path) VALUES('explain',?)", (str(out_dir / "results.json"),))
    con.close()
    emit(stage="done", seconds=results["seconds"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    main(ap.parse_args().config)
