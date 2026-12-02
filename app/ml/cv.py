"""Metricas, particiones cronologicas y pliegues walk-forward (sin fuga temporal).

Todo el tiempo se expresa en HORAS desde el inicio de la serie (float).
"""
import numpy as np

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
MAXH = 72


def jsonable(o):
    """NaN/inf -> None (JSON estricto) de forma recursiva."""
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    return o


def metrics(y, p) -> dict:
    """RMSE, MAE, R2 (=NSE) y PBias = 100*sum(sim-obs)/sum(obs) (negativo = subestima)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "rmse": float(np.sqrt(np.mean(e ** 2))),
        "mae": float(np.mean(np.abs(e))),
        "r2": float(1 - np.sum(e ** 2) / ss_tot) if ss_tot > 0 else float("nan"),
        "pbias": float(100 * np.sum(e) / np.sum(y)) if np.sum(y) != 0 else float("nan"),
    }


def mean_sd_ci(vals) -> dict:
    v = np.asarray([x for x in vals if x == x], float)
    n = len(v)
    if n == 0:
        return {"mean": float("nan"), "sd": float("nan"), "ci95": float("nan"), "n": 0}
    if n == 1:
        return {"mean": float(v[0]), "sd": float("nan"), "ci95": float("nan"), "n": 1}
    sd = float(v.std(ddof=1))
    return {"mean": float(v.mean()), "sd": sd, "ci95": float(T975.get(n - 1, 1.96) * sd / np.sqrt(n)), "n": n}


def partition(total_h: float, dev: float, val: float, gap_h: float, maxh: int = MAXH) -> dict:
    """Cortes cronologicos. Origenes de val/test arrancan gap_h despues del fin de la particion previa."""
    dev_end, val_end = dev * total_h, (dev + val) * total_h
    return {"dev_end": dev_end, "val_start": dev_end + gap_h, "val_end": val_end,
            "test_start": val_end + gap_h, "total_h": total_h, "maxh": maxh}


def dev_idx(ot, part):
    """Origenes de desarrollo: sus objetivos (t+maxh) no pasan de dev_end."""
    return np.flatnonzero(ot + part["maxh"] <= part["dev_end"])


def val_idx(ot, part):
    return np.flatnonzero((ot >= part["val_start"]) & (ot + part["maxh"] <= part["val_end"]))


def wf_folds(ot, pool, t_lo, t_hi, n_chunks, gap_h, min_tr=60, min_va=20):
    """Walk-forward expansivo: fold k entrena con origenes <= b_k - gap y valida en [b_k, b_{k+1}).

    Devuelve (folds_validos, descartados). Se descartan folds con pocas muestras.
    """
    pool = np.asarray(pool)
    b = np.linspace(t_lo, t_hi, n_chunks + 1)
    t = ot[pool]
    ok, skipped = [], []
    for k in range(1, n_chunks):
        tr = pool[t <= b[k] - gap_h]
        va = pool[(t >= b[k]) & (t < b[k + 1] + (1e-9 if k == n_chunks - 1 else 0))]
        if len(tr) < min_tr or len(va) < min_va:
            skipped.append({"fold": k, "n_train": int(len(tr)), "n_val": int(len(va))})
        else:
            ok.append({"fold": k, "train": tr, "val": va, "val_range_h": [float(b[k]), float(b[k + 1])]})
    return ok, skipped
