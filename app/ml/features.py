"""Muestras supervisadas sin fuga: origen t, entradas <= t, objetivos t+1..t+72 (humedad de una profundidad).

station_features() es la UNICA fuente de variables: la usan el entrenamiento (prepare) y la inferencia (inference_frame).
El orden de las columnas no debe cambiar: los modelos guardados dependen de el.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .cv import MAXH

EXOG = ["T2M", "RH2M", "WS2M", "PRECTOT", "SWDOWN", "ETO"]
SOIL = ["sm_10", "sm_30", "sm_60"]
LAGS = [0, 1, 2, 3, 6, 12, 24, 48, 72, 168]


def station_features(d, depth_col: str, soil: list[str], exog: list[str]):
    """d: DataFrame horario (asfreq) de UNA estacion. Devuelve (F variables tabulares, seq ventanas float32, y serie objetivo)."""
    y = d[depth_col].astype("float32")
    hour = d.index.hour.to_numpy()
    doy = d.index.dayofyear.to_numpy()
    feat = {f"y_lag{L}": y.shift(L) for L in LAGS}
    for c in soil:
        if c != depth_col:
            feat[f"{c}_now"], feat[f"{c}_lag24"] = d[c], d[c].shift(24)
    for c in exog:
        feat[f"{c}_now"] = d[c]
        feat[f"{c}_m24"] = d[c].rolling(24, min_periods=18).mean()
    for w in (24, 72, 168):
        feat[f"P_sum{w}"] = d["PRECTOT"].rolling(w, min_periods=int(w * 0.75)).sum()
    feat["hsin"], feat["hcos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    feat["dsin"], feat["dcos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    F = pd.DataFrame(feat, index=d.index)
    sq = d[soil + exog].copy()
    sq["hsin"], sq["hcos"] = feat["hsin"], feat["hcos"]
    return F, sq.ffill(limit=24).to_numpy("float32"), y


def inference_frame(d, depth_col: str, seq_cols: list[str]):
    """Misma construccion que el entrenamiento, con las columnas exactas del modelo (seq_cols)."""
    soil = [c for c in seq_cols if c in SOIL]
    exog = [c for c in seq_cols if c in EXOG]
    F, seq, _ = station_features(d, depth_col, soil, exog)
    return F, seq


def prepare(df, depth_col: str, eval_horizons: list[int], window_h: int = 168, stride: int = 1):
    if depth_col not in df.columns or df[depth_col].notna().sum() < window_h + MAXH + 50:
        raise ValueError(f"el dataset no tiene suficiente humedad del suelo en {depth_col}")
    soil = [c for c in SOIL if c in df.columns and df[c].notna().any()]
    exog = [c for c in EXOG if c in df.columns and df[c].notna().any()]
    t0 = df["timestamp"].min()
    hcols = [h - 1 for h in eval_horizons]
    X, Y, OT, ST, POS = [], [], [], [], []
    seqs, starts, names = [], [], None
    for si, (st, d) in enumerate(sorted(df.groupby("station"), key=lambda x: x[0])):
        d = d.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp").asfreq("1h")
        F, seq, y = station_features(d, depth_col, soil, exog)
        names = list(F.columns)
        T = np.column_stack([y.shift(-h).to_numpy() for h in range(1, MAXH + 1)])
        pos = np.arange(len(d))
        ok = F.notna().all(axis=1).to_numpy() & np.isfinite(T[:, hcols]).all(axis=1) & (pos >= window_h - 1)
        ok &= (pos % stride == 0)
        ok &= y.notna().to_numpy()
        sel = np.flatnonzero(ok)
        X.append(F.to_numpy("float32")[sel])
        Y.append(T[sel].astype("float32"))
        t_start = (d.index[0] - t0).total_seconds() / 3600
        OT.append(t_start + sel.astype("float64"))
        ST.append(np.full(len(sel), si, dtype="int32"))
        POS.append(sel.astype("int32"))
        seqs.append(seq)
        starts.append(t_start)
    if not X or sum(len(x) for x in X) == 0:
        raise ValueError("no hay muestras validas (revise faltantes en el dataset)")
    seq_cols = soil + exog + ["hsin", "hcos"]
    Xc = np.concatenate(X)
    return SimpleNamespace(
        X=Xc, y0=Xc[:, names.index("y_lag0")].copy(), Y=np.concatenate(Y), ot=np.concatenate(OT), st=np.concatenate(ST), pos=np.concatenate(POS),
        seq=seqs, seq_start_h=starts, seq_cols=seq_cols, feat_names=names, window_h=window_h,
        y_col_idx=seq_cols.index(depth_col), eval_horizons=eval_horizons, hcols=hcols, depth_col=depth_col,
        total_h=float((df["timestamp"].max() - t0).total_seconds() / 3600),
    )
