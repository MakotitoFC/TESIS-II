"""Estadistica descriptiva con interpretacion automatica (reglas), ACF, huecos, LTTB y validacion de grupos."""
from ..core.config import get_config
from .ingest import PHYS_RANGE

MAX_GAP_H = 6
MIN_PART_H = 336  # 14 dias utiles minimos por particion de val/test


def _max_nan_run(s) -> int:
    """Racha maxima de NaN consecutivos (el remuestreo horario rellena huecos con NaN)."""
    import numpy as np

    a = s.isna().to_numpy().astype(np.int8)
    if not a.any():
        return 0
    edges = np.flatnonzero(np.diff(np.concatenate(([0], a, [0]))))
    return int((edges[1::2] - edges[::2]).max())


NUM_ORDER = ["sm_10", "sm_30", "sm_60", "T2M", "RH2M", "WS2M", "PRECTOT", "SWDOWN", "ETO", "IRRIG_MM"]
SM_JUMP = 0.05  # salto fisico maximo de humedad en 1 h (m3/m3)


def numeric_cols(df) -> list[str]:
    return [c for c in NUM_ORDER if c in df.columns]


def interpret(var: str, r: dict) -> str:
    """Texto '¿Que significa?' generado por reglas simples y verificables."""
    notes = []
    if r["missing_pct"] > 10:
        notes.append(f"{r['missing_pct']:.1f} % de faltantes: revisar sensor antes de entrenar")
    elif r["missing_pct"] > 0:
        notes.append(f"{r['missing_pct']:.1f} % de faltantes: tolerable tras interpolar <= 3 h")
    if var == "PRECTOT" and r["median"] == 0:
        notes.append("lluvia intermitente (mediana 0): usar metricas robustas, no solo media")
    elif abs(r["skew"]) > 1:
        notes.append("distribucion asimetrica: la mediana describe mejor que la media")
    if var.startswith("sm_") and r["std"] < 0.01:
        notes.append("variacion muy baja: puede ser sensor atascado o suelo saturado")
    if r["n"] < 24 * 30:
        notes.append("menos de 30 dias: poca evidencia estacional")
    return "; ".join(notes) or "sin alertas"


def describe(df, by: str = "station") -> list[dict]:
    rows = []
    for g, d in df.groupby(by):
        for c in numeric_cols(df):
            s = d[c].astype("float64")
            n = int(s.notna().sum())
            if n < 3:
                continue
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            r = {"group": g, "var": c, "n": n, "mean": float(s.mean()), "std": float(s.std()),
                 "median": float(s.median()), "iqr": float(q3 - q1), "skew": float(s.skew()),
                 "kurt": float(s.kurt()), "missing_pct": float(100 * (1 - n / len(s)))}
            r["interpretation"] = interpret(c, r)
            rows.append(r)
    return rows


def acf_at(s, lags=(1, 24, 168)) -> dict:
    import numpy as np

    x = s.astype("float64").interpolate(limit_direction="both").to_numpy()
    x = x - x.mean()
    if len(x) < max(lags) + 10 or x.std() == 0:
        return {}
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac = ac / ac[0]
    return {int(k): float(ac[k]) for k in lags}


def acf_table(df, station: str, var: str, max_lag: int = 168) -> dict:
    import numpy as np

    d = df[df["station"] == station].sort_values("timestamp")
    s = d[var]
    vals = acf_at(s, tuple(range(0, max_lag + 1)))
    if not vals:
        return {"lags": [], "acf": [], "text": "serie demasiado corta o constante"}
    a24, a168 = vals.get(24, 0), vals.get(168, 0)
    text = []
    text.append("ciclo diurno marcado (ACF 24 h > 0.5): justifica ventanas >= 24 h" if a24 > 0.5
                else "ciclo diurno debil (ACF 24 h <= 0.5)")
    text.append("memoria semanal relevante (ACF 168 h > 0.3): respalda ventana de 168 h" if a168 > 0.3
                else "memoria semanal baja (ACF 168 h <= 0.3): ventana larga aporta poco para esta variable")
    return {"lags": list(vals.keys()), "acf": list(vals.values()), "acf24": a24, "acf168": a168, "text": "; ".join(text)}


def correlation(df, method: str = "spearman") -> dict:
    cols = numeric_cols(df)
    c = df[cols].astype("float64").corr(method=method)
    strong = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            v = c.loc[a, b]
            if abs(v) >= 0.7:
                strong.append(f"{a}~{b}: {v:+.2f}")
    text = ("correlaciones fuertes (|rho| >= 0.7): " + ", ".join(strong) + " -> posible redundancia de variables"
            if strong else "sin correlaciones fuertes (|rho| >= 0.7) entre variables")
    return {"cols": cols, "matrix": [[None if v != v else round(float(v), 3) for v in row] for row in c.values.tolist()], "text": text}


def missing_by_day(df, station: str) -> dict:
    d = df[df["station"] == station].copy()
    d["day"] = d["timestamp"].dt.floor("D")
    cols = numeric_cols(df)
    m = d.groupby("day")[cols].agg(lambda s: float(s.isna().mean() * 100))
    if len(m) > 400:  # limitar tamano enviado al navegador
        m = m.resample("7D").mean()
    return {"days": [str(x.date()) for x in m.index], "cols": cols,
            "pct": [[round(v, 1) for v in row] for row in m.values.tolist()]}


def lttb(xs, ys, n: int = 5000):
    """Largest-Triangle-Three-Buckets: reduce puntos manteniendo la forma (para graficar)."""
    import numpy as np

    xs, ys = np.asarray(xs, dtype="float64"), np.asarray(ys, dtype="float64")
    ok = ~np.isnan(ys)
    xs, ys = xs[ok], ys[ok]
    m = len(xs)
    if n >= m or n < 3:
        return xs.tolist(), ys.tolist()
    sel = [0]
    every = (m - 2) / (n - 2)
    a = 0
    for i in range(n - 2):
        s = int((i + 1) * every) + 1
        e = min(int((i + 2) * every) + 1, m)
        avg_x, avg_y = xs[s:e].mean(), ys[s:e].mean()
        rs, re = int(i * every) + 1, int((i + 1) * every) + 1
        area = np.abs((xs[a] - avg_x) * (ys[rs:re] - ys[a]) - (xs[a] - xs[rs:re]) * (avg_y - ys[a]))
        a = rs + int(area.argmax())
        sel.append(a)
    sel.append(m - 1)
    return xs[sel].tolist(), ys[sel].tolist()


def histogram(df, var: str, bins: int = 30) -> dict:
    import numpy as np

    s = df[var].dropna().astype("float64").to_numpy()
    if len(s) == 0:
        return {"edges": [], "counts": []}
    counts, edges = np.histogram(s, bins=bins)
    return {"edges": [round(float(x), 4) for x in edges], "counts": counts.tolist()}


def validate_groups(df, meta: dict | None = None) -> dict:
    """Validacion de grupos/estaciones y chequeos de fuga para el split cronologico."""
    import numpy as np

    cfg = get_config()
    gap_h = cfg["time"]["gap_h"]
    sp = cfg["splits"]
    checks, ok = [], True

    def add(name, passed, detail, warn=False):
        """warn=True: limitacion documentable, no invalida el dataset."""
        nonlocal ok
        if not passed and not warn:
            ok = False
        checks.append({"check": name, "ok": bool(passed), "level": "ok" if passed else ("warn" if warn else "fail"), "detail": detail})

    add("duplicados (estacion, timestamp)", not df.duplicated(["station", "timestamp"]).any(), "sin duplicados" if not df.duplicated(["station", "timestamp"]).any() else "hay duplicados")
    per = df.groupby("station")
    sizes = per.size()
    med = float(sizes.median())
    small = [s for s, n in sizes.items() if n < 0.2 * med]
    add("balance de estaciones", not small, f"filas por estacion: {sizes.to_dict()}" + (f"; muy pequenas: {small}" if small else ""))

    split_info, long_runs, short_parts = {}, [], []
    for st, d in per:
        d = d.sort_values("timestamp")
        for c in numeric_cols(df):
            run = _max_nan_run(d[c])
            if run > MAX_GAP_H:
                long_runs.append(f"{st}:{c}={run} h")
        ts = d["timestamp"].reset_index(drop=True)
        n = len(ts)
        i_dev, i_val = int(n * sp["dev"]), int(n * (sp["dev"] + sp["val"]))
        t_dev_end, t_val_start = ts.iloc[i_dev - 1], ts.iloc[min(i_dev + gap_h, n - 1)]
        t_val_end, t_test_start = ts.iloc[i_val - 1], ts.iloc[min(i_val + gap_h, n - 1)]
        split_info[st] = {
            "dev": f"{ts.iloc[0].date()} -> {t_dev_end.date()}",
            "val": f"{t_val_start.date()} -> {t_val_end.date()}",
            "test": f"{t_test_start.date()} -> {ts.iloc[-1].date()}",
            "filas_utiles_aprox": {"dev": i_dev, "val": max(0, i_val - i_dev - gap_h), "test": max(0, n - i_val - gap_h)},
            "gap_real_dev_val_h": float((t_val_start - t_dev_end).total_seconds() / 3600),
            "gap_real_val_test_h": float((t_test_start - t_val_end).total_seconds() / 3600),
        }
        u = split_info[st]["filas_utiles_aprox"]
        if min(u["val"], u["test"]) < MIN_PART_H:
            short_parts.append(f"{st} (val {u['val']} h, test {u['test']} h)")
    add(f"huecos de datos > {MAX_GAP_H} h consecutivos", not long_runs,
        "sin huecos largos" if not long_runs else f"huecos largos (las ventanas que los crucen se descartan): {long_runs[:8]}")
    add(f"particiones utiles >= {MIN_PART_H} h (val y test)", not short_parts,
        "tamano suficiente" if not short_parts else f"serie corta tras aplicar la brecha: {short_parts}", warn=True)
    leak = [s for s, v in split_info.items() if v["gap_real_dev_val_h"] < gap_h or v["gap_real_val_test_h"] < gap_h]
    add(f"brecha >= {gap_h} h entre dev/val/test", not leak, "sin fuga entre particiones" if not leak else f"revisar: {leak}")
    n_st = df["station"].nunique()
    add("estaciones para separar por grupo", n_st >= 3,
        f"{n_st} estacion(es): " + ("separacion por estacion posible" if n_st >= 3 else "con < 3 estaciones solo es viable el corte cronologico; documentar esta limitacion"),
        warn=True)

    bad_range = {}
    for c, (lo, hi) in PHYS_RANGE.items():
        if c in df.columns:
            k = int(((df[c] < lo) | (df[c] > hi)).sum())
            if k:
                bad_range[c] = k
    add("valores en rango fisico", not bad_range, "todos en rango" if not bad_range else f"fuera de rango: {bad_range}")
    jumps = 0
    for c in ("sm_10", "sm_30", "sm_60"):
        if c in df.columns:
            for _, d in per:
                jumps += int((d.sort_values("timestamp")[c].diff().abs() > SM_JUMP).sum())
    add(f"saltos de humedad > {SM_JUMP} m3/m3 por hora", jumps == 0,
        f"{jumps} saltos sospechosos (pueden ser riego/lluvia real; revisar)" if jumps else "sin saltos sospechosos", warn=True)
    return {"ok": ok, "checks": checks, "split": split_info}
