"""Datos SINTETICOS solo para probar el pipeline (no usar para resultados del articulo)."""


def make_synthetic(n_days: int = 240, stations: int = 2, seed: int = 42):
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n_days * 24, freq="h")
    h = idx.hour.values
    doy = np.arange(len(idx)) / 24
    frames = []
    for s in range(stations):
        temp = 20 + 8 * np.sin((h - 9) / 24 * 2 * np.pi) + 3 * np.sin(doy / 30) + rng.normal(0, 1, len(idx))
        rh = np.clip(70 - 25 * np.sin((h - 9) / 24 * 2 * np.pi) + rng.normal(0, 5, len(idx)), 15, 100)
        ws = np.abs(rng.normal(2.0, 1.0, len(idx)))
        sw = np.clip(900 * np.sin((h - 6) / 12 * np.pi), 0, None) * rng.uniform(0.6, 1.0, len(idx))
        rain = np.where(rng.random(len(idx)) < 0.02, rng.exponential(4, len(idx)), 0.0)
        eto = np.clip(0.0004 * sw * (1 + (temp - 20) / 40) * (1.3 - rh / 200), 0, None)
        sm = np.zeros((len(idx), 3))
        sm[0] = [0.26, 0.27, 0.28]
        depth_scale = np.array([1.0, 0.6, 0.3])
        for t in range(1, len(idx)):
            irr = 3.0 if (sm[t - 1, 0] < 0.20 and 6 <= h[t] <= 8) else 0.0
            gain = (rain[t] + irr) / 400.0
            loss = eto[t] * 0.8 / 400.0
            sm[t, 0] = sm[t - 1, 0] + gain - loss * depth_scale[0]
            sm[t, 1] = sm[t - 1, 1] + 0.15 * (sm[t - 1, 0] - sm[t - 1, 1]) - loss * depth_scale[1] * 0.5
            sm[t, 2] = sm[t - 1, 2] + 0.08 * (sm[t - 1, 1] - sm[t - 1, 2]) - loss * depth_scale[2] * 0.5
            sm[t] = np.clip(sm[t], 0.10, 0.34)
        sm += rng.normal(0, 0.002, sm.shape)
        df = pd.DataFrame({
            "timestamp": idx, "station": f"SINT-{s + 1}",
            "sm_10": sm[:, 0], "sm_30": sm[:, 1], "sm_60": sm[:, 2],
            "T2M": temp, "RH2M": rh, "WS2M": ws, "PRECTOT": rain, "SWDOWN": sw,
        })
        # huecos y valores fuera de rango para ejercitar la validacion
        drop = rng.choice(len(idx), size=len(idx) // 50, replace=False)
        df.loc[drop, "sm_30"] = np.nan
        df.loc[rng.choice(len(idx), 3, replace=False), "T2M"] = 99.0
        frames.append(df)
    return pd.concat(frames, ignore_index=True)
