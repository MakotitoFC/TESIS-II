"""Evapotranspiracion de referencia: FAO-56 Penman-Monteith DIARIA + reparto horario por radiacion.

Simplificacion respecto de PM horario: se calcula el dia completo y se reparte entre las horas segun la radiacion
(90 %) y de forma uniforme (10 %). Si el dataset ya trae ETO horario (p. ej. Open-Meteo), se usa tal cual.
"""
import numpy as np
import pandas as pd


def e0(t):
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))


def ra_daily(lat_deg, doy):
    """Radiacion extraterrestre diaria (MJ m-2 dia-1), FAO-56 ec. 21."""
    phi = np.radians(lat_deg)
    dr = 1 + 0.033 * np.cos(2 * np.pi / 365 * doy)
    dec = 0.409 * np.sin(2 * np.pi / 365 * doy - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(dec), -1, 1))
    return 24 * 60 / np.pi * 0.082 * dr * (ws * np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.sin(ws))


def eto_daily(tmax, tmin, tmean, rh_mean, u2, rs_mj, lat_deg, doy, elev=0.0):
    """ETo diaria (mm/dia). u2 a 2 m (m/s), rs en MJ m-2 dia-1."""
    P = 101.3 * ((293 - 0.0065 * elev) / 293) ** 5.26
    gamma = 0.000665 * P
    es = (e0(tmax) + e0(tmin)) / 2
    ea = np.clip(rh_mean, 1, 100) / 100 * e0(tmean)
    delta = 4098 * e0(tmean) / (tmean + 237.3) ** 2
    ra = ra_daily(lat_deg, doy)
    rso = (0.75 + 2e-5 * elev) * ra
    rns = 0.77 * rs_mj
    ratio = np.clip(rs_mj / np.maximum(rso, 1e-6), 0.3, 1.0)
    rnl = 4.903e-9 * (((tmax + 273.16) ** 4 + (tmin + 273.16) ** 4) / 2) * (0.34 - 0.14 * np.sqrt(ea)) * (1.35 * ratio - 0.35)
    rn = rns - rnl
    et = (0.408 * delta * rn + gamma * 900 / (tmean + 273) * u2 * (es - ea)) / (delta + gamma * (1 + 0.34 * u2))
    return np.maximum(et, 0.0)


def eto_hourly(df: pd.DataFrame, lat_deg: float, elev: float = 0.0) -> np.ndarray:
    """df horario con timestamp, T2M, RH2M, WS2M (m/s a 2 m), SWDOWN (W/m2) y opcionalmente ETO. Devuelve mm/h."""
    if "ETO" in df and df["ETO"].notna().mean() > 0.95:
        return df["ETO"].interpolate(limit_direction="both").clip(lower=0).to_numpy()
    d = df.set_index("timestamp")[["T2M", "RH2M", "WS2M", "SWDOWN"]].interpolate(limit_direction="both")
    day = d.index.normalize()
    g = d.groupby(day)
    rs_mj = g["SWDOWN"].apply(lambda s: s.clip(lower=0).sum() * 3600 / 1e6)
    e = eto_daily(g["T2M"].max(), g["T2M"].min(), g["T2M"].mean(), g["RH2M"].mean(), g["WS2M"].mean(), rs_mj, lat_deg, g["T2M"].mean().index.dayofyear, elev)
    rs_h = d["SWDOWN"].clip(lower=0)
    tot, cnt = rs_h.groupby(day).transform("sum"), rs_h.groupby(day).transform("count")
    w = 0.9 * np.where(tot > 0, rs_h / tot.where(tot > 0, 1), 1.0 / cnt) + 0.1 / cnt
    return (pd.Series(np.asarray(e), index=g["T2M"].mean().index).reindex(day).to_numpy() * np.asarray(w))
