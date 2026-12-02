"""Perfil de sitio: clima (Open-Meteo/ERA5-Land o un dataset de la app), suelo (SoilGrids o manual) y cultivo.

Todo sitio es SIMULADO: el clima de reanalisis no incluye riego ni el microclima del predio, y el suelo se estima por pedotransferencia.
"""
import datetime as dt
import json
import re
import uuid

import numpy as np
import pandas as pd

from ..core.config import path_of
from . import crops, soil
from .eto import eto_hourly

OM_VARS = "et0_fao_evapotranspiration,precipitation,temperature_2m,relative_humidity_2m,shortwave_radiation"
TZ_RE = re.compile(r"^[A-Za-z_]+(/[A-Za-z_\-]+){0,2}$")
OM_DELAY_DAYS = 6  # ERA5-Land llega con ~5 dias de retraso


def parse_open_meteo(js: dict) -> pd.DataFrame:
    h = js["hourly"]
    df = pd.DataFrame({"timestamp": pd.to_datetime(h["time"]), "ETO": h["et0_fao_evapotranspiration"], "PRECTOT": h["precipitation"],
                       "T2M": h["temperature_2m"], "RH2M": h["relative_humidity_2m"], "SWDOWN": h["shortwave_radiation"]})
    if df[["ETO", "PRECTOT"]].isna().mean().max() > 0.02:
        raise ValueError("Open-Meteo devolvio demasiados valores nulos en ETo/precipitacion")
    df["ETO"] = df["ETO"].interpolate(limit_direction="both").clip(lower=0)
    df["PRECTOT"] = df["PRECTOT"].fillna(0.0).clip(lower=0)
    return df


def fetch_open_meteo(lat: float, lon: float, start: str, days: int, tz: str) -> pd.DataFrame:
    import httpx

    if not TZ_RE.match(tz):
        raise ValueError("zona horaria invalida")
    s = dt.date.fromisoformat(start)
    e = s + dt.timedelta(days=days - 1)
    if e > dt.date.today() - dt.timedelta(days=OM_DELAY_DAYS):
        raise ValueError(f"ERA5-Land llega con ~{OM_DELAY_DAYS} dias de retraso: la fecha final debe ser anterior a {dt.date.today() - dt.timedelta(days=OM_DELAY_DAYS)}")
    r = httpx.get("https://archive-api.open-meteo.com/v1/archive", timeout=60,
                  params={"latitude": lat, "longitude": lon, "start_date": s.isoformat(), "end_date": e.isoformat(), "hourly": OM_VARS, "timezone": tz})
    r.raise_for_status()
    return parse_open_meteo(r.json())


def climate_from_dataset(ds_id: int, station: str, lat: float) -> pd.DataFrame:
    from ..services.ingest import load_dataset

    df = load_dataset(ds_id)
    d = df[df["station"] == station].sort_values("timestamp").reset_index(drop=True)
    need = ["T2M", "RH2M", "WS2M", "SWDOWN", "PRECTOT"]
    if d.empty or any(c not in d for c in need):
        raise ValueError("el dataset/estacion no tiene el clima necesario (T2M, RH2M, WS2M, SWDOWN, PRECTOT)")
    d = d.copy()
    d["ETO"] = eto_hourly(d, lat)
    d["PRECTOT"] = d["PRECTOT"].fillna(0.0).clip(lower=0)
    return d[["timestamp", "ETO", "PRECTOT", "T2M", "RH2M", "SWDOWN"]]


def build_site(name, source, climate: pd.DataFrame, lat, lon, crop, soil_cfg, p=None, zr=None, eff=0.9, ym_kg_ha=None, tz="America/Lima", extra_notes=()):
    if crop not in crops.CROPS:
        raise ValueError(f"cultivo no disponible: {list(crops.CROPS)}")
    n = min(len(climate), crops.season_days(crop) * 24)
    if n < 30 * 24:
        raise ValueError(f"el clima cubre solo {len(climate) // 24} dias; se necesitan >= 30")
    climate = climate.iloc[:n].reset_index(drop=True)
    sc = dict(soil_cfg)
    if sc.get("cc") is not None and sc.get("pmp") is not None:
        cc, pmp, src = float(sc["cc"]), float(sc["pmp"]), sc.get("source", "manual")
    else:
        sr = soil.saxton_rawls(sc["sand"], sc["clay"], sc.get("om", 1.5))
        cc, pmp, src = sr["theta_fc"], sr["theta_pmp"], sc.get("source", "Saxton y Rawls (2006) con la textura indicada")
    p = float(p if p is not None else crops.CROPS[crop]["p"])
    zr = float(zr if zr is not None else crops.default_zr(crop))
    if not (0 < pmp < cc < 0.6) or not (0 < p < 1) or not (0.1 <= zr <= 3) or not (0.3 < eff <= 1):
        raise ValueError("parametros de suelo, cultivo o eficiencia fuera de rango")
    sid = "s" + uuid.uuid4().hex[:8]
    out = path_of("runs") / f"site_{sid}"
    out.mkdir(parents=True, exist_ok=True)
    climate.to_parquet(out / "climate.parquet", index=False)
    notes = ["Todos los resultados sobre este sitio son SIMULADOS (provenance = simulado).", crops.NOTE,
             "Suelo: capacidad de campo y marchitez por pedotransferencia; materia organica supuesta 1,5 % si no se indica." if "Saxton" in src else "Suelo ingresado manualmente.", *extra_notes]
    prof = {"site_id": sid, "name": name, "source": source, "lat": lat, "lon": lon, "tz": tz, "crop": crop, "start": str(climate["timestamp"].iloc[0]), "hours": n,
            "soil": {**{k: sc.get(k) for k in ("sand", "clay", "om")}, "cc": cc, "pmp": pmp, "source": src}, "p": p, "zr": zr, "eff": eff,
            "ky": crops.CROPS[crop]["ky"], "ym_kg_ha": ym_kg_ha, "provenance": "simulado",
            "climate_summary": {"dias": n // 24, "eto_mm": round(float(climate["ETO"].sum()), 1), "lluvia_mm": round(float(climate["PRECTOT"].sum()), 1)},
            "taw_mm": round((cc - pmp) * 1000 * zr, 1), "raw_mm": round(p * (cc - pmp) * 1000 * zr, 1), "notes": notes}
    (out / "profile.json").write_text(json.dumps(prof, ensure_ascii=False), "utf-8")
    return prof


def load_site(site_id: str):
    d = path_of("runs") / f"site_{site_id}"
    if not site_id.isalnum() or not (d / "profile.json").exists():
        raise FileNotFoundError("sitio no encontrado")
    return json.loads((d / "profile.json").read_text("utf-8")), pd.read_parquet(d / "climate.parquet")
