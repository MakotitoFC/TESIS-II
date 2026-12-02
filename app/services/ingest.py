"""Ingesta, validacion de esquema, limpieza documentada y descarga NASA POWER / SoilGrids.

Esquema canonico (nombres de columna): timestamp, station, sm_10, sm_30, sm_60 (m3/m3),
T2M (C), RH2M (%), WS2M (m/s), PRECTOT (mm/h), SWDOWN (W/m2). Opcionales: ETO, IRRIG_MM.
No se manejan claves: NASA POWER y SoilGrids son publicas.
"""
import hashlib
import io
import json
from datetime import datetime

from ..core.config import get_config, path_of
from ..core.db import connect

REQUIRED = ["timestamp", "station", "sm_10", "sm_30", "sm_60", "T2M", "RH2M", "WS2M", "PRECTOT", "SWDOWN"]
OPTIONAL = ["ETO", "IRRIG_MM"]
PHYS_RANGE = {
    "sm_10": (0.02, 0.60), "sm_30": (0.02, 0.60), "sm_60": (0.02, 0.60),
    "T2M": (-30, 55), "RH2M": (0, 100), "WS2M": (0, 50), "PRECTOT": (0, 150), "SWDOWN": (0, 1400),
    "ETO": (0, 2.0), "IRRIG_MM": (0, 100),
}
MAX_UPLOAD_MB = 50
MAX_INTERP_H = 3


def read_table(raw: bytes, filename: str):
    import pandas as pd

    if len(raw) > MAX_UPLOAD_MB * 1e6:
        raise ValueError(f"archivo mayor a {MAX_UPLOAD_MB} MB")
    name = filename.lower()
    if name.endswith(".parquet"):
        return pd.read_parquet(io.BytesIO(raw))
    if name.endswith(".csv"):
        return pd.read_csv(io.BytesIO(raw))
    raise ValueError("formato no soportado (use .csv o .parquet)")


def validate_schema(df) -> list[str]:
    errs = []
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        errs.append(f"faltan columnas: {missing}")
    return errs


def clean_and_standardize(df):
    """Devuelve (df_limpio_horario, bitacora). Fuera de rango -> NaN; interpola <= 3 h; float32."""
    import numpy as np
    import pandas as pd

    log = {"filas_entrada": int(len(df)), "fuera_de_rango": {}, "interpolados": {}, "duplicados_eliminados": 0}
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True).dt.tz_localize(None)
    df = df.dropna(subset=["timestamp"])
    df["station"] = df["station"].astype(str)
    before = len(df)
    df = df.drop_duplicates(subset=["station", "timestamp"], keep="first")
    log["duplicados_eliminados"] = int(before - len(df))
    num_cols = [c for c in REQUIRED[2:] + OPTIONAL if c in df.columns]

    out = []
    for st, d in df.groupby("station"):
        d = d.set_index("timestamp").sort_index()[num_cols].apply(pd.to_numeric, errors="coerce")
        d = d.resample("1h").mean()  # sensores de 15 min -> hora
        for c in num_cols:
            lo, hi = PHYS_RANGE[c]
            bad = (d[c] < lo) | (d[c] > hi)
            if bad.any():
                log["fuera_de_rango"][f"{st}:{c}"] = int(bad.sum())
                d.loc[bad, c] = np.nan
            na_before = int(d[c].isna().sum())
            d[c] = d[c].interpolate(limit=MAX_INTERP_H, limit_area="inside")
            filled = na_before - int(d[c].isna().sum())
            if filled:
                log["interpolados"][f"{st}:{c}"] = filled
        d["station"] = st
        out.append(d.reset_index())
    res = pd.concat(out, ignore_index=True)
    for c in num_cols:
        res[c] = res[c].astype("float32")
    log["filas_salida"] = int(len(res))
    return res, log


def save_dataset(df, name: str, source: str, license_: str, log: dict, provenance: str = "retrospectivo") -> int:
    out_dir = path_of("data_processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    con = connect()
    with con:
        cur = con.execute(
            "INSERT INTO datasets(name,source,license,rows) VALUES(?,?,?,?)",
            (name, source, license_, int(len(df))),
        )
        ds_id = cur.lastrowid
        p = out_dir / f"dataset_{ds_id}.parquet"
        df.to_parquet(p, compression="zstd", index=False)
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        con.execute("UPDATE datasets SET path=?, sha256=? WHERE id=?", (str(p), sha, ds_id))
        for st in sorted(df["station"].unique()):
            con.execute(
                "INSERT INTO stations(dataset_id,code,meta_json) VALUES(?,?,?)",
                (ds_id, st, json.dumps({"provenance": provenance})),
            )
    con.close()
    log["provenance"] = provenance
    (path_of("runs") / f"cleaning_dataset_{ds_id}.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), "utf-8")
    return ds_id


def load_dataset(ds_id: int, columns: list[str] | None = None):
    import pandas as pd

    con = connect()
    row = con.execute("SELECT path FROM datasets WHERE id=?", (ds_id,)).fetchone()
    con.close()
    if not row:
        raise KeyError("dataset no encontrado")
    return pd.read_parquet(row[0], columns=columns)


# ---------------- Descargas publicas (sin claves) ----------------
NASA_PARAMS = "T2M,RH2M,WS2M,PRECTOTCORR,ALLSKY_SFC_SW_DWN"


def fetch_nasa_power(lat: float, lon: float, start: str, end: str, station: str):
    """NASA POWER horario (API publica). Fechas AAAAMMDD. Por bloques anuales para no saturar."""
    import httpx
    import pandas as pd

    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("coordenadas invalidas")
    s, e = datetime.strptime(start, "%Y%m%d"), datetime.strptime(end, "%Y%m%d")
    if e < s or (e - s).days > 366 * 3:
        raise ValueError("rango invalido o mayor a 3 anios")
    frames = []
    cur = s
    with httpx.Client(timeout=60) as cli:
        while cur <= e:
            blk_end = min(datetime(cur.year, 12, 31), e)
            r = cli.get(
                "https://power.larc.nasa.gov/api/temporal/hourly/point",
                params={"parameters": NASA_PARAMS, "community": "AG", "longitude": lon, "latitude": lat,
                        "start": cur.strftime("%Y%m%d"), "end": blk_end.strftime("%Y%m%d"), "format": "JSON"},
            )
            r.raise_for_status()
            p = r.json()["properties"]["parameter"]
            df = pd.DataFrame(p)
            df.index = pd.to_datetime(df.index, format="%Y%m%d%H")
            frames.append(df)
            cur = datetime(cur.year + 1, 1, 1)
    d = pd.concat(frames).replace(-999, float("nan"))
    d = d.rename(columns={"PRECTOTCORR": "PRECTOT", "ALLSKY_SFC_SW_DWN": "SWDOWN"})
    d = d.reset_index().rename(columns={"index": "timestamp"})
    d["station"] = station
    return d  # sin humedad del suelo: debe unirse con datos de sensores (Kaggle u otros)


def fetch_soilgrids(lat: float, lon: float) -> dict:
    """SoilGrids v2 (REST publico, limite de tasa): textura y densidad por profundidad."""
    import httpx

    props = ["clay", "sand", "silt", "bdod"]
    depths = ["0-5cm", "5-15cm", "15-30cm", "30-60cm"]
    params = [("lon", lon), ("lat", lat), ("value", "mean")]
    params += [("property", p) for p in props] + [("depth", d) for d in depths]
    r = httpx.get("https://rest.isric.org/soilgrids/v2.0/properties/query", params=params, timeout=60)
    r.raise_for_status()
    out = {}
    for layer in r.json()["properties"]["layers"]:
        f = layer["unit_measure"]["d_factor"] or 1  # SoilGrids guarda g/kg x10 y cg/cm3: dividir por d_factor; el punto puede ser nulo
        out[layer["name"]] = {d["label"]: (None if d["values"]["mean"] is None else d["values"]["mean"] / f) for d in layer["depths"]}
    return out
