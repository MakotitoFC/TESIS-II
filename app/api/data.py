"""Rutas del modulo de datos (Fase 1). pandas se importa de forma perezosa para mantener la app liviana."""
import json
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from ..core.config import get_config
from ..core.db import connect

router = APIRouter(prefix="/data")
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parents[1] / "templates"))

PROVENANCE = ["simulado", "retrospectivo", "experimental"]


class NasaReq(BaseModel):
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    start: str = Field(pattern=r"^\d{8}$")
    end: str = Field(pattern=r"^\d{8}$")
    station: str = Field(min_length=1, max_length=40, pattern=r"^[\w\-]+$")


class StationMeta(BaseModel):
    code: str
    lat: float | None = Field(default=None, ge=-90, le=90)
    lon: float | None = Field(default=None, ge=-180, le=180)
    crop: str | None = None
    soil: str | None = None
    root_depth_m: float | None = Field(default=None, gt=0, le=3)
    theta_cc: float | None = Field(default=None, gt=0, lt=1)
    theta_pmp: float | None = Field(default=None, gt=0, lt=1)
    p_depletion: float | None = Field(default=None, gt=0, lt=1)
    phenology: str | None = None  # p. ej. "inicial:2024-01-01;desarrollo:2024-02-01"
    provenance: str = "retrospectivo"


def _datasets():
    con = connect()
    rows = con.execute("SELECT id,name,source,license,rows,created_at FROM datasets ORDER BY id DESC").fetchall()
    con.close()
    return [dict(zip(["id", "name", "source", "license", "rows", "created_at"], r)) for r in rows]


@router.get("", response_class=HTMLResponse)
def data_home(request: Request):
    return templates.TemplateResponse(request, "data.html", {"datasets": _datasets()})


@router.put("/upload")
async def upload(request: Request, name: str):
    from ..services import ingest

    raw = await request.body()
    try:
        df = ingest.read_table(raw, name)
        errs = ingest.validate_schema(df)
        if errs:
            raise HTTPException(422, "; ".join(errs) + f". Columnas requeridas: {ingest.REQUIRED}")
        clean, log = ingest.clean_and_standardize(df)
        ds_id = ingest.save_dataset(clean, Path(name).stem[:60], "carga manual", "definir en metadatos", log)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"id": ds_id, "log": log}


@router.post("/synthetic")
def synthetic():
    from ..services import ingest
    from ..services.synth import make_synthetic

    clean, log = ingest.clean_and_standardize(make_synthetic())
    ds_id = ingest.save_dataset(clean, "SINTETICO-demo", "generador interno (solo pruebas)", "n/a", log, provenance="simulado")
    return {"id": ds_id, "log": log}


@router.post("/nasa")
def nasa(req: NasaReq):
    from ..services import ingest

    try:
        raw = ingest.fetch_nasa_power(req.lat, req.lon, req.start, req.end, req.station)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:  # red/API
        raise HTTPException(502, f"NASA POWER no disponible: {type(e).__name__}")
    # NASA POWER no trae humedad del suelo: se guardan columnas de suelo vacias hasta unir sensores
    for c in ("sm_10", "sm_30", "sm_60"):
        raw[c] = float("nan")
    clean, log = ingest.clean_and_standardize(raw)
    ds_id = ingest.save_dataset(clean, f"NASA-{req.station}", "NASA POWER (API publica)", "NASA POWER: uso libre con atribucion", log)
    return {"id": ds_id, "nota": "sin humedad del suelo: unir con datos de sensores antes de entrenar", "log": log}


@router.get("/{ds_id}", response_class=HTMLResponse)
def dataset_page(request: Request, ds_id: int):
    con = connect()
    ds = con.execute("SELECT id,name,source,license,rows,sha256 FROM datasets WHERE id=?", (ds_id,)).fetchone()
    if not ds:
        con.close()
        raise HTTPException(404, "dataset no encontrado")
    st = con.execute("SELECT code,lat,lon,crop,soil,root_depth_m,theta_cc,theta_pmp,p_depletion,meta_json FROM stations WHERE dataset_id=?", (ds_id,)).fetchall()
    con.close()
    stations = []
    for r in st:
        meta = json.loads(r[9] or "{}")
        stations.append({"code": r[0], "lat": r[1], "lon": r[2], "crop": r[3], "soil": r[4], "root_depth_m": r[5],
                         "theta_cc": r[6], "theta_pmp": r[7], "p_depletion": r[8],
                         "phenology": meta.get("phenology", ""), "provenance": meta.get("provenance", "retrospectivo")})
    return templates.TemplateResponse(request, "dataset.html", {
        "ds": dict(zip(["id", "name", "source", "license", "rows", "sha256"], ds)),
        "stations": stations, "provenance": PROVENANCE})


@router.post("/{ds_id}/meta")
def save_meta(ds_id: int, meta: StationMeta):
    if meta.provenance not in PROVENANCE:
        raise HTTPException(422, f"provenance debe ser uno de {PROVENANCE}")
    if meta.theta_cc is not None and meta.theta_pmp is not None and meta.theta_pmp >= meta.theta_cc:
        raise HTTPException(422, "theta_pmp debe ser menor que theta_cc")
    con = connect()
    with con:
        n = con.execute(
            "UPDATE stations SET lat=?,lon=?,crop=?,soil=?,root_depth_m=?,theta_cc=?,theta_pmp=?,p_depletion=?,meta_json=? "
            "WHERE dataset_id=? AND code=?",
            (meta.lat, meta.lon, meta.crop, meta.soil, meta.root_depth_m, meta.theta_cc, meta.theta_pmp, meta.p_depletion,
             json.dumps({"phenology": meta.phenology, "provenance": meta.provenance}, ensure_ascii=False), ds_id, meta.code),
        ).rowcount
    con.close()
    if not n:
        raise HTTPException(404, "estacion no encontrada")
    return {"ok": True}


@router.get("/{ds_id}/series")
def series(ds_id: int, station: str, var: str, max_points: int = 5000):
    import numpy as np

    from ..services import ingest, stats

    max_points = min(max(max_points, 100), 5000)
    df = ingest.load_dataset(ds_id, ["timestamp", "station", var])
    d = df[df["station"] == station].sort_values("timestamp")
    if d.empty:
        raise HTTPException(404, "sin datos")
    x = d["timestamp"].astype("int64").to_numpy() // 10**6  # ms
    xs, ys = stats.lttb(x, d[var].to_numpy(), max_points)
    return {"x": [int(v) for v in xs], "y": [round(float(v), 4) for v in ys], "n_original": int(len(d))}


@router.get("/{ds_id}/stats")
def dataset_stats(ds_id: int):
    from ..services import ingest, stats

    df = ingest.load_dataset(ds_id)
    return {"describe": stats.describe(df), "corr": stats.correlation(df)}


@router.get("/{ds_id}/acf")
def dataset_acf(ds_id: int, station: str, var: str):
    from ..services import ingest, stats

    df = ingest.load_dataset(ds_id, ["timestamp", "station", var])
    return stats.acf_table(df, station, var)


@router.get("/{ds_id}/missing")
def dataset_missing(ds_id: int, station: str):
    from ..services import ingest, stats

    return stats.missing_by_day(ingest.load_dataset(ds_id), station)


@router.get("/{ds_id}/hist")
def dataset_hist(ds_id: int, var: str):
    from ..services import ingest, stats

    return stats.histogram(ingest.load_dataset(ds_id, ["timestamp", "station", var]), var)


@router.get("/{ds_id}/validate")
def dataset_validate(ds_id: int):
    from ..services import ingest, stats

    return stats.validate_groups(ingest.load_dataset(ds_id))


@router.get("/{ds_id}/cleaning")
def dataset_cleaning(ds_id: int):
    from ..core.config import path_of

    p = path_of("runs") / f"cleaning_dataset_{ds_id}.json"
    if not p.exists():
        raise HTTPException(404, "sin bitacora")
    return json.loads(p.read_text("utf-8"))
