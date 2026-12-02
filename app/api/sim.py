"""Rutas del simulador FAO-56 y MPC (Fase 3b)."""
import json
import uuid
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from ..core.config import path_of
from ..core.db import connect
from ..core.jobs import jobs
from ..sim import crops, site as site_mod, soil as soil_mod

router = APIRouter(prefix="/sim")
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parents[1] / "templates"))
Crop = Literal["tomate", "maiz", "papa", "pimiento"]
Climate = Literal["normal", "seco", "humedo", "ola_calor", "mas2c", "arido"]


class SoilIn(BaseModel):
    sand: float | None = Field(default=None, ge=0, le=100)
    clay: float | None = Field(default=None, ge=0, le=100)
    om: float = Field(default=1.5, ge=0, le=12)
    cc: float | None = Field(default=None, gt=0, lt=0.6)
    pmp: float | None = Field(default=None, gt=0, lt=0.6)


class SiteBase(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    crop: Crop
    soil: SoilIn | None = None
    p: float | None = Field(default=None, gt=0, lt=1)
    zr: float | None = Field(default=None, ge=0.1, le=3)
    eff: float = Field(default=0.9, gt=0.3, le=1)
    ym_kg_ha: float | None = Field(default=None, gt=0, le=500000)


class SiteOM(SiteBase):
    start: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    tz: str = "America/Lima"
    soilgrids: bool = False


class SiteDS(SiteBase):
    dataset_id: int
    station: str = Field(min_length=1, max_length=40)


class Scn(BaseModel):
    climate: Climate = "normal"
    quota_factor: float = Field(default=1.0, ge=0.3, le=1.5)
    sensor_noise: float | None = Field(default=None, ge=0, le=0.05)  # DE de la humedad medida (m3/m3); lo ven el umbral y el MPC por igual
    delay_h: int = Field(default=0, ge=0, le=12)  # retardo del actuador; ninguna estrategia lo modela


class SimReq(BaseModel):
    site_id: str
    scenarios: list[Scn] = Field(min_length=1, max_length=24)
    mpc_mode: Literal["fast", "light", "paper"] = "light"
    hybrids: list[Literal["mpc_lstm", "xgb_ga"]] = Field(default_factory=list, max_length=2)  # entrenan modelos con la simulacion (LSTM requiere PyTorch)
    cal_factor: float = Field(default=1.2, ge=1.0, le=2.0)
    seed: int = Field(default=42, ge=0, le=1_000_000)
    replan_h: int | None = Field(default=None, ge=1, le=12)
    kc_bias: float | None = Field(default=None, ge=-0.3, le=0.3)
    eto_noise: float | None = Field(default=None, ge=0, le=0.5)
    rain_skill: float | None = Field(default=None, ge=0, le=1.5)
    sensor_noise: float | None = Field(default=None, ge=0, le=0.02)
    quota_mm_day: float | None = Field(default=None, ge=0.5, le=50)
    imin: float = Field(default=0.5, ge=0.05, le=5)
    imax: float = Field(default=4.0, ge=0.5, le=20)
    kwh_m3: float = Field(default=0.4, ge=0, le=5)
    price_kwh: float = Field(default=0.12, ge=0, le=2)


def _ld(p):
    return json.loads(p.read_text("utf-8"), parse_constant=lambda c: None)


@router.get("", response_class=HTMLResponse)
def page(request: Request):
    con = connect()
    ds = con.execute("SELECT id,name FROM datasets ORDER BY id DESC").fetchall()
    con.close()
    return templates.TemplateResponse(request, "sim.html", {"datasets": ds})


@router.get("/crops")
def crops_info():
    return {"crops": {k: {**v, "zr_default": crops.default_zr(k), "season_days": crops.season_days(k)} for k, v in crops.CROPS.items()}, "note": crops.NOTE}


def _soil(req: SiteBase, lat, lon, use_soilgrids):
    s = req.soil.model_dump() if req.soil else {}
    if use_soilgrids:
        try:
            tx = soil_mod.fetch_soilgrids(lat, lon)
        except ValueError as e:
            raise HTTPException(422, str(e))
        except Exception as e:  # red/API
            raise HTTPException(502, f"SoilGrids no disponible: {type(e).__name__}")
        return {"sand": tx["sand"], "clay": tx["clay"], "om": s.get("om", 1.5), "source": "SoilGrids (0-60 cm) + Saxton y Rawls"}
    if (s.get("cc") and s.get("pmp")) or (s.get("sand") is not None and s.get("clay") is not None):
        return s
    raise HTTPException(422, "indique el suelo (arena y arcilla, CC y PMP) o active SoilGrids")


@router.post("/site/open_meteo")
def site_open_meteo(req: SiteOM):
    soil_cfg = _soil(req, req.lat, req.lon, req.soilgrids)
    try:
        days = crops.season_days(req.crop)
        cl = site_mod.fetch_open_meteo(req.lat, req.lon, req.start, days, req.tz)
        return site_mod.build_site(req.name, "Open-Meteo (ERA5-Land, reanalisis: sin riego)", cl, req.lat, req.lon, req.crop, soil_cfg, req.p, req.zr, req.eff, req.ym_kg_ha, req.tz,
                                   ["Clima de reanalisis (~11 km): no incluye riego ni el microclima del predio. Citar a Open-Meteo y a Copernicus (ERA5-Land)."])
    except ValueError as e:
        raise HTTPException(422, str(e))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(502, f"Open-Meteo no disponible: {type(e).__name__}")


@router.post("/site/dataset")
def site_dataset(req: SiteDS):
    try:
        soil_cfg = _soil(req, req.lat, req.lon, False)
        cl = site_mod.climate_from_dataset(req.dataset_id, req.station, req.lat)
        return site_mod.build_site(req.name, f"dataset #{req.dataset_id} / {req.station}", cl, req.lat, req.lon, req.crop, soil_cfg, req.p, req.zr, req.eff, req.ym_kg_ha, "local",
                                   ["Clima tomado de un dataset de la app; la ETo se calcula con Penman-Monteith diario si el dataset no trae ETO."])
    except KeyError:
        raise HTTPException(404, "dataset no encontrado")
    except ValueError as e:
        raise HTTPException(422, str(e))


@router.get("/sites")
def sites():
    out = []
    for d in sorted(path_of("runs").glob("site_*"), key=lambda p: p.stat().st_mtime, reverse=True):
        if (d / "profile.json").exists():
            p = _ld(d / "profile.json")
            out.append({k: p[k] for k in ("site_id", "name", "crop", "source", "taw_mm", "raw_mm", "provenance", "climate_summary")})
    return out


@router.post("/start")
def start(req: SimReq):
    try:
        prof, _ = site_mod.load_site(req.site_id)
    except FileNotFoundError:
        raise HTTPException(404, "sitio no encontrado")
    if req.imin >= req.imax:
        raise HTTPException(422, "imin debe ser menor que imax")
    sid = "m" + uuid.uuid4().hex[:8]
    out = path_of("runs") / f"sim_{sid}"
    out.mkdir(parents=True, exist_ok=True)
    cp = out / "cfg.json"
    cp.write_text(json.dumps({**req.model_dump(), "sim_id": sid, "out_dir": str(out), "scenarios": [s.model_dump() for s in req.scenarios],
                              "paths": {k: str(path_of(k)) for k in ("db", "data_processed", "runs")}}), "utf-8")
    try:
        job = jobs.start("app.sim.run", ["--config", str(cp)])
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    return {"job_id": job.id, "sim_id": sid}


@router.get("/runs")
def runs():
    out = []
    for d in sorted(path_of("runs").glob("sim_*"), key=lambda p: p.stat().st_mtime, reverse=True):
        if (d / "results.json").exists():
            r = _ld(d / "results.json")
            st = r["status"] if r["status"] != "running" or jobs.busy() else "interrumpido"
            out.append({"id": d.name[4:], "site": r["site"]["name"], "crop": r["site"]["crop"], "status": st, "scenarios": len(r["scenarios"]), "provenance": r["provenance"]})
    return out


@router.get("/runs/{sid}")
def results(sid: str):
    if not sid.isalnum():
        raise HTTPException(400, "id invalido")
    p = path_of("runs") / f"sim_{sid}" / "results.json"
    if not p.exists():
        raise HTTPException(404, "sin resultados")
    r = _ld(p)
    if r["status"] == "running" and not jobs.busy():
        r["status"] = "interrumpido"
    return r
