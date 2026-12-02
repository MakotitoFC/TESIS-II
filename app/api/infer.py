"""Rutas de inferencia (Fase 6)."""
import json
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from ..core.config import path_of
from ..core.jobs import jobs

router = APIRouter(prefix="/infer")
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parents[1] / "templates"))


class Soil(BaseModel):
    theta_cc: float | None = Field(default=None, gt=0, lt=1)
    theta_pmp: float | None = Field(default=None, gt=0, lt=1)
    p_depletion: float | None = Field(default=None, gt=0, lt=1)
    root_depth_m: float | None = Field(default=None, gt=0, le=3)


class PredictReq(BaseModel):
    run_id: str
    rows: list[dict[str, Any]] = Field(min_length=1, max_length=1000)
    soil: Soil | None = None
    quota_mm: float | None = Field(default=None, ge=0, le=500)
    efficiency: float = Field(default=0.9, gt=0.3, le=1.0)


class PrepReq(BaseModel):
    run_id: str


def _ld(p):
    return json.loads(p.read_text("utf-8"), parse_constant=lambda c: None)


@router.get("", response_class=HTMLResponse)
def page(request: Request):
    return templates.TemplateResponse(request, "infer.html", {})


@router.get("/runs")
def runs():
    base, out = path_of("runs"), []
    for d in sorted(base.glob("*/results.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        r = _ld(d)
        if "depth" not in r or "horizons" not in r or "folds" not in r:
            continue
        inf = d.parent / "infer.json"
        e = {"id": d.parent.name, "model": r["model"], "depth": r["depth"], "provenance": r["provenance"], "prepared": inf.exists()}
        if inf.exists():
            i = _ld(inf)
            e["coverage_test"] = i["coverage_test"]
            e["ood_rate_test"] = i["ood"]["rate_test"]
        out.append(e)
    return out


@router.post("/prepare")
def prepare(req: PrepReq):
    if not req.run_id.isalnum():
        raise HTTPException(400, "id invalido")
    rd = path_of("runs") / req.run_id
    if not (rd / "results.json").exists() or not (rd / "cfg.json").exists():
        raise HTTPException(404, "corrida sin resultados")
    run_cfg = _ld(rd / "cfg.json")
    pid = "i" + uuid.uuid4().hex[:8]
    out = path_of("runs") / f"infer_{pid}"
    out.mkdir(parents=True, exist_ok=True)
    cp = out / "cfg.json"
    cp.write_text(json.dumps({"run_id": req.run_id, "runs_dir": str(path_of("runs")), "dataset_id": run_cfg["dataset_id"],
                              "paths": {k: str(path_of(k)) for k in ("db", "data_processed", "runs")}}), "utf-8")
    try:
        job = jobs.start("app.ml.infer_prep", ["--config", str(cp)])
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    return {"job_id": job.id}


@router.get("/sample")
def sample(run_id: str, station: str | None = None, frac: float = 0.5, hours: int = 200):
    """Ultimas `hours` horas de una estacion hasta un punto de la particion de prueba (para probar la interfaz)."""
    from ..core.config import get_config
    from ..services.ingest import load_dataset
    if not run_id.isalnum():
        raise HTTPException(400, "id invalido")
    rd = path_of("runs") / run_id
    if not (rd / "cfg.json").exists():
        raise HTTPException(404, "corrida no encontrada")
    df = load_dataset(_ld(rd / "cfg.json")["dataset_id"])
    st = station or sorted(df["station"].unique())[0]
    d = df[df["station"] == st].sort_values("timestamp").reset_index(drop=True)
    if len(d) < 200:
        raise HTTPException(422, "serie demasiado corta")
    sp = get_config()["splits"]
    lo = int(len(d) * (sp["dev"] + sp["val"])) + get_config()["time"]["gap_h"]
    end = min(len(d) - 1, max(hours, int(lo + max(0.0, min(1.0, frac)) * (len(d) - 1 - lo))))
    w = d.iloc[max(0, end - min(max(hours, 168), 400) + 1):end + 1].drop(columns=["station"])
    w["timestamp"] = w["timestamp"].astype(str)
    return {"station": st, "rows": json.loads(w.to_json(orient="records"))}


@router.post("/predict")
def predict(req: PredictReq):
    from ..services.infer import get_predictor
    if not req.run_id.isalnum():
        raise HTTPException(400, "id invalido")
    try:
        p = get_predictor(req.run_id)
        return p.predict(req.rows, req.soil.model_dump() if req.soil else None, req.quota_mm, req.efficiency)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(422, str(e))
