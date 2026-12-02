"""Rutas de entrenamiento (Fase 2): iniciar job, listar corridas, ver resultados."""
import json
import uuid
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from ..core.config import get_config, path_of
from ..core.db import connect
from ..core.jobs import jobs

router = APIRouter(prefix="/train")
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parents[1] / "templates"))


class TrainReq(BaseModel):
    dataset_id: int
    model: Literal["rf", "xgb", "lstm", "lstm_attn"]
    depth: Literal["sm_10", "sm_30", "sm_60"] = "sm_10"
    quick: bool = True
    trials: int | None = Field(default=None, ge=1, le=50)
    stride: int | None = Field(default=None, ge=1, le=24)
    tune_id: str | None = None  # usa el espacio afinado de la Fase 7 (se re-afina dentro de cada pliegue)


@router.get("", response_class=HTMLResponse)
def page(request: Request):
    con = connect()
    ds = con.execute("SELECT id,name FROM datasets ORDER BY id DESC").fetchall()
    con.close()
    return templates.TemplateResponse(request, "train.html", {"datasets": ds})


@router.post("/start")
def start(req: TrainReq):
    con = connect()
    ok = con.execute("SELECT 1 FROM datasets WHERE id=?", (req.dataset_id,)).fetchone()
    con.close()
    if not ok:
        raise HTTPException(404, "dataset no encontrado")
    cfg = get_config()
    nn = req.model in ("lstm", "lstm_attn")
    trials = req.trials or (2 if req.quick else (cfg["optuna"]["trials_nn"] if nn else cfg["optuna"]["trials_trees"]))
    stride = req.stride or ((6 if nn else 3) if req.quick else (3 if nn else 1))
    space = None
    if req.tune_id:
        if not req.tune_id.isalnum():
            raise HTTPException(400, "id invalido")
        ap = path_of("runs") / f"tune_{req.tune_id}" / "applied.json"
        if not ap.exists():
            raise HTTPException(404, "ese estudio no tiene espacio aplicado (use «Aplicar» en la pagina de Optuna)")
        applied = json.loads(ap.read_text("utf-8"))
        if (applied["model"], applied["depth"], applied["dataset_id"]) != (req.model, req.depth, req.dataset_id):
            raise HTTPException(422, "el espacio afinado corresponde a otro modelo, profundidad o dataset")
        space = applied["space"]
    run_id = "r" + uuid.uuid4().hex[:8]
    run_dir = path_of("runs") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = run_dir / "cfg.json"
    cfg_path.write_text(json.dumps({
        "run_id": run_id, "run_dir": str(run_dir), "dataset_id": req.dataset_id, "model": req.model, "depth": req.depth,
        "quick": req.quick, "trials": trials, "stride": stride, "space": space,
        "paths": {k: str(path_of(k)) for k in ("db", "data_processed", "runs")},
    }), "utf-8")
    try:
        job = jobs.start("app.ml.train", ["--config", str(cfg_path)])
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    return {"job_id": job.id, "run_id": run_id, "trials": trials, "stride": stride}


@router.get("/runs")
def runs():
    con = connect()
    rows = con.execute("SELECT id,model,status,started_at,finished_at,peak_ram_mb FROM runs WHERE kind='train' ORDER BY started_at DESC LIMIT 30").fetchall()
    con.close()
    busy = jobs.busy()
    out = []
    for r in rows:
        status = r[2] if r[2] != "running" or busy else "interrumpido"
        out.append(dict(zip(["id", "model", "status", "started_at", "finished_at", "peak_ram_mb"], (*r[:2], status, *r[3:]))))
    return out


@router.get("/runs/{run_id}")
def results(run_id: str):
    if not run_id.isalnum():
        raise HTTPException(400, "id invalido")
    p = path_of("runs") / run_id / "results.json"
    if not p.exists():
        raise HTTPException(404, "sin resultados")
    return json.loads(p.read_text("utf-8"), parse_constant=lambda c: None)
