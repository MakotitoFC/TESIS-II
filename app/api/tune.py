"""Rutas de la UI de Optuna (Fase 7)."""
import json
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from ..core.config import get_config, path_of
from ..core.db import connect
from ..core.jobs import jobs
from ..ml import space as space_mod

router = APIRouter(prefix="/tune")
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parents[1] / "templates"))


class TuneReq(BaseModel):
    dataset_id: int
    model: Literal["rf", "xgb", "lstm", "lstm_attn"]
    depth: Literal["sm_10", "sm_30", "sm_60"] = "sm_10"
    quick: bool = True
    trials: int | None = Field(default=None, ge=1, le=50)
    timeout_s: int = Field(default=900, ge=30, le=3600)
    sampler: Literal["tpe", "random"] = "tpe"
    pruner: Literal["median", "hyperband"] = "median"
    metric: Literal["rmse_24", "rmse_mean"] = "rmse_24"
    seed: int = Field(default=42, ge=0, le=1_000_000)
    stride: int | None = Field(default=None, ge=1, le=24)
    space: dict[str, Any] | None = None


def _ld(p):
    return json.loads(p.read_text("utf-8"), parse_constant=lambda c: None)


@router.get("", response_class=HTMLResponse)
def page(request: Request):
    con = connect()
    ds = con.execute("SELECT id,name FROM datasets ORDER BY id DESC").fetchall()
    con.close()
    return templates.TemplateResponse(request, "tune.html", {"datasets": ds})


@router.get("/space")
def default(model: Literal["rf", "xgb", "lstm", "lstm_attn"], quick: bool = True):
    return {"space": space_mod.default_space(model, quick), "caps": space_mod.CAPS[model], "choices": space_mod.CHOICES, "int_params": sorted(space_mod.INT_PARAMS)}


@router.post("/start")
def start(req: TuneReq):
    try:
        space = space_mod.validate_space(req.model, req.space) if req.space else None
    except ValueError as e:
        raise HTTPException(422, str(e))
    con = connect()
    ok = con.execute("SELECT 1 FROM datasets WHERE id=?", (req.dataset_id,)).fetchone()
    con.close()
    if not ok:
        raise HTTPException(404, "dataset no encontrado")
    nn = req.model in ("lstm", "lstm_attn")
    o = get_config()["optuna"]
    trials = req.trials or (4 if req.quick else (o["trials_nn"] if nn else o["trials_trees"]))
    stride = req.stride or ((6 if nn else 3) if req.quick else (3 if nn else 1))
    tid = "u" + uuid.uuid4().hex[:8]
    out = path_of("runs") / f"tune_{tid}"
    out.mkdir(parents=True, exist_ok=True)
    cp = out / "cfg.json"
    cp.write_text(json.dumps({"tune_id": tid, "out_dir": str(out), "dataset_id": req.dataset_id, "model": req.model, "depth": req.depth, "quick": req.quick,
                              "trials": trials, "timeout_s": req.timeout_s, "sampler": req.sampler, "pruner": req.pruner, "metric": req.metric,
                              "seed": req.seed, "stride": stride, "space": space,
                              "paths": {k: str(path_of(k)) for k in ("db", "data_processed", "runs")}}), "utf-8")
    try:
        job = jobs.start("app.ml.tune", ["--config", str(cp)])
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    return {"job_id": job.id, "tune_id": tid, "trials": trials, "stride": stride}


@router.get("/runs")
def runs():
    out = []
    for d in sorted(path_of("runs").glob("tune_*"), key=lambda p: p.stat().st_mtime, reverse=True):
        if not (d / "results.json").exists():
            continue
        r = _ld(d / "results.json")
        status = r["status"] if r["status"] != "running" or jobs.busy() else "interrumpido"
        out.append({"id": d.name[5:], "model": r["model"], "depth": r["depth"], "status": status, "n_trials": len(r["trials"]),
                    "best": r["best"]["value"] if r["best"] else None, "applied": (d / "applied.json").exists()})
    return out


@router.get("/runs/{tid}")
def results(tid: str):
    if not tid.isalnum():
        raise HTTPException(400, "id invalido")
    p = path_of("runs") / f"tune_{tid}" / "results.json"
    if not p.exists():
        raise HTTPException(404, "sin resultados")
    r = _ld(p)
    if r["status"] == "running" and not jobs.busy():
        r["status"] = "interrumpido"
    return r


@router.post("/runs/{tid}/apply")
def apply(tid: str):
    """Guarda el espacio ESTRECHADO (no valores fijos): la Fase 2 sigue afinando dentro de cada pliegue."""
    if not tid.isalnum():
        raise HTTPException(400, "id invalido")
    d = path_of("runs") / f"tune_{tid}"
    if not (d / "results.json").exists():
        raise HTTPException(404, "sin resultados")
    r = _ld(d / "results.json")
    if not r.get("narrowed_space"):
        raise HTTPException(422, "el estudio no tiene ensayos completados")
    (d / "applied.json").write_text(json.dumps({"tune_id": tid, "model": r["model"], "depth": r["depth"], "dataset_id": r["dataset_id"],
                                                "space": r["narrowed_space"], "best_params": r["best"]["params"]}), "utf-8")
    return {"train_url": f"/train?tune={tid}", "space": r["narrowed_space"], "note": r["notes"][0]}
