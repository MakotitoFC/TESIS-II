"""Rutas de evaluacion (Fase 3)."""
import json
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from ..core.config import path_of
from ..core.db import connect
from ..core.jobs import jobs

router = APIRouter(prefix="/eval")
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parents[1] / "templates"))


class EvalReq(BaseModel):
    run_ids: list[str] = Field(min_length=1, max_length=6)


@router.get("", response_class=HTMLResponse)
def page(request: Request):
    con = connect()
    rows = con.execute("SELECT id,model,started_at FROM runs WHERE kind='train' AND status='done' ORDER BY started_at DESC").fetchall()
    con.close()
    return templates.TemplateResponse(request, "evaluate.html", {"runs": rows})


@router.post("/start")
def start(req: EvalReq):
    cfgs = []
    for rid in req.run_ids:
        if not rid.isalnum():
            raise HTTPException(400, "id invalido")
        p = path_of("runs") / rid / "cfg.json"
        if not (path_of("runs") / rid / "results.json").exists() or not p.exists():
            raise HTTPException(404, f"corrida sin resultados: {rid}")
        cfgs.append(json.loads(p.read_text("utf-8")))
    if len({(c["dataset_id"], c["depth"]) for c in cfgs}) != 1:
        raise HTTPException(422, "todas las corridas deben usar el mismo dataset y profundidad")
    if len({c["model"] for c in cfgs}) != len(cfgs):
        raise HTTPException(422, "elija una corrida por modelo")
    eval_id = "e" + uuid.uuid4().hex[:8]
    out = path_of("runs") / ("eval_" + eval_id)
    out.mkdir(parents=True, exist_ok=True)
    cp = out / "cfg.json"
    cp.write_text(json.dumps({"eval_id": eval_id, "out_dir": str(out), "runs_dir": str(path_of("runs")), "run_ids": req.run_ids,
                              "dataset_id": cfgs[0]["dataset_id"],
                              "paths": {k: str(path_of(k)) for k in ("db", "data_processed", "runs")}}), "utf-8")
    try:
        job = jobs.start("app.ml.evaluate", ["--config", str(cp)])
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    return {"job_id": job.id, "eval_id": eval_id}


@router.get("/runs/{eval_id}")
def results(eval_id: str):
    if not eval_id.isalnum():
        raise HTTPException(400, "id invalido")
    p = path_of("runs") / ("eval_" + eval_id) / "results.json"
    if not p.exists():
        raise HTTPException(404, "sin resultados")
    return json.loads(p.read_text("utf-8"), parse_constant=lambda c: None)  # tolera NaN de archivos viejos
