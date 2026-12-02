"""Rutas de explicabilidad (Fase 4)."""
import json
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from ..core.config import path_of
from ..core.db import connect
from ..core.jobs import jobs

router = APIRouter(prefix="/explain")
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parents[1] / "templates"))


class ExplainReq(BaseModel):
    run_id: str


@router.get("", response_class=HTMLResponse)
def page(request: Request):
    con = connect()
    rows = con.execute("SELECT id,model,started_at FROM runs WHERE kind='train' AND status='done' ORDER BY started_at DESC").fetchall()
    con.close()
    return templates.TemplateResponse(request, "explain.html", {"runs": rows})


@router.post("/start")
def start(req: ExplainReq):
    if not req.run_id.isalnum():
        raise HTTPException(400, "id invalido")
    rd = path_of("runs") / req.run_id
    if not (rd / "results.json").exists() or not (rd / "cfg.json").exists():
        raise HTTPException(404, "corrida sin resultados")
    run_cfg = json.loads((rd / "cfg.json").read_text("utf-8"))
    eid = "x" + uuid.uuid4().hex[:8]
    out = path_of("runs") / ("explain_" + eid)
    out.mkdir(parents=True, exist_ok=True)
    cp = out / "cfg.json"
    cp.write_text(json.dumps({"explain_id": eid, "out_dir": str(out), "runs_dir": str(path_of("runs")), "run_id": req.run_id,
                              "dataset_id": run_cfg["dataset_id"],
                              "paths": {k: str(path_of(k)) for k in ("db", "data_processed", "runs")}}), "utf-8")
    try:
        job = jobs.start("app.ml.explain", ["--config", str(cp)])
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    return {"job_id": job.id, "explain_id": eid}


@router.get("/runs/{explain_id}")
def results(explain_id: str):
    if not explain_id.isalnum():
        raise HTTPException(400, "id invalido")
    p = path_of("runs") / ("explain_" + explain_id) / "results.json"
    if not p.exists():
        raise HTTPException(404, "sin resultados")
    return json.loads(p.read_text("utf-8"), parse_constant=lambda c: None)
