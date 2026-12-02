"""Rutas de reportes (Fase 5)."""
import json
import re
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from ..core.config import path_of
from ..core.jobs import jobs

router = APIRouter(prefix="/report")
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parents[1] / "templates"))
MEDIA = {".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document", ".pdf": "application/pdf",
         ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", ".png": "image/png", ".json": "application/json"}


class ReportReq(BaseModel):
    eval_id: str | None = None
    explain_ids: list[str] = Field(default_factory=list, max_length=6)
    sim_ids: list[str] = Field(default_factory=list, max_length=6)
    formats: list[str] = Field(default_factory=lambda: ["docx", "pdf", "xlsx"])


def _load(p):
    return json.loads(p.read_text("utf-8"), parse_constant=lambda c: None)


@router.get("", response_class=HTMLResponse)
def page(request: Request):
    base = path_of("runs")
    evals = []
    for d in sorted(base.glob("eval_*"), key=lambda p: p.stat().st_mtime, reverse=True):
        if (d / "results.json").exists():
            r = _load(d / "results.json")
            evals.append({"id": d.name[5:], "models": ", ".join(r["models"]), "prov": r["provenance"], "depth": r["depth"]})
    exps = []
    for d in sorted(base.glob("explain_*"), key=lambda p: p.stat().st_mtime, reverse=True):
        if (d / "results.json").exists():
            r = _load(d / "results.json")
            exps.append({"id": d.name[8:], "model": r["model"], "depth": r["depth"]})
    sims = []
    for d in sorted(base.glob("sim_*"), key=lambda p: p.stat().st_mtime, reverse=True):
        if (d / "results.json").exists():
            r = _load(d / "results.json")
            if r["status"] == "done":
                sims.append({"id": d.name[4:], "site": r["site"]["name"], "crop": r["site"]["crop"], "strategies": ", ".join(r.get("strategies", [])), "n": len(r["scenarios"])})
    return templates.TemplateResponse(request, "report.html", {"evals": evals, "exps": exps, "sims": sims})


@router.post("/start")
def start(req: ReportReq):
    ids = [i for i in (req.eval_id, *req.explain_ids, *req.sim_ids) if i is not None]
    if not all(i.isalnum() for i in ids) or not set(req.formats) <= {"docx", "pdf", "xlsx"} or not req.formats:
        raise HTTPException(400, "parametros invalidos")
    if not req.eval_id and not req.sim_ids:
        raise HTTPException(422, "elija una evaluacion y/o al menos una simulacion")
    if req.explain_ids and not req.eval_id:
        raise HTTPException(422, "la explicabilidad requiere una evaluacion")
    base = path_of("runs")
    if req.eval_id and not (base / f"eval_{req.eval_id}" / "results.json").exists():
        raise HTTPException(404, "evaluacion no encontrada")
    for e in req.explain_ids:
        if not (base / f"explain_{e}" / "results.json").exists():
            raise HTTPException(404, f"explicabilidad no encontrada: {e}")
    for s in req.sim_ids:
        p = base / f"sim_{s}" / "results.json"
        if not p.exists():
            raise HTTPException(404, f"simulacion no encontrada: {s}")
        if _load(p)["status"] != "done":
            raise HTTPException(422, f"la simulacion {s} no ha terminado")
    rid = "p" + uuid.uuid4().hex[:8]
    out = base / f"report_{rid}"
    out.mkdir(parents=True, exist_ok=True)
    cp = out / "cfg.json"
    cp.write_text(json.dumps({"report_id": rid, "out_dir": str(out), "runs_dir": str(base), "eval_id": req.eval_id, "explain_ids": req.explain_ids, "sim_ids": req.sim_ids,
                              "formats": req.formats, "paths": {k: str(path_of(k)) for k in ("db", "data_processed", "runs")}}), "utf-8")
    try:
        job = jobs.start("app.report.build", ["--config", str(cp)])
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    return {"job_id": job.id, "report_id": rid}


@router.get("/runs/{rid}")
def manifest(rid: str):
    if not rid.isalnum():
        raise HTTPException(400, "id invalido")
    p = path_of("runs") / f"report_{rid}" / "manifest.json"
    if not p.exists():
        raise HTTPException(404, "informe no listo")
    return _load(p)


@router.get("/file/{rid}/{name:path}")
def download(rid: str, name: str):
    if not rid.isalnum() or not re.fullmatch(r"(figures/)?[\w\-.]+", name):
        raise HTTPException(400, "nombre invalido")
    p = path_of("runs") / f"report_{rid}" / name
    if not p.is_file():
        raise HTTPException(404, "archivo no encontrado")
    return FileResponse(p, media_type=MEDIA.get(p.suffix, "application/octet-stream"), filename=p.name)
