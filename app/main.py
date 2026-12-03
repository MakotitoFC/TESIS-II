"""App FastAPI ligera: /health, cola de jobs con SSE, CORS, bitácora de auditoría y API para React + Chatbot OpenAI."""
import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path

import psutil
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .core.audit import log_audit
from .core.config import ROOT, get_config
from .core.db import init_db
from .core.env import load_dotenv_once
from .core.jobs import jobs

_proc = psutil.Process()
templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))
frontend_dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
frontend_index = frontend_dist / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv_once()
    init_db()
    yield


app = FastAPI(title="AP-03 Riego de precision", lifespan=lifespan)

load_dotenv_once()
_origins_raw = os.environ.get("ALLOWED_ORIGINS", "*").strip()
_origins = [o.strip() for o in _origins_raw.split(",") if o.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=False if _origins == ["*"] else True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if (frontend_dist / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=str(frontend_dist / "assets")), name="frontend-assets")


def _frontend_page(request: Request):
    if frontend_index.is_file():
        return FileResponse(frontend_index)
    return templates.TemplateResponse(request, "index.html", {"cfg": get_config()})


for _route in ("/", "/data", "/train", "/eval", "/explain", "/infer", "/tune", "/sim", "/report", "/audit"):
    app.add_api_route(_route, _frontend_page, methods=["GET"], include_in_schema=False)


def _module_from_path(p: str) -> str:
    seg = p.strip("/").split("/")[0] if p.strip("/") else "root"
    if seg == "api" and len(p.strip("/").split("/")) > 1:
        return p.strip("/").split("/")[1]
    return seg


@app.middleware("http")
async def audit_middleware(request: Request, call_next):
    response = await call_next(request)
    p = request.url.path
    if (
        request.method in ("POST", "PUT", "DELETE", "PATCH")
        and not p.startswith("/api/audit")
        and not p.startswith("/api/chat")
        and not p.startswith("/api/sample-dataset")
    ):
        ip = request.client.host if request.client else None
        status = "ok" if response.status_code < 400 else "error"
        log_audit(
            action=f"{request.method}_{_module_from_path(p).upper()}",
            module=_module_from_path(p),
            summary=f"{request.method} {p} -> {response.status_code}",
            details={"status_code": response.status_code},
            actor="usuario",
            status=status,
            method=request.method,
            path=p,
            client_ip=ip,
        )
    return response


from .api.audit import router as audit_router  # noqa: E402
from .api.chat import router as chat_router  # noqa: E402
from .api.data import router as data_router  # noqa: E402
from .api.evaluate import router as eval_router  # noqa: E402
from .api.explain import router as explain_router  # noqa: E402
from .api.infer import router as infer_router  # noqa: E402
from .api.platform import router as platform_router  # noqa: E402
from .api.report import router as report_router  # noqa: E402
from .api.sim import router as sim_router  # noqa: E402
from .api.train import router as train_router  # noqa: E402
from .api.tune import router as tune_router  # noqa: E402

app.include_router(audit_router)
app.include_router(chat_router)
app.include_router(platform_router)
app.include_router(sim_router)
app.include_router(tune_router)
app.include_router(infer_router)
app.include_router(report_router)
app.include_router(explain_router)
app.include_router(eval_router)
app.include_router(data_router)
app.include_router(train_router)
app.mount("/static", StaticFiles(directory=str(Path(__file__).parent / "static")), name="static")


def health_data() -> dict:
    vm = psutil.virtual_memory()
    return {
        "status": "ok",
        "app_ram_mb": round(_proc.memory_info().rss / 1e6, 1),
        "system_ram_used_pct": vm.percent,
        "cpu_pct": psutil.cpu_percent(interval=None),
        "max_ram_mb": get_config()["resources"]["max_ram_mb"],
        "job": jobs.current.status if jobs.current else None,
    }


@app.get("/health")
def health():
    return health_data()


@app.get("/ui/health", response_class=HTMLResponse)
def ui_health(request: Request):
    return templates.TemplateResponse(request, "_health.html", {"h": health_data()})


@app.post("/jobs/{module}")
def start_job(module: str):
    try:
        job = jobs.start(f"app.ml.{module}")
    except ValueError as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    return {"id": job.id, "status": job.status}


@app.post("/jobs/cancel/current")
def cancel_job():
    return {"cancelled": jobs.cancel()}


@app.get("/jobs/{job_id}/events")
async def job_events(job_id: str):
    job = jobs.current
    if job is None or job.id != job_id:
        raise HTTPException(404, "job no encontrado")

    async def gen():
        sent = 0
        while True:
            lines = list(job.log)
            for line in lines[sent:]:
                yield f"data: {line}\n\n"
            sent = len(lines)
            if job.status != "running" and sent == len(job.log):
                yield f"event: end\ndata: {job.status}\n\n"
                return
            await asyncio.sleep(0.5)

    return StreamingResponse(gen(), media_type="text/event-stream")
