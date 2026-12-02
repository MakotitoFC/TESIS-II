"""Rutas JSON complementarias para el frontend React y resumen del sistema (/api/*)."""
import json
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request

from ..core.audit import log_audit
from ..core.config import ROOT, get_config, path_of
from ..core.db import connect, db_backend_info
from ..core.jobs import jobs

router = APIRouter(prefix="/api", tags=["platform"])


def _ld(p: Path):
    return json.loads(p.read_text("utf-8"), parse_constant=lambda c: None)


@router.get("/system/db-info")
def system_db_info():
    return db_backend_info()


@router.get("/overview")
def overview():
    from ..main import health_data

    cfg = get_config()
    base = path_of("runs")
    con = connect()
    ds_count = con.execute("SELECT COUNT(*) FROM datasets").fetchone()[0]
    train_count = con.execute("SELECT COUNT(*) FROM runs WHERE kind='train'").fetchone()[0]
    audit_count = con.execute("SELECT COUNT(*) FROM audit_logs").fetchone()[0]
    con.close()

    eval_count = len([d for d in base.glob("eval_*") if (d / "results.json").exists()])
    sim_count = len([d for d in base.glob("sim_*") if (d / "results.json").exists()])
    report_count = len([d for d in base.glob("report_*") if (d / "manifest.json").exists()])

    return {
        "health": health_data(),
        "database": db_backend_info(),
        "config": {
            "window_h": cfg["time"]["window_h"],
            "gap_h": cfg["time"]["gap_h"],
            "max_horizon_h": cfg["time"]["max_horizon_h"],
            "outer_folds": cfg["splits"]["outer_folds"],
            "inner_folds": cfg["splits"]["inner_folds"],
            "max_ram_mb": cfg["resources"]["max_ram_mb"],
        },
        "counts": {
            "datasets": int(ds_count),
            "trains": int(train_count),
            "evals": eval_count,
            "sims": sim_count,
            "reports": report_count,
            "audit_logs": int(audit_count),
        },
    }


@router.get("/datasets")
def list_datasets():
    con = connect()
    rows = con.execute("SELECT id,name,source,license,rows,sha256,created_at FROM datasets ORDER BY id DESC").fetchall()
    con.close()
    return [
        dict(zip(["id", "name", "source", "license", "rows", "sha256", "created_at"], [r[0], r[1], r[2], r[3], r[4], r[5], str(r[6])]))
        for r in rows
    ]


@router.get("/datasets/{ds_id}")
def get_dataset(ds_id: int):
    con = connect()
    ds = con.execute("SELECT id,name,source,license,rows,sha256,created_at FROM datasets WHERE id=?", (ds_id,)).fetchone()
    if not ds:
        con.close()
        raise HTTPException(404, "dataset no encontrado")
    st = con.execute(
        "SELECT code,lat,lon,crop,soil,root_depth_m,theta_cc,theta_pmp,p_depletion,meta_json FROM stations WHERE dataset_id=?",
        (ds_id,),
    ).fetchall()
    con.close()
    stations = []
    for r in st:
        meta = json.loads(r[9] or "{}")
        stations.append({
            "code": r[0], "lat": r[1], "lon": r[2], "crop": r[3], "soil": r[4],
            "root_depth_m": r[5], "theta_cc": r[6], "theta_pmp": r[7], "p_depletion": r[8],
            "phenology": meta.get("phenology", ""), "provenance": meta.get("provenance", "retrospectivo"),
        })
    return {
        "dataset": dict(zip(["id", "name", "source", "license", "rows", "sha256", "created_at"], [ds[0], ds[1], ds[2], ds[3], ds[4], ds[5], str(ds[6])])),
        "stations": stations,
    }


@router.post("/sample-dataset/load")
def load_sample_dataset(request: Request):
    from ..services import ingest

    sample_path = ROOT / "datasets" / "ap03_irrigation_sample.csv"
    if not sample_path.is_file():
        raise HTTPException(404, "Dataset de muestra no encontrado en datasets/ap03_irrigation_sample.csv")
    df = ingest.read_table(sample_path.read_bytes(), sample_path.name)
    errs = ingest.validate_schema(df)
    if errs:
        raise HTTPException(422, "; ".join(errs))
    clean, log = ingest.clean_and_standardize(df)
    ds_id = ingest.save_dataset(
        clean,
        "AP03-Sample-GitHub",
        "datasets/ap03_irrigation_sample.csv (GitHub)",
        "MIT / Uso académico (simulado)",
        log,
        provenance="simulado",
    )
    ip = request.client.host if request.client else None
    log_audit("DATASET_SAMPLE_LOAD", "data", summary=f"Dataset de muestra #{ds_id} cargado", details={"dataset_id": ds_id}, method="POST", path="/api/sample-dataset/load", client_ip=ip)
    return {"id": ds_id, "log": log}


@router.get("/eval/runs")
def list_eval_runs():
    base = path_of("runs")
    out = []
    for d in sorted(base.glob("eval_*"), key=lambda p: p.stat().st_mtime, reverse=True):
        if (d / "results.json").exists():
            r = _ld(d / "results.json")
            out.append({
                "id": d.name[5:],
                "models": r.get("models", []),
                "provenance": r.get("provenance"),
                "depth": r.get("depth"),
            })
    return out


@router.get("/explain/runs")
def list_explain_runs():
    base = path_of("runs")
    out = []
    for d in sorted(base.glob("explain_*"), key=lambda p: p.stat().st_mtime, reverse=True):
        if (d / "results.json").exists():
            r = _ld(d / "results.json")
            out.append({
                "id": d.name[8:],
                "model": r.get("model"),
                "depth": r.get("depth"),
                "provenance": r.get("provenance"),
            })
    return out


@router.get("/report/runs")
def list_report_runs():
    base = path_of("runs")
    evals, exps, sims, reports = [], [], [], []
    for d in sorted(base.glob("eval_*"), key=lambda p: p.stat().st_mtime, reverse=True):
        if (d / "results.json").exists():
            r = _ld(d / "results.json")
            evals.append({"id": d.name[5:], "models": ", ".join(r.get("models", [])), "prov": r.get("provenance"), "depth": r.get("depth")})
    for d in sorted(base.glob("explain_*"), key=lambda p: p.stat().st_mtime, reverse=True):
        if (d / "results.json").exists():
            r = _ld(d / "results.json")
            exps.append({"id": d.name[8:], "model": r.get("model"), "depth": r.get("depth")})
    for d in sorted(base.glob("sim_*"), key=lambda p: p.stat().st_mtime, reverse=True):
        if (d / "results.json").exists():
            r = _ld(d / "results.json")
            if r.get("status") == "done":
                sims.append({"id": d.name[4:], "site": r["site"]["name"], "crop": r["site"]["crop"], "strategies": ", ".join(r.get("strategies", [])), "n": len(r.get("scenarios", []))})
    for d in sorted(base.glob("report_*"), key=lambda p: p.stat().st_mtime, reverse=True):
        if (d / "manifest.json").exists():
            m = _ld(d / "manifest.json")
            reports.append({"id": d.name[7:], **m})
    return {"evals": evals, "exps": exps, "sims": sims, "reports": reports, "job_busy": jobs.busy()}
