"""Rutas de la bitácora de auditoría de uso del sistema (/api/audit)."""
import csv
import io
import json
from typing import Any

from fastapi import APIRouter, Query, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field

from ..core.audit import log_audit
from ..core.db import connect

router = APIRouter(prefix="/api/audit", tags=["audit"])


class AuditEventIn(BaseModel):
    action: str = Field(min_length=1, max_length=80)
    module: str = Field(min_length=1, max_length=60)
    actor: str = Field(default="usuario", max_length=60)
    status: str = Field(default="ok", max_length=24)
    summary: str = Field(default="", max_length=500)
    details: dict[str, Any] = Field(default_factory=dict)


def _rows_to_dicts(rows) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        try:
            details = json.loads(r[9] or "{}")
        except Exception:
            details = {}
        out.append({
            "id": r[0],
            "timestamp": str(r[1]),
            "actor": r[2],
            "action": r[3],
            "module": r[4],
            "method": r[5],
            "path": r[6],
            "status": r[7],
            "summary": r[8],
            "details": details,
            "client_ip": r[10],
        })
    return out


def _query_logs(module: str | None, actor: str | None, status: str | None, q: str | None, limit: int, offset: int):
    where, params = [], []
    if module:
        where.append("module = ?")
        params.append(module)
    if actor:
        where.append("actor = ?")
        params.append(actor)
    if status:
        where.append("status = ?")
        params.append(status)
    if q:
        where.append("(LOWER(action) LIKE ? OR LOWER(summary) LIKE ? OR LOWER(COALESCE(path, '')) LIKE ?)")
        like = f"%{q.lower()}%"
        params.extend([like, like, like])
    clause = ("WHERE " + " AND ".join(where)) if where else ""
    con = connect()
    rows = con.execute(
        f"SELECT id, timestamp, actor, action, module, method, path, status, summary, details_json, client_ip "
        f"FROM audit_logs {clause} ORDER BY id DESC LIMIT ? OFFSET ?",
        (*params, limit, offset),
    ).fetchall()
    total = con.execute(f"SELECT COUNT(*) FROM audit_logs {clause}", tuple(params)).fetchone()[0]
    by_module = con.execute("SELECT module, COUNT(*) FROM audit_logs GROUP BY module ORDER BY COUNT(*) DESC").fetchall()
    by_status = con.execute("SELECT status, COUNT(*) FROM audit_logs GROUP BY status").fetchall()
    con.close()
    return {
        "items": _rows_to_dicts(rows),
        "total": int(total),
        "summary": {
            "by_module": {str(m): int(c) for m, c in by_module},
            "by_status": {str(s): int(c) for s, c in by_status},
        },
    }


@router.get("")
def list_audit(
    module: str | None = None,
    actor: str | None = None,
    status: str | None = None,
    q: str | None = None,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    return _query_logs(module, actor, status, q, limit, offset)


@router.post("")
def record_audit_event(ev: AuditEventIn, request: Request):
    ip = request.client.host if request.client else None
    row_id = log_audit(
        action=ev.action,
        module=ev.module,
        summary=ev.summary,
        details=ev.details,
        actor=ev.actor,
        status=ev.status,
        method="UI",
        path=ev.details.get("route"),
        client_ip=ip,
    )
    return {"ok": True, "id": row_id}


@router.get("/export")
def export_audit(
    fmt: str = Query(default="csv", pattern="^(csv|json)$"),
    module: str | None = None,
    actor: str | None = None,
    status: str | None = None,
    q: str | None = None,
):
    data = _query_logs(module, actor, status, q, limit=2000, offset=0)["items"]
    if fmt == "json":
        return Response(
            content=json.dumps(data, ensure_ascii=False, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="audit_log.json"'},
        )
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "timestamp", "actor", "action", "module", "method", "path", "status", "summary", "client_ip", "details"])
    for item in data:
        w.writerow([
            item["id"], item["timestamp"], item["actor"], item["action"], item["module"],
            item["method"] or "", item["path"] or "", item["status"], item["summary"] or "",
            item["client_ip"] or "", json.dumps(item["details"], ensure_ascii=False),
        ])
    return Response(
        content=buf.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="audit_log.csv"'},
    )
