"""Registro de eventos en la bitácora de auditoría del sistema (audit_logs)."""
import json
from typing import Any

from .db import connect, init_db


def log_audit(
    action: str,
    module: str,
    summary: str = "",
    details: dict[str, Any] | None = None,
    actor: str = "usuario",
    status: str = "ok",
    method: str | None = None,
    path: str | None = None,
    client_ip: str | None = None,
) -> int | None:
    """Inserta un evento de auditoría sin interrumpir el flujo principal si ocurre un fallo."""
    try:
        con = connect()
        with con:
            cur = con.execute(
                "INSERT INTO audit_logs(actor, action, module, method, path, status, summary, details_json, client_ip) "
                "VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    (actor or "usuario")[:60],
                    (action or "EVENT")[:80],
                    (module or "system")[:60],
                    method[:16] if method else None,
                    path[:240] if path else None,
                    (status or "ok")[:24],
                    (summary or "")[:500],
                    json.dumps(details or {}, ensure_ascii=False)[:4000],
                    client_ip[:64] if client_ip else None,
                ),
            )
            row_id = getattr(cur, "lastrowid", None)
        con.close()
        return row_id
    except Exception:
        # Si la tabla aún no existe en pruebas aisladas, intenta inicializarla una vez
        try:
            init_db()
            con = connect()
            with con:
                cur = con.execute(
                    "INSERT INTO audit_logs(actor, action, module, method, path, status, summary, details_json, client_ip) "
                    "VALUES(?,?,?,?,?,?,?,?,?)",
                    (
                        (actor or "usuario")[:60],
                        (action or "EVENT")[:80],
                        (module or "system")[:60],
                        method[:16] if method else None,
                        path[:240] if path else None,
                        (status or "ok")[:24],
                        (summary or "")[:500],
                        json.dumps(details or {}, ensure_ascii=False)[:4000],
                        client_ip[:64] if client_ip else None,
                    ),
                )
                row_id = getattr(cur, "lastrowid", None)
            con.close()
            return row_id
        except Exception:
            return None
