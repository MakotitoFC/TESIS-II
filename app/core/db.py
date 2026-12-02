"""Capa de base de datos dual: PostgreSQL (DATABASE_URL) con respaldo automático en SQLite (modo WAL).

Mantiene la interfaz ligera de conexiones usada por las fases 1-7 e incorpora la tabla
`audit_logs` para la bitácora de auditoría del sistema.
"""
import os
import re
import sqlite3
from typing import Any

from .config import path_of
from .env import load_dotenv_once

SCHEMA_SQLITE = """
CREATE TABLE IF NOT EXISTS datasets(
  id INTEGER PRIMARY KEY, name TEXT, source TEXT, license TEXT, path TEXT,
  sha256 TEXT, rows INTEGER, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS stations(
  id INTEGER PRIMARY KEY, dataset_id INTEGER REFERENCES datasets(id), code TEXT,
  lat REAL, lon REAL, crop TEXT, soil TEXT, root_depth_m REAL,
  theta_cc REAL, theta_pmp REAL, p_depletion REAL, meta_json TEXT);
CREATE TABLE IF NOT EXISTS runs(
  id TEXT PRIMARY KEY, kind TEXT, model TEXT, status TEXT, config_json TEXT,
  config_hash TEXT, started_at TEXT, finished_at TEXT, peak_ram_mb REAL);
CREATE TABLE IF NOT EXISTS trials(
  id INTEGER PRIMARY KEY, run_id TEXT REFERENCES runs(id), outer_fold INTEGER,
  trial INTEGER, value REAL, params_json TEXT, state TEXT, seconds REAL);
CREATE TABLE IF NOT EXISTS metrics(
  id INTEGER PRIMARY KEY, run_id TEXT REFERENCES runs(id), fold INTEGER,
  horizon_h INTEGER, depth_cm INTEGER, name TEXT, value REAL,
  provenance TEXT CHECK(provenance IN ('simulado','retrospectivo','experimental')));
CREATE TABLE IF NOT EXISTS reports(
  id INTEGER PRIMARY KEY, kind TEXT, path TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS audit_logs(
  id INTEGER PRIMARY KEY,
  timestamp TEXT DEFAULT CURRENT_TIMESTAMP,
  actor TEXT NOT NULL DEFAULT 'usuario',
  action TEXT NOT NULL,
  module TEXT NOT NULL,
  method TEXT,
  path TEXT,
  status TEXT NOT NULL DEFAULT 'ok',
  summary TEXT,
  details_json TEXT,
  client_ip TEXT);
"""

SCHEMA_POSTGRES = """
CREATE TABLE IF NOT EXISTS datasets(
  id SERIAL PRIMARY KEY, name TEXT, source TEXT, license TEXT, path TEXT,
  sha256 TEXT, rows INTEGER,
  created_at TEXT DEFAULT to_char(CURRENT_TIMESTAMP AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS'));
CREATE TABLE IF NOT EXISTS stations(
  id SERIAL PRIMARY KEY, dataset_id INTEGER REFERENCES datasets(id), code TEXT,
  lat DOUBLE PRECISION, lon DOUBLE PRECISION, crop TEXT, soil TEXT, root_depth_m DOUBLE PRECISION,
  theta_cc DOUBLE PRECISION, theta_pmp DOUBLE PRECISION, p_depletion DOUBLE PRECISION, meta_json TEXT);
CREATE TABLE IF NOT EXISTS runs(
  id TEXT PRIMARY KEY, kind TEXT, model TEXT, status TEXT, config_json TEXT,
  config_hash TEXT, started_at TEXT, finished_at TEXT, peak_ram_mb DOUBLE PRECISION);
CREATE TABLE IF NOT EXISTS trials(
  id SERIAL PRIMARY KEY, run_id TEXT REFERENCES runs(id), outer_fold INTEGER,
  trial INTEGER, value DOUBLE PRECISION, params_json TEXT, state TEXT, seconds DOUBLE PRECISION);
CREATE TABLE IF NOT EXISTS metrics(
  id SERIAL PRIMARY KEY, run_id TEXT REFERENCES runs(id), fold INTEGER,
  horizon_h INTEGER, depth_cm INTEGER, name TEXT, value DOUBLE PRECISION,
  provenance TEXT CHECK(provenance IN ('simulado','retrospectivo','experimental')));
CREATE TABLE IF NOT EXISTS reports(
  id SERIAL PRIMARY KEY, kind TEXT, path TEXT,
  created_at TEXT DEFAULT to_char(CURRENT_TIMESTAMP AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS'));
CREATE TABLE IF NOT EXISTS audit_logs(
  id SERIAL PRIMARY KEY,
  timestamp TEXT DEFAULT to_char(CURRENT_TIMESTAMP AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS'),
  actor TEXT NOT NULL DEFAULT 'usuario',
  action TEXT NOT NULL,
  module TEXT NOT NULL,
  method TEXT,
  path TEXT,
  status TEXT NOT NULL DEFAULT 'ok',
  summary TEXT,
  details_json TEXT,
  client_ip TEXT);
"""


def get_database_url() -> str | None:
    load_dotenv_once()
    url = (os.environ.get("DATABASE_URL") or os.environ.get("POSTGRES_URL") or "").strip()
    if not url:
        return None
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    return url if url.startswith("postgresql://") else None


def is_postgres() -> bool:
    return get_database_url() is not None


def db_backend_info() -> dict[str, Any]:
    url = get_database_url()
    if url:
        # No exponer credenciales
        host = url.split("@")[-1].split("/")[0] if "@" in url else "configured"
        return {"engine": "postgresql", "host": host, "persistent": True}
    return {"engine": "sqlite", "path": str(path_of("db")), "persistent": True}


def _adapt_sql_for_pg(sql: str) -> tuple[str, bool]:
    """Adapta consultas estilo SQLite (?, INSERT OR REPLACE, datetime('now')) a PostgreSQL."""
    s = sql.strip()
    s = re.sub(
        r"datetime\(\s*'now'\s*\)",
        "to_char(CURRENT_TIMESTAMP AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS')",
        s,
        flags=re.IGNORECASE,
    )
    m = re.match(
        r"INSERT\s+OR\s+REPLACE\s+INTO\s+runs\s*\(([^)]+)\)\s*VALUES\s*\((.+)\)$",
        s,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m:
        cols = [c.strip() for c in m.group(1).split(",")]
        vals = m.group(2).strip()
        updates = ", ".join(f"{c}=EXCLUDED.{c}" for c in cols if c != "id")
        s = f"INSERT INTO runs({', '.join(cols)}) VALUES({vals}) ON CONFLICT (id) DO UPDATE SET {updates}"
    returning_id = False
    if re.match(r"^\s*INSERT\s+INTO\s+(datasets|stations|trials|metrics|reports|audit_logs)\b", s, flags=re.IGNORECASE) and "RETURNING" not in s.upper():
        s = s.rstrip(";") + " RETURNING id"
        returning_id = True
    s = s.replace("?", "%s")
    return s, returning_id


class _PgCursorProxy:
    def __init__(self, cur: Any, returning_id: bool = False):
        self._cur = cur
        self.lastrowid = None
        if returning_id:
            row = cur.fetchone()
            if row is not None:
                self.lastrowid = row[0]

    @property
    def rowcount(self) -> int:
        return self._cur.rowcount

    def fetchone(self):
        return self._cur.fetchone()

    def fetchall(self):
        return self._cur.fetchall()

    def __iter__(self):
        return iter(self._cur)


class _PgConnection:
    def __init__(self, raw_con: Any):
        self._con = raw_con

    def execute(self, sql: str, params: tuple | list = ()) -> _PgCursorProxy:
        s_upper = sql.strip().upper()
        if s_upper.startswith("PRAGMA"):
            return _PgCursorProxy(self._con.cursor(), False)
        pg_sql, returning_id = _adapt_sql_for_pg(sql)
        cur = self._con.cursor()
        cur.execute(pg_sql, tuple(params) if params else None)
        return _PgCursorProxy(cur, returning_id=returning_id)

    def executescript(self, script: str) -> None:
        cur = self._con.cursor()
        for stmt in script.split(";"):
            st = stmt.strip()
            if st:
                cur.execute(st)

    def commit(self) -> None:
        self._con.commit()

    def rollback(self) -> None:
        self._con.rollback()

    def close(self) -> None:
        self._con.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            self._con.rollback()
        else:
            self._con.commit()
        return False


def connect():
    url = get_database_url()
    if url:
        try:
            import psycopg
            return _PgConnection(psycopg.connect(url))
        except ImportError:
            import psycopg2
            return _PgConnection(psycopg2.connect(url))
    p = path_of("db")
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(p)
    con.execute("PRAGMA journal_mode=WAL")
    return con


def init_db() -> None:
    con = connect()
    schema = SCHEMA_POSTGRES if is_postgres() else SCHEMA_SQLITE
    with con:
        con.executescript(schema)
    con.close()
