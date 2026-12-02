"""Carga opcional de variables desde .env local hacia os.environ (sin sobrescribir entorno ni exponer secretos)."""
import os
from pathlib import Path

from .config import ROOT

_LOADED = False


def load_dotenv_once() -> None:
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    for base in (ROOT, Path.cwd()):
        env_path = base / ".env"
        if env_path.is_file():
            try:
                for raw in env_path.read_text(encoding="utf-8").splitlines():
                    line = raw.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip('"').strip("'")
                    if k and k not in os.environ:
                        os.environ[k] = v
            except OSError:
                pass
            break
