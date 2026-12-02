"""Carga de config.yaml (cache en memoria) y resolucion de la carpeta de trabajo. No contiene ni lee secretos.

Carpeta de trabajo (ROOT), en este orden: variable AP03_HOME; la carpeta del codigo fuente si contiene config.yaml y pyproject.toml
(ejecucion desde el repositorio); el directorio actual (motor instalado). Si no hay config.yaml se usa la configuracion por defecto empaquetada.
"""
import os
from functools import lru_cache
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "default_config.yaml"


def _home() -> Path:
    env = os.environ.get("AP03_HOME")
    if env:
        return Path(env).resolve()
    src = Path(__file__).resolve().parents[2]
    if (src / "config.yaml").exists() and (src / "pyproject.toml").exists():
        return src
    return Path.cwd().resolve()


ROOT = _home()


@lru_cache(maxsize=1)
def get_config() -> dict:
    p = ROOT / "config.yaml"
    with open(p if p.exists() else DEFAULT_CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)


def path_of(key: str) -> Path:
    return ROOT / get_config()["paths"][key]
