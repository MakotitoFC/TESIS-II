"""Cultivos: curva Kc por etapas (FAO-56), coeficiente de agotamiento p, raiz y Ky (FAO-33).

Valores TIPICOS de FAO-56 (Allen et al., 1998) y FAO-33: verifiquelos y ajustelos para su cultivo, clima y variedad.
"""
import numpy as np

CROPS = {
    "tomate": {"kc": (0.60, 1.15, 0.80), "stages": (30, 40, 40, 30), "p": 0.40, "zr": (0.7, 1.5), "ky": 1.05},
    "maiz": {"kc": (0.30, 1.20, 0.35), "stages": (20, 35, 40, 30), "p": 0.55, "zr": (1.0, 1.7), "ky": 1.25},
    "papa": {"kc": (0.50, 1.15, 0.75), "stages": (25, 30, 45, 30), "p": 0.35, "zr": (0.4, 0.6), "ky": 1.10},
    "pimiento": {"kc": (0.60, 1.05, 0.90), "stages": (25, 35, 40, 20), "p": 0.30, "zr": (0.5, 1.0), "ky": 1.10},
}
NOTE = "Valores tipicos FAO-56/FAO-33; verifique y ajuste para su cultivo, clima y variedad."


def season_days(crop: str) -> int:
    return int(sum(CROPS[crop]["stages"]))


def default_zr(crop: str) -> float:
    lo, hi = CROPS[crop]["zr"]
    return round((lo + hi) / 2, 2)


def kc_series(crop: str, n_hours: int):
    """Kc horario: inicial constante, desarrollo lineal, medio constante, final lineal (se mantiene al terminar)."""
    ini, mid, end = CROPS[crop]["kc"]
    l1, l2, l3, l4 = CROPS[crop]["stages"]
    x = np.cumsum([0, l1, l2, l3, l4])
    return np.interp(np.arange(n_hours) / 24.0, x, [ini, ini, mid, mid, end])
