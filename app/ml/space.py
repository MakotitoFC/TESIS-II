"""Espacios de busqueda de Optuna: definicion por defecto, limites duros (ligereza, equipo de 8 GB), validacion y estrechado.

Formato: {param: {"type": "int"|"float"|"cat", "low", "high", "log"} | {"type": "cat", "choices": [...]}}
"""
import math

CAPS = {  # (min, max) permitidos: protegen la RAM/CPU; None = solo se validan las opciones de CHOICES
    "rf": {"n_estimators": (10, 300), "max_depth": (2, 30), "min_samples_leaf": (1, 30), "max_features": None},
    "xgb": {"n_estimators": (10, 800), "learning_rate": (0.005, 0.5), "max_depth": (2, 10), "subsample": (0.4, 1.0),
            "colsample_bytree": (0.4, 1.0), "reg_lambda": (1e-3, 100.0)},
    "lstm": {"hidden": None, "layers": (1, 2), "dropout": (0.0, 0.5), "lr": (1e-4, 3e-2), "wd": (1e-8, 1e-1), "batch": None},
}
CAPS["lstm_attn"] = CAPS["lstm"]
CHOICES = {"max_features": ["sqrt", "log2", 0.3, 0.5, 0.7, 1.0], "hidden": [16, 24, 32, 48, 64, 96], "batch": [16, 32, 64, 128]}
INT_PARAMS = {"n_estimators", "max_depth", "min_samples_leaf", "layers"}


def default_space(model: str, quick: bool) -> dict:
    I = lambda lo, hi: {"type": "int", "low": lo, "high": hi}
    F = lambda lo, hi, log=False: {"type": "float", "low": lo, "high": hi, "log": log}
    C = lambda *c: {"type": "cat", "choices": list(c)}
    if model == "rf":
        return {"n_estimators": I(30, 60) if quick else I(100, 200), "max_depth": I(6, 20), "min_samples_leaf": I(1, 10), "max_features": C("sqrt", 0.5)}
    if model == "xgb":
        return {"n_estimators": I(60, 120) if quick else I(200, 600), "learning_rate": F(0.02, 0.2, True), "max_depth": I(3, 8),
                "subsample": F(0.6, 1.0), "colsample_bytree": F(0.6, 1.0), "reg_lambda": F(1e-2, 10, True)}
    return {"hidden": C(32, 48, 64), "layers": I(1, 2), "dropout": F(0.1, 0.4), "lr": F(1e-3, 1e-2, True), "wd": F(1e-6, 1e-2, True), "batch": C(32, 64)}


def validate_space(model: str, space: dict) -> dict:
    """Devuelve el espacio limpio (los parametros omitidos usan el valor por defecto). Lanza ValueError si algo excede los limites."""
    caps = CAPS.get(model)
    if caps is None:
        raise ValueError(f"modelo desconocido: {model}")
    out = default_space(model, False)
    for name, s in (space or {}).items():
        if name not in caps:
            raise ValueError(f"parametro no permitido para {model}: {name}")
        if not isinstance(s, dict) or s.get("type") not in ("int", "float", "cat"):
            raise ValueError(f"{name}: tipo invalido")
        t = s["type"]
        if t == "cat":
            ch = s.get("choices")
            if not isinstance(ch, list) or not ch:
                raise ValueError(f"{name}: sin opciones")
            if name not in CHOICES or any(c not in CHOICES[name] for c in ch):
                raise ValueError(f"{name}: opciones permitidas {CHOICES.get(name)}")
            out[name] = {"type": "cat", "choices": ch}
            continue
        if caps[name] is None or (t == "int") != (name in INT_PARAMS):
            raise ValueError(f"{name}: tipo {t} no corresponde a este parametro")
        try:
            lo, hi = float(s["low"]), float(s["high"])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"{name}: low/high invalidos")
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
            raise ValueError(f"{name}: se requiere low <= high")
        cmin, cmax = caps[name]
        if lo < cmin or hi > cmax:
            raise ValueError(f"{name}: fuera de los limites permitidos [{cmin}, {cmax}] (proteccion de recursos)")
        log = bool(s.get("log", False))
        if log and lo <= 0:
            raise ValueError(f"{name}: escala log requiere low > 0")
        out[name] = {"type": t, "low": int(lo) if t == "int" else lo, "high": int(hi) if t == "int" else hi, **({"log": log} if t == "float" else {})}
    return out


def suggest_from_space(trial, space: dict) -> dict:
    p = {}
    for name, s in space.items():
        if s["type"] == "int":
            p[name] = trial.suggest_int(name, int(s["low"]), int(s["high"]))
        elif s["type"] == "float":
            p[name] = trial.suggest_float(name, float(s["low"]), float(s["high"]), log=bool(s.get("log", False)))
        else:
            p[name] = trial.suggest_categorical(name, s["choices"])
    return p


def narrow(space: dict, best: dict) -> dict:
    """Espacio mas estrecho alrededor del mejor valor (siempre dentro del original). Las categorias no se recortan."""
    out = {}
    for name, s in space.items():
        b = best.get(name)
        if s["type"] == "cat" or b is None:
            out[name] = dict(s)
        elif s["type"] == "int":
            w = max(1, round(0.3 * (s["high"] - s["low"])))
            out[name] = {"type": "int", "low": max(s["low"], int(b) - w), "high": min(s["high"], int(b) + w)}
        elif s.get("log"):
            out[name] = {"type": "float", "low": max(s["low"], b / 2), "high": min(s["high"], b * 2), "log": True}
        else:
            w = 0.25 * (s["high"] - s["low"])
            out[name] = {"type": "float", "low": max(s["low"], b - w), "high": min(s["high"], b + w), "log": False}
    return out


def pareto_front(points):
    """Indices de los puntos no dominados (minimizar ambos ejes). points: [(x, y), ...]."""
    idx = []
    for i, (x, y) in enumerate(points):
        if not any((x2 <= x and y2 <= y) and (x2 < x or y2 < y) for j, (x2, y2) in enumerate(points) if j != i):
            idx.append(i)
    return idx
