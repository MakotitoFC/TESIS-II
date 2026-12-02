"""Inferencia individual ligera: pronostico 1-72 h con intervalo conforme, severidad, recomendacion y explicacion.

Carga SOLO el modelo elegido (cache de 1). La recomendacion de riego es una regla heuristica, NO el MPC (Fase 3b pendiente).
La entrada se trata igual que en el entrenamiento: promedio horario y valores fuera de rango fisico -> faltante.
"""
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..core.config import path_of
from ..ml.explain import groups_for
from ..ml.features import inference_frame
from .ingest import PHYS_RANGE

MAX_MISSING = 0.20
_CACHE: dict = {}
_LOCK = threading.Lock()


# ---------------- reglas puras (probadas por separado) ----------------
def stress_index(theta, theta_cc, theta_pmp, p):
    """Agotamiento Dr y coeficiente de estres Ks (FAO-56): Ks = 1 si Dr <= p; si no, (1-Dr)/(1-p)."""
    dr = float(min(max((theta_cc - theta) / (theta_cc - theta_pmp), 0.0), 1.0))
    return dr, (1.0 if dr <= p else max(0.0, (1 - dr) / (1 - p)))


def stress_class(ks):
    return "sin estres" if ks >= 1 else ("moderado" if ks >= 0.7 else "severo")


def merge_soil(default, req):
    """Los valores de la solicitud (no nulos) pisan a los de la metadata; los que faltan se completan con ella."""
    s = dict(default or {})
    s.update({k: v for k, v in (req or {}).items() if v is not None})
    return s or None


def coverage_warnings(cov, hs, level, tol=0.05):
    return [f"t+{h} h: el intervalo cubrio {100 * c:.0f} % en prueba (nominal {100 * level:.0f} %); es optimista" for h, c in zip(hs, cov) if c < level - tol]


def cross_time(hs, vals, thr):
    """Horas hasta que la serie baja de thr (interpolacion lineal entre horizontes). 0 si ya esta por debajo; None si no ocurre."""
    if vals[0] < thr:
        return 0.0
    for (h0, v0), (h1, v1) in zip(zip(hs, vals), zip(hs[1:], vals[1:])):
        if v1 < thr <= v0:
            return float(h0 + (h1 - h0) * (v0 - thr) / (v0 - v1))
    return None


def recommend(hs, point, lower, soil, quota_mm, eff):
    """quota_mm = cuota DIARIA disponible (mm/dia). Si el volumen la supera, se reparte en varios dias."""
    mad = soil["theta_cc"] - soil["p_depletion"] * (soil["theta_cc"] - soil["theta_pmp"])
    tc_point, tc_safe = cross_time(hs, point, mad), cross_time(hs, lower, mad)
    rec = {"basis": "heuristica (no es el MPC)", "mad": mad, "t_cross_point_h": tc_point, "t_cross_conservative_h": tc_safe}
    if tc_safe is None:
        rec["action"] = "No regar: ni la prediccion ni su limite inferior bajan del umbral MAD en 72 h."
        return rec
    target = (mad + soil["theta_cc"]) / 2  # no llenar hasta CC: evita percolacion
    j = min(range(len(hs)), key=lambda i: abs(hs[i] - tc_safe))
    vol = max(0.0, target - lower[j]) * 1000 * soil["root_depth_m"] / eff
    rec.update(when_h=max(0.0, tc_safe - 2.0), target_theta=target, efficiency=eff, volume_mm=float(vol))
    caveat = "" if tc_point is not None else " [criterio conservador: se basa en el limite inferior del intervalo; la prediccion puntual no baja del umbral]"
    if quota_mm is not None and quota_mm > 0 and vol > quota_mm:
        n = int(np.ceil(vol / quota_mm))
        rec.update(applied_mm=float(quota_mm), n_days=n, quota_limited=True)
        rec["action"] = (f"Regar desde ~{rec['when_h']:.0f} h: se necesitan {vol:.1f} mm y la cuota diaria permite {quota_mm:.1f} mm/dia; "
                         f"repartir en {n} dias (conviene empezar antes) " + caveat).strip()
    else:
        rec.update(applied_mm=float(vol), n_days=1, quota_limited=False)
        rec["action"] = f"Regar en ~{rec['when_h']:.0f} h con {vol:.1f} mm (eficiencia {eff:.0%})." + caveat
    return rec


class Predictor:
    def __init__(self, run_dir: Path):
        ld = lambda n: json.loads((run_dir / n).read_text("utf-8"), parse_constant=lambda c: None)
        self.res, self.inf = ld("results.json"), ld("infer.json")
        if self.res.get("target") != "delta":
            raise ValueError("corrida antigua (objetivo absoluto): reentrene el modelo")
        self.is_nn = self.res["model"] in ("lstm", "lstm_attn")
        if self.is_nn and "scaler" not in self.res:
            raise ValueError("corrida antigua sin escalador guardado: reentrene el modelo")
        i = self.inf
        self.depth, self.hs, self.W = i["depth"], i["horizons"], i["window_h"]
        self.q, self.fill = np.array(i["q"]), np.array(i["fill"], "float32")
        self.mu, self.inv, self.thr = np.array(i["ood"]["mu"]), np.array(i["ood"]["inv"]), i["ood"]["thr"]
        self.groups = groups_for(SimpleNamespace(seq_cols=i["seq_cols"], feat_names=i["feat_names"], depth_col=self.depth), self.is_nn)
        self.i24 = min(range(len(self.hs)), key=lambda k: abs(self.hs[k] - 24))
        if self.is_nn:
            import torch

            from ..ml import nn
            torch.set_num_threads(1)
            self.net = nn._build(self.res["model"], len(i["seq_cols"]), self.res["final_params"])
            self.net.load_state_dict(torch.load(run_dir / "model.pt", weights_only=True))
            self.net.eval()
            sc = self.res["scaler"]
            self.nmu, self.nsd, self.ymu, self.ysd = np.array(sc["mu"], "float32"), np.array(sc["sd"], "float32"), sc["ymu"], sc["ysd"]
        else:
            import joblib
            self.m = joblib.load(run_dir / "model.joblib")
            self.m.set_params(n_jobs=1)

    def _predict(self, xs, wins, y0):
        """xs: (k,f) tabular; wins: (k,W,F) normalizadas (redes). Devuelve P (k,H) absolutas y atencion."""
        if self.is_nn:
            import torch
            with torch.no_grad():
                p, a = self.net(torch.from_numpy(wins.astype("float32")))
            P = (p.numpy() * self.ysd + self.ymu)[:, [h - 1 for h in self.hs]] + y0
            return P, (a.numpy() if a is not None else None)
        return self.m.predict(xs).reshape(len(xs), -1) + y0, None

    def predict(self, rows, soil=None, quota_mm=None, efficiency=0.9):
        import pandas as pd
        t0 = time.perf_counter()
        i = self.inf
        need = ["timestamp", *i["seq_cols"][:-2]]
        keys = set()
        for r in rows:
            keys |= set(r)
        miss = [c for c in need if c not in keys]
        if miss:
            raise ValueError(f"faltan columnas: {miss}")
        df = pd.DataFrame([{k: r.get(k) for k in need} for r in rows])  # solo las columnas necesarias
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df = df.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
        num = df.apply(pd.to_numeric, errors="coerce")
        oor = {}
        for c in num.columns:  # igual que en el entrenamiento: fuera de rango fisico -> faltante
            lo_, hi_ = PHYS_RANGE.get(c, (-np.inf, np.inf))
            bad = (num[c] < lo_) | (num[c] > hi_)
            if bad.any():
                oor[c] = int(bad.sum())
                num.loc[bad, c] = np.nan
        d = num.resample("1h").mean()  # datos de 15 min -> promedio horario, como en la ingesta
        if len(d) < self.W + 1:
            raise ValueError(f"se necesitan al menos {self.W + 1} horas consecutivas (168 de ventana + 1 para el rezago de 168 h); recibidas {len(d)}")
        d = d.iloc[-(self.W + 200):]
        win = d.iloc[-self.W:]
        miss_pct = float(win.isna().to_numpy().mean())
        per_col = win.isna().mean()  # por variable: un sensor caido no debe quedar oculto por el promedio global
        worst = per_col.idxmax()
        if per_col[worst] > MAX_MISSING:
            raise ValueError(f"demasiados datos faltantes en {worst} en las ultimas {self.W} h ({100 * per_col[worst]:.0f} % > {100 * MAX_MISSING:.0f} %)")
        imputed = [c for c in win.columns if win[c].isna().any()]
        d = d.interpolate(limit=3, limit_area="inside")
        F, seq = inference_frame(d, self.depth, i["seq_cols"])
        x = F.iloc[-1].to_numpy("float32")
        names = i["feat_names"]
        if np.isnan(x[names.index("y_lag0")]):
            raise ValueError("falta la humedad actual (ultimo valor) de la profundidad objetivo")
        nan_f = np.isnan(x)
        notes = []
        if oor:
            notes.append(f"valores fuera de rango fisico tratados como faltantes: {oor}")
        if nan_f.any():
            x = np.where(nan_f, self.fill if not self.is_nn else self.mu.astype("float32"), x).astype("float32")
            notes.append(f"{int(nan_f.sum())} variable(s) derivada(s) incompletas se reemplazaron por su media de entrenamiento (prediccion menos fiable)")
        y0 = float(x[names.index("y_lag0")])
        w = np.nan_to_num((seq[-self.W:] - self.nmu) / self.nsd, nan=0.0).astype("float32") if self.is_nn else None
        # lote: [completo] + [una ablacion por grupo] -> una sola llamada al modelo
        gl = list(self.groups.items())
        xs, wins = np.repeat(x[None], len(gl) + 1, 0), (np.repeat(w[None], len(gl) + 1, 0) if self.is_nn else None)
        for k, (_, cols) in enumerate(gl, 1):
            if self.is_nn:
                wins[k][:, cols] = 0.0
            else:
                xs[k][cols] = self.fill[cols]
        P, att = self._predict(xs, wins, y0)
        pred = P[0]
        lo, hi = np.maximum(pred - self.q, 0), pred + self.q
        z = x.astype("float64") - self.mu
        dist = float(np.sqrt(max(z @ self.inv @ z, 0)))
        contrib = sorted([{"group": g, "delta": float(P[k + 1, self.i24] - pred[self.i24])} for k, (g, _) in enumerate(gl)], key=lambda c: -abs(c["delta"]))
        sent = [f"A {self.hs[self.i24]} h, sin el aporte de {c['group']} la humedad predicha seria {abs(c['delta']):.4f} m3/m3 {'menor' if c['delta'] < 0 else 'mayor'}." for c in contrib[:3] if abs(c["delta"]) > 1e-6]
        expl = {"h": self.hs[self.i24], "contributions": contrib, "sentences": sent or ["Ninguna variable cambia de forma apreciable la prediccion (el modelo se parece a la persistencia)."],
                "note": "Reemplazo de cada grupo por su media de entrenamiento; mide dependencia del modelo, no causalidad."}
        if att is not None:
            a = att[0]
            expl["attention"] = {"mass_last_24h": float(a[-24:].sum()), "top_lags": [int(t - len(a) + 1) for t in np.argsort(-a)[:3]]}
        # severidad y recomendacion (los parametros de la solicitud completan/pisan a la metadata)
        soil = merge_soil(i.get("soil_default"), soil)
        if soil and all(soil.get(k) is not None for k in ("theta_cc", "theta_pmp", "p_depletion")):
            cc, pm, p = soil["theta_cc"], soil["theta_pmp"], soil["p_depletion"]
            dr0, ks0 = stress_index(y0, cc, pm, p)
            sev = {"basis": "FAO-56 (Dr, Ks)", "now": {"theta": y0, "dr": dr0, "ks": ks0, "class": stress_class(ks0)},
                   "forecast": [{"h": h, "ks_point": stress_index(pred[k], cc, pm, p)[1], "ks_worst": stress_index(lo[k], cc, pm, p)[1],
                                 "class_worst": stress_class(stress_index(lo[k], cc, pm, p)[1])} for k, h in enumerate(self.hs)]}
            rec = (recommend(self.hs, pred.tolist(), lo.tolist(), {"theta_cc": cc, "theta_pmp": pm, "p_depletion": p, "root_depth_m": soil["root_depth_m"]}, quota_mm, efficiency)
                   if soil.get("root_depth_m") else {"basis": "heuristica (no es el MPC)", "action": "Falta la profundidad radicular para calcular el volumen."})
        else:
            thr = i["thr_fallback"]
            sev = {"basis": "relativa (sin parametros de suelo)", "threshold": thr, "now": {"theta": y0, "class": "bajo el umbral operativo" if y0 < thr else "sobre el umbral operativo"},
                   "forecast": [{"h": h, "below": bool(lo[k] < thr)} for k, h in enumerate(self.hs)]}
            tc = cross_time(self.hs, lo.tolist(), thr)
            rec = {"basis": "heuristica (no es el MPC)", "t_cross_conservative_h": tc,
                   "action": "Sin parametros de suelo no se calcula volumen. " + ("El limite inferior cruza el umbral operativo en ~%.0f h." % tc if tc is not None else "No se prevé cruce del umbral en 72 h.")}
        ood = {"distance": dist, "threshold": self.thr, "flag": bool(dist > self.thr),
               "message": "Entrada fuera de la distribucion de entrenamiento: la prediccion y su intervalo pueden no ser fiables." if dist > self.thr else "Entrada dentro de la distribucion de entrenamiento."}
        interval = {"level": i["level"], "method": "conforme (split) calibrado en validacion", "coverage_test": i["coverage_test"], "n_cal": i["n_cal"],
                    "warnings": coverage_warnings(i["coverage_test"], self.hs, i["level"])}
        if self.is_nn:
            interval["note"] = "La epoca de la red se eligio con la misma validacion usada para calibrar: los intervalos pueden ser optimistas."
        return {"provenance": i["provenance"], "model": self.res["model"], "depth": self.depth, "t0": str(win.index[-1]), "horizons": self.hs,
                "current": {"theta": y0}, "forecast": [{"h": h, "pred": float(pred[k]), "lo": float(lo[k]), "hi": float(hi[k])} for k, h in enumerate(self.hs)],
                "interval": interval, "severity": sev, "recommendation": rec, "explanation": expl, "ood": ood,
                "quality": {"missing_pct": 100 * miss_pct, "imputed": imputed, "out_of_range": oor, "notes": notes},
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}


def get_predictor(run_id: str) -> Predictor:
    with _LOCK:  # evita carreras entre solicitudes que cargan modelos distintos
        if run_id not in _CACHE:
            rd = path_of("runs") / run_id
            if not (rd / "infer.json").exists():
                raise FileNotFoundError("la corrida no esta preparada para inferencia (falta infer.json)")
            _CACHE.clear()  # cache de 1 modelo para ahorrar RAM
            _CACHE[run_id] = Predictor(rd)
        return _CACHE[run_id]
