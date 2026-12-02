"""Corrida de escenarios (clima x cuota x condiciones del sensor/actuador) con estrategias: calendario, umbral, ETc 100 %, MPC (algoritmo
genetico) y, opcionalmente, los hibridos MPC + LSTM-Attention y XGBoost + AG (entrenados con trayectorias simuladas).

Resultados SIMULADOS (provenance = simulado). La comparacion de agua usa el RIEGO AJUSTADO (corregido por el agua que queda almacenada al final
del ciclo, misma humedad inicial); el 'calendario' incluye un factor de sobre-riego SUPUESTO. La referencia exigente es el umbral de humedad.
Todas las estrategias ven el mismo ruido de sensor y el mismo retardo del actuador.

Uso: python -m app.sim.run --config runs/sim_<id>/cfg.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..core.config import get_config
from ..core.db import connect
from ..ml.cv import jsonable
from ..ml.train import emit
from . import crops, kpi
from .engine import make_params, simulate
from .mpc import mpc_config
from .site import load_site

BASE = ["calendario", "umbral", "etc100", "mpc"]
HYB = ("mpc_lstm", "xgb_ga")
CLIMATES = {"normal": "Normal", "seco": "Seco (ETo +10 %, lluvia -50 %)", "humedo": "Húmedo (ETo -5 %, lluvia +50 %)",
            "ola_calor": "Ola de calor (ETo +28 % durante 10 dias a mitad de ciclo)", "mas2c": "+2 °C (ETo +5 %, aproximación)", "arido": "Árido (sin lluvia)"}
NAMES = {"calendario": "calendario", "umbral": "umbral de humedad", "etc100": "ETc 100 %", "mpc": "MPC", "mpc_lstm": "MPC + LSTM-Attention", "xgb_ga": "XGBoost + AG"}
EQ_TOL = 0.5  # % de diferencia que se considera equivalente


def apply_climate(name, eto, pr):
    eto, pr = eto.copy(), pr.copy()
    n = len(eto)
    if name == "seco":
        eto, pr = eto * 1.10, pr * 0.5
    elif name == "humedo":
        eto, pr = eto * 0.95, pr * 1.5
    elif name == "ola_calor":
        a = n // 2
        eto[a:a + 240] *= 1.28
    elif name == "mas2c":
        eto = eto * 1.05
    elif name == "arido":
        pr = pr * 0.0
    elif name != "normal":
        raise ValueError(f"escenario climatico desconocido: {name}")
    return eto, pr


YTOL = 0.01  # diferencia de rendimiento relativo que se considera equivalente


def compare(ref, x):
    """x frente a ref -> (categoria, ahorro de agua %, diferencia de rendimiento). Considera agua Y rendimiento: mejor | equivalente | peor | compromiso.
    'compromiso' = ahorra agua pero rinde menos (o al reves): es moverse por la curva agua-rendimiento, no un ahorro."""
    s, dy = kpi.savings(ref, x), x["rendimiento_relativo"] - ref["rendimiento_relativo"]
    if s is None:
        return "sin_dato", None, dy
    if abs(s) <= EQ_TOL and abs(dy) <= YTOL:
        return "equivalente", s, dy
    if (s > EQ_TOL and dy >= -YTOL) or (dy > YTOL and s >= -EQ_TOL):
        return "mejor", s, dy
    if (s < -EQ_TOL and dy <= YTOL) or (dy < -YTOL and s <= EQ_TOL):
        return "peor", s, dy
    return "compromiso", s, dy


def _best_ref(strat, x):
    """Referencia convencional frente a la que se evalua x: la de menor riego ajustado que rinde al menos lo que x (menos 0,01); si ninguna, la de mayor rendimiento."""
    base = {k: v for k, v in strat.items() if k in ("calendario", "umbral", "etc100")}
    ok = {k: v for k, v in base.items() if v["rendimiento_relativo"] >= x["rendimiento_relativo"] - YTOL}
    k = min(ok, key=lambda n: ok[n]["riego_ajustado_mm"]) if ok else max(base, key=lambda n: base[n]["rendimiento_relativo"])
    return k, base[k]


def _verdict(s):
    return f"ahorra {s:.1f} %." if s > EQ_TOL else (f"usa {-s:.1f} % MÁS agua." if s < -EQ_TOL else f"es equivalente (±{EQ_TOL} %).")


def _phrase(who, kname, ref, x):
    """Frase honesta de x frente a una referencia, con agua Y rendimiento. Devuelve (texto, categoria)."""
    cat, s, dy = compare(ref, x)
    head = (f"{who} ({x['riego_ajustado_mm']:.0f} mm ajustados, rendimiento {x['rendimiento_relativo']:.3f}) frente a {NAMES[kname]} "
            f"({ref['riego_ajustado_mm']:.0f} mm, rendimiento {ref['rendimiento_relativo']:.3f}): ")
    if cat == "equivalente":
        body = f"equivalente en agua (±{EQ_TOL} %) y en rendimiento (±{YTOL})."
    elif cat == "mejor":
        body = "mejor: " + (f"ahorra {s:.1f} % de agua" if s > EQ_TOL else "igual agua") + (f" y rinde {dy:+.3f} mas." if dy > YTOL else " sin perder rendimiento.")
    elif cat == "peor":
        body = "peor: " + (f"usa {-s:.1f} % MÁS agua" if s < -EQ_TOL else "igual agua") + (f" y rinde {dy:+.3f}." if dy < -YTOL else " sin mejorar el rendimiento.")
    elif cat == "compromiso":
        body = "compromiso, no ahorro: " + (f"ahorra {s:.1f} % de agua pero rinde {dy:+.3f}." if s > 0 else f"usa {-s:.1f} % mas agua y rinde {dy:+.3f}.")
        if x.get("productividad_agua") and ref.get("productividad_agua"):
            r = x["productividad_agua"] / ref["productividad_agua"] - 1
            body += (f" Productividad del agua (rendimiento por mm ajustado): {r * 100:+.1f} % respecto de la referencia"
                     + (": ambos puntos están sobre la misma curva agua-rendimiento, no hay mejora de eficiencia." if abs(r) < 0.02 else "."))
    else:
        body = "sin dato."
    return head + body, cat


def interpret(strat, quota_factor, cal_factor, hyb_info=None, cond=None):
    """Lectura honesta: cada estrategia avanzada se compara con la MEJOR referencia convencional que no pierde rendimiento, no solo con las ingenuas."""
    m, cond = strat["mpc"], cond or {}
    out = []
    kn, ref = _best_ref(strat, m)
    sent, cat = _phrase("MPC", kn, ref, m)
    out.append(sent)
    s, g = kpi.savings(ref, m), kpi.savings(ref, m, key="riego_mm")
    if g is not None and s is not None and abs(g - s) > 2:
        out.append(f"Sin ajustar por almacenamiento, el MPC {_verdict(g)} Esa diferencia es agua que queda almacenada en el suelo al terminar el ciclo "
                   f"(MPC {m['delta_almacenamiento_mm']:+.0f} mm, {NAMES[kn]} {ref['delta_almacenamiento_mm']:+.0f} mm), no agua perdida.")
    if kn == "umbral" and cat in ("equivalente", "peor"):
        harsh = cond.get("sensor_noise", 0) > 0.005 or cond.get("delay_h", 0) > 0
        out.append((f"Aun con ruido de sensor de {cond.get('sensor_noise', 0):g} m³/m³ y retardo de {cond.get('delay_h', 0)} h, el control por umbral no pierde frente al MPC. "
                    if harsh else "El control por umbral mide la humedad con poco ruido y sin retraso, y el modelo de 1 capa no tiene dinámicas que requieran anticipación: aquí el MPC no aporta ahorro sobre el umbral. ")
                   + "La ventaja potencial del MPC (anticipar lluvia/ETo y repartir una cuota escasa) no se manifiesta en este escenario.")
    for h in HYB:
        if h not in strat:
            continue
        x = strat[h]
        kh, rh = _best_ref(strat, x)
        out.append(_phrase(NAMES[h], "mpc", m, x)[0] + " " + _phrase(NAMES[h], kh, rh, x)[0])
    if "mpc_lstm" in strat:
        i = (hyb_info or {}).get("mpc_lstm")
        mag = ((f" El LSTM reduce el error del modelo físico a 24 h un {i['mejora_pct']:.0f} %, pero ese error ya es pequeño (~{i['error_tipico_mm']:.2f} mm de agua en la zona radicular): hay poco que corregir."
                if i["mejora_pct"] > 0 else
                f" El LSTM no mejora el error del modelo físico a 24 h ({i['mejora_pct']:+.0f} %); ese error ya es pequeño (~{i['error_tipico_mm']:.2f} mm de agua en la zona radicular): hay poco que corregir.")
               if i and i.get("mejora_pct") is not None else "")
        out.append("MPC + LSTM: en este mundo simulado la ventaja del LSTM solo puede venir de corregir el desajuste inyectado al MPC físico; no demuestra mejora en campo." + mag)
    if "xgb_ga" in strat:
        out.append("XGBoost + AG: el XGBoost es un sustituto de la física de la propia simulación; no aporta información nueva y su error de aproximación puede degradar el plan.")
    if quota_factor < 1:
        low = min(v["rendimiento_relativo"] for v in strat.values())
        out.append("La cuota reducida no fue restrictiva (todas las estrategias mantienen ≥ 0,99 de rendimiento relativo): estos resultados no miden resiliencia a la escasez." if low >= 0.99 else
                   f"La cuota reducida SÍ fue restrictiva: el rendimiento relativo baja hasta {low:.3f} según la estrategia (Ks entre 0,7 y 1 también reduce la cosecha aunque no cuente como estrés severo). "
                   "La comparación relevante es agua Y rendimiento: un menor riego con menor cosecha es un compromiso, no un ahorro.")
    c = kpi.savings(strat["calendario"], m)
    out.append(f"El ahorro frente al calendario ({c:.1f} %) depende del sobre-riego supuesto de {cal_factor} y de que el calendario ignora la lluvia: no es una mejora medida.")
    return out


def summarize(scenarios):
    """Resumen por condicion: el MPC frente a la referencia convencional comparable, considerando agua Y rendimiento
    (mejor | equivalente | peor | compromiso). 'compromiso' = ahorra agua pero pierde rendimiento (o al reves): no es un ahorro."""
    rows, cnt = [], {"mejor": 0, "equivalente": 0, "peor": 0, "compromiso": 0}
    for s in scenarios:
        st = s["strategies"]
        m = st["mpc"]
        kn, ref = _best_ref(st, m)
        cat, d, dy = compare(ref, m)
        cnt[cat if cat in cnt else "compromiso"] += 1
        rows.append({"escenario": s["name"], "referencia": NAMES[kn], "categoria": cat, "mpc_mm": m["riego_ajustado_mm"], "ref_mm": ref["riego_ajustado_mm"], "dif_agua_pct": d,
                     "mpc_rend": m["rendimiento_relativo"], "ref_rend": ref["rendimiento_relativo"], "dif_rend": dy,
                     "prod_mpc": m.get("productividad_agua"), "prod_ref": ref.get("productividad_agua")})
    return {"filas": rows, "conteo": cnt, "n": len(scenarios), "tolerancia_agua_pct": EQ_TOL, "tolerancia_rendimiento": YTOL}


def caveats(cal_factor, hyb):
    c = ["Todos los resultados son SIMULADOS; no son ahorro medido.",
         "Riego ajustado = riego bruto corregido por el agua que queda de más o de menos almacenada en el suelo al terminar el ciclo (misma humedad inicial): así las estrategias se comparan con igual estado final.",
         f"El calendario riega con un factor de sobre-riego supuesto de {cal_factor}: el ahorro frente a el depende de ese supuesto; la referencia exigente es el umbral de humedad.",
         "Todas las estrategias ven el mismo ruido de sensor y el mismo retardo del actuador; ni el MPC ni las reglas modelan el retardo.",
         "El MPC usa el balance FAO-56 como modelo de predicción, con desajuste deliberado (sesgo de Kc, ETo ruidosa, lluvia subestimada, sensor con ruido).",
         "Modelo de 1 capa con Zr constante; ETo diaria de Penman-Monteith repartida por hora (o ETo horaria del proveedor del clima); pronóstico del MPC derivado de la serie real.",
         "Los pronosticadores de la Fase 2 (humedad a 10/30/60 cm) no reciben el riego como entrada, por eso no pueden evaluar planes de riego: los modelos de los híbridos son otros, entrenados con trayectorias de esta simulación."]
    c.append("MPC + LSTM-Attention: un LSTM entrenado con la simulación corrige el modelo FAO-56 del MPC (residuos a 24 h); su ventaja solo puede venir del desajuste inyectado." if "mpc_lstm" in hyb
             else "El híbrido MPC + LSTM-Attention no se incluyó en esta corrida.")
    c.append("XGBoost + AG: un XGBoost entrenado con planes aleatorios sobre la simulación sustituye al modelo físico dentro del AG (modelo sustituto)." if "xgb_ga" in hyb
             else "El híbrido XGBoost + AG no se incluyó en esta corrida.")
    return c


def main(cfg_path):
    cfg = json.loads(Path(cfg_path).read_text("utf-8"))
    get_config()["paths"].update(cfg.get("paths", {}))
    t0, out = time.time(), Path(cfg["out_dir"])
    hyb = [h for h in cfg.get("hybrids", []) if h in HYB]
    order = BASE + hyb
    prof, cl = load_site(cfg["site_id"])
    s = prof["soil"]
    par = make_params(s["cc"], s["pmp"], prof["p"], prof["zr"], eff=prof["eff"], imin=cfg["imin"], imax=cfg["imax"])
    n = len(cl)
    kc = crops.kc_series(prof["crop"], n)
    eto0, pr0 = cl["ETO"].to_numpy(float), cl["PRECTOT"].to_numpy(float)
    ts = cl["timestamp"]
    ts = ts.dt.tz_localize(None) if getattr(ts.dt, "tz", None) is not None else ts
    import pandas as pd
    idx = pd.DatetimeIndex(ts)
    etc_day = np.bincount(np.asarray((idx.normalize() - idx[0].normalize()).days), weights=kc * eto0)
    qbase = float(cfg["quota_mm_day"] or np.ceil(1.15 * np.percentile(etc_day, 95) / par["eff"] * 10) / 10)
    mcfg = mpc_config(cfg["mpc_mode"], replan_h=cfg.get("replan_h"), kc_bias=cfg.get("kc_bias"), eto_noise=cfg.get("eto_noise"),
                      rain_skill=cfg.get("rain_skill"), sensor_noise=cfg.get("sensor_noise"))
    res = {"sim_id": cfg["sim_id"], "status": "running", "site": {k: prof[k] for k in ("site_id", "name", "crop", "lat", "lon", "taw_mm", "raw_mm", "zr", "p", "eff")},
           "soil": s, "provenance": "simulado", "quota_base_mm_day": qbase, "mpc": {k: v for k, v in mcfg.items() if k != "w"}, "mpc_weights": mcfg["w"],
           "cal_factor": cfg["cal_factor"], "limits": {"cc": par["cc"], "mad": par["mad"], "pmp": par["pmp"], "theta_ref": par["theta_ref"]},
           "strategies": order, "hybrids": {}, "scenarios": [], "caveats": caveats(cfg["cal_factor"], hyb), "seconds": 0}
    atomic = lambda: (out / "results.json").write_text(json.dumps(jsonable(res), ensure_ascii=False), "utf-8")
    atomic()
    con = connect()
    with con:
        con.execute("INSERT OR REPLACE INTO runs(id,kind,model,status,config_json,started_at) VALUES(?,?,?,?,?,datetime('now'))", (cfg["sim_id"], "sim", "fao56", "running", json.dumps(cfg)))
    emit(stage="start", scenarios=len(cfg["scenarios"]), quota_base=qbase, mode=cfg["mpc_mode"], hybrids=hyb)

    mc_for = {}
    if hyb:
        from . import hybrid
        preset, rng_h = hybrid.PRESETS[cfg["mpc_mode"]], np.random.default_rng(cfg["seed"] + 1)
        if "mpc_lstm" in hyb:
            try:
                import torch  # noqa: F401
            except ImportError:
                emit(stage="error", msg="MPC + LSTM requiere PyTorch (CPU)")
                raise SystemExit(2)
            emit(stage="train", model="mpc_lstm")
            cor = hybrid.train_corrector(hybrid.make_trajs(eto0, pr0, kc, idx, par, qbase, preset["n_traj"], rng_h), par, mcfg, preset["epochs"], preset["step"], seed=cfg["seed"])
            mc_for["mpc_lstm"], res["hybrids"]["mpc_lstm"] = {**mcfg, "corrector": cor}, cor.info
            emit(stage="trained", model="mpc_lstm", mejora_pct=cor.info["mejora_pct"], seconds=cor.info["segundos"])
        if "xgb_ga" in hyb:
            emit(stage="train", model="xgb_ga")
            sur = hybrid.train_surrogate(eto0, pr0, kc, np.asarray(idx.hour), par, qbase, mcfg, preset["sur_n"], preset["sur_trees"], cfg["seed"], get_config()["resources"]["n_jobs"])
            mc_for["xgb_ga"], res["hybrids"]["xgb_ga"] = {**mcfg, "surrogate": sur}, sur.info
            emit(stage="trained", model="xgb_ga", r2=sur.info["r2_validacion"], seconds=sur.info["segundos"])
        atomic()

    for si, sc in enumerate(cfg["scenarios"]):
        eto, pr = apply_climate(sc["climate"], eto0, pr0)
        quota = qbase * sc["quota_factor"]
        sn = float(sc["sensor_noise"]) if sc.get("sensor_noise") is not None else float(mcfg["sensor_noise"])
        dl = int(sc.get("delay_h") or 0)
        clim = {"ts": idx, "eto": eto, "pr": pr}
        strat, daily, detail = {}, {}, {}
        for name in order:
            ts_ = time.time()
            mc_s = {**mc_for.get(name, mcfg), "sensor_noise": sn}  # el MPC ve el mismo ruido que el umbral
            rec = simulate(name, clim, kc, par, quota, mpc=mc_s, cal_factor=cfg["cal_factor"], seed=cfg["seed"], sensor_noise=sn, delay_h=dl)
            k = kpi.kpis(rec, par, prof["ky"], prof.get("ym_kg_ha"), cfg["kwh_m3"], cfg["price_kwh"])
            k["segundos_calculo"] = round(time.time() - ts_, 2)
            strat[name] = k
            nd = int(rec["day"].max()) + 1
            by = lambda w, f=np.bincount: [round(float(x), 4) for x in f(rec["day"], weights=w, minlength=nd)]
            daily[name] = {"theta": [round(float(x), 4) for x in np.bincount(rec["day"], weights=rec["theta"], minlength=nd) / np.maximum(np.bincount(rec["day"], minlength=nd), 1)],
                           "riego": by(rec["u"]), "riego_decidido": by(rec["u_dec"]), "percolacion": by(rec["dp"]), "etc": by(rec["etc"])}
            a = n // 2
            detail[name] = [round(float(x), 4) for x in rec["theta"][a:a + 72]]
            emit(stage="strategy", scenario=si + 1, of=len(cfg["scenarios"]), strategy=name, riego_mm=round(k["riego_mm"], 1), seconds=k["segundos_calculo"])
        sav = {b: {o: kpi.savings(strat[b], strat[o]) for o in order if o != b} for b in order}
        nm = f"{CLIMATES[sc['climate']].split(' (')[0]} | cuota {round(100 * sc['quota_factor'])} %"
        nm += f" | sensor ±{sn:g}" if abs(sn - float(mcfg["sensor_noise"])) > 1e-12 else ""
        nm += f" | retardo {dl} h" if dl else ""
        res["scenarios"].append({"name": nm, "climate": sc["climate"], "climate_desc": CLIMATES[sc["climate"]], "quota_factor": sc["quota_factor"], "quota_mm_day": quota,
                                 "sensor_noise": sn, "delay_h": dl, "strategies": strat, "savings_pct": sav,
                                 "interpretation": interpret(strat, sc["quota_factor"], cfg["cal_factor"], res["hybrids"], {"sensor_noise": sn, "delay_h": dl}),
                                 "daily": daily, "detail72_theta": detail})
        res["resumen_condiciones"] = summarize(res["scenarios"])
        res["seconds"] = round(time.time() - t0, 1)
        atomic()
        with con:
            for name, k in strat.items():
                for key in ("riego_mm", "riego_ajustado_mm", "percolacion_mm", "rendimiento_relativo", "horas_estres_severo", "costo_bombeo_usd_ha"):
                    con.execute("INSERT INTO metrics(run_id,fold,horizon_h,depth_cm,name,value,provenance) VALUES(?,?,?,?,?,?,?)",
                                (cfg["sim_id"], -1, 0, 0, f"sim:{res['scenarios'][-1]['name']}:{name}:{key}", float(k[key]), "simulado"))
    res["status"], res["seconds"] = "done", round(time.time() - t0, 1)
    atomic()
    with con:
        con.execute("UPDATE runs SET status='done', finished_at=datetime('now') WHERE id=?", (cfg["sim_id"],))
    con.close()
    emit(stage="done", seconds=res["seconds"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    main(ap.parse_args().config)
