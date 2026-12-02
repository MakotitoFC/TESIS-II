"""Balance hidrico FAO-56 de la zona radicular (1 capa, paso horario) y simulacion de estrategias de riego.

theta' = theta + (u*eficiencia + P_efectiva - ETc_ajustada) / (1000 Zr); lo que supera CC drena (percolacion profunda).
Simplificaciones: 1 sola capa, Zr constante, drenaje instantaneo, escorrentia si la lluvia supera la infiltracion horaria.
"""
import numpy as np

MPC_STRATEGIES = ("mpc", "mpc_lstm", "xgb_ga")
CAL_INTERVAL_DAYS = 2
BACKLOG_CAP_MM = 50.0  # tope de riego pendiente (evita acumular atrasos infinitos cuando la cuota no alcanza)


def make_params(cc, pmp, p, zr, eff=0.9, imin=0.5, imax=4.0, infil=20.0, theta0=None):
    if not (0 < pmp < cc < 1) or not (0 < p < 1) or zr <= 0 or not (0.3 < eff <= 1):
        raise ValueError("parametros de suelo/cultivo/riego invalidos")
    mad = cc - p * (cc - pmp)
    return {"cc": cc, "pmp": pmp, "p": p, "zr": zr, "eff": eff, "imin": imin, "imax": imax, "infil": infil, "mad": mad,
            "theta_ref": mad + 0.3 * (cc - mad), "theta0": theta0 if theta0 is not None else mad + 0.7 * (cc - mad)}


def step(theta, u, eto, pr, kc, par):
    """Un paso horario (escalares o arreglos). Devuelve theta', DP, Ks, ETc ajustada, escorrentia (mm)."""
    cc, pm, p, zr = par["cc"], par["pmp"], par["p"], par["zr"]
    dr = np.clip((cc - theta) / (cc - pm), 0.0, 1.0)
    ks = np.where(dr <= p, 1.0, np.maximum(0.0, (1.0 - dr) / (1.0 - p)))
    etc = np.minimum(kc * eto * ks, np.maximum(theta - pm, 0.0) * 1000 * zr)
    ro = np.maximum(pr - par["infil"], 0.0)
    th = theta + (u * par["eff"] + (pr - ro) - etc) / (1000 * zr)
    dp = np.maximum(th - cc, 0.0) * 1000 * zr
    return np.minimum(th, cc), dp, ks, etc, ro


def simulate(strategy, clim, kc, par, quota, mpc=None, cal_factor=1.2, seed=0, sensor_noise=0.0, delay_h=0):
    """strategy: calendario | umbral | etc100 | mpc | mpc_lstm | xgb_ga. clim: {'ts','eto','pr'} horarios. quota: mm/dia brutos.

    sensor_noise: DE de la humedad MEDIDA (m3/m3), igual para el umbral y el MPC. delay_h: horas entre la decision y la llegada del agua (el MPC
    y las reglas NO lo modelan). Devuelve series (u = agua entregada a la planta, u_dec = decidida) y balance."""
    from .mpc import mpc_plan

    ts, eto, pr = clim["ts"], np.asarray(clim["eto"], float), np.asarray(clim["pr"], float)
    n = len(eto)
    hod = np.asarray(ts.hour)
    day = np.asarray((ts.normalize() - ts[0].normalize()).days)
    etp = kc * eto
    etc_day = np.bincount(day, weights=etp, minlength=day[-1] + 1)
    peff_day = np.bincount(day, weights=pr - np.maximum(pr - par["infil"], 0.0), minlength=day[-1] + 1)
    etc_mean = float(etc_day.mean())
    th, pend, used, cur, plan, plan_t0 = par["theta0"], 0.0, 0.0, -1, None, 0
    rng, rng_s, buf = np.random.default_rng(seed), np.random.default_rng(seed + 7), [0.0] * delay_h
    rec = {k: np.zeros(n) for k in ("theta", "u", "dp", "ks", "etc", "ro", "u_dec")}
    for t in range(n):
        if day[t] != cur:
            cur, used = day[t], 0.0
        if hod[t] == 6:
            d = max(day[t] - 1, 0)
            if strategy == "calendario" and day[t] % CAL_INTERVAL_DAYS == 0:
                pend += CAL_INTERVAL_DAYS * etc_mean * cal_factor / par["eff"]  # calendario calibrado con la ETc media x factor de sobre-riego (supuesto)
            elif strategy == "umbral":
                thm = th + (rng_s.normal(0, sensor_noise) if sensor_noise else 0.0)  # mismo ruido de sensor que ve el MPC
                if thm < par["mad"]:
                    pend += (par["cc"] - thm) * 1000 * par["zr"] / par["eff"]
            elif strategy == "etc100":
                pend += max(etc_day[d] - peff_day[d], 0.0) / par["eff"]
            pend = min(pend, BACKLOG_CAP_MM)
        if strategy in MPC_STRATEGIES:
            if plan is None or t - plan_t0 >= mpc["replan_h"]:
                plan, plan_t0 = mpc_plan(th, t, int(hod[t]), used, quota, eto, pr, kc, par, mpc, rng, plan, plan_t0, rec=rec), t
            u_req = float(plan[t - plan_t0])
        else:
            u_req = min(pend, par["imax"])
        u = min(u_req, par["imax"], max(quota - used, 0.0))
        used += u
        if strategy not in MPC_STRATEGIES:
            pend = max(pend - u, 0.0)
        u_dec = u
        if delay_h:  # el agua decidida ahora llega delay_h horas despues
            buf.append(u)
            u = buf.pop(0)
        th_new, dp, ks, etc, ro = step(th, u, eto[t], pr[t], kc[t], par)
        for k, v in (("theta", th_new), ("u", u), ("dp", dp), ("ks", ks), ("etc", etc), ("ro", ro), ("u_dec", u_dec)):
            rec[k][t] = v
        th = float(th_new)
    rec["etp"], rec["day"], rec["theta0"], rec["pe"] = etp, day, par["theta0"], pr - rec["ro"]
    return rec
