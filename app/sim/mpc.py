"""MPC con horizonte deslizante resuelto por algoritmo genetico (NumPy, CPU).

Tres variantes comparten el optimizador (AG) y cambian el MODELO DE PREDICCION:
- mpc: balance hidrico FAO-56 con DESAJUSTE respecto de la 'planta' (sesgo de Kc, ETo ruidosa, lluvia subestimada, sensor con ruido);
- mpc_lstm: igual, mas una correccion aditiva de la humedad prevista aprendida por un LSTM-Attention (residuos a 24 h);
- xgb_ga: un XGBoost entrenado con la simulacion sustituye al modelo fisico dentro del AG (modelo sustituto).

Costo: J = wq*sum(max(0, theta_ref - theta)^2 [mm^2]) + wdp*sum(DP) + ww*sum(u) + wr*sum(du^2); u en {0} U [Imin, Imax] por hora,
cuota diaria como restriccion dura (reparacion por escalado). Diferencia con el manuscrito: penalizacion de deficit unilateral y termino de agua.
"""
import numpy as np

from .engine import step

W_DEFAULT = {"q": 0.05, "dp": 2.0, "water": 0.5, "r": 0.02}
MODES = {"fast": {"pop": 24, "gens": 12, "replan_h": 6}, "light": {"pop": 60, "gens": 40, "replan_h": 6}, "paper": {"pop": 120, "gens": 80, "replan_h": 3}}


def mpc_config(mode="light", **over):
    cfg = {"horizon_h": 24, "kc_bias": -0.10, "eto_noise": 0.15, "rain_skill": 0.7, "sensor_noise": 0.002, "w": dict(W_DEFAULT), **MODES[mode]}
    cfg.update({k: v for k, v in over.items() if v is not None})
    return cfg


def repair(u, hod0, q_today, q_full):
    """Cuota diaria dura: el tramo que queda del dia actual <= q_today y el tramo siguiente <= q_full (escalado)."""
    N = u.shape[1]
    n1 = min(24 - hod0 if hod0 > 0 else 24, N)
    for a, b, q in ((0, n1, q_today), (n1, N, q_full)):
        if b > a:
            s = u[:, a:b].sum(1)
            u[:, a:b] *= np.minimum(1.0, q / np.maximum(s, 1e-9))[:, None]
    return u


def rollout_cost(th0, u, eto_f, pr_f, kc_f, par, w, corr=None):
    """corr (N,): correccion aditiva de la humedad prevista (LSTM); afecta al deficit, no a la percolacion."""
    th = np.full(u.shape[0], th0, dtype=float)
    stress = np.zeros_like(th)
    dps = np.zeros_like(th)
    for k in range(u.shape[1]):
        th, dp, _, _, _ = step(th, u[:, k], eto_f[k], pr_f[k], kc_f[k], par)
        thc = th if corr is None else th + corr[k]
        stress += (np.maximum(0.0, par["theta_ref"] - thc) * 1000 * par["zr"]) ** 2
        dps += dp
    return w["q"] * stress + w["dp"] * dps + w["water"] * u.sum(1) + w["r"] * (np.diff(u, axis=1) ** 2).sum(1)


def free_min(th0, eto_f, pr_f, kc_f, par, corr=None):
    """Minimo de theta en el horizonte SIN riego (atajo: si no baja de theta_ref no hace falta optimizar)."""
    th, m = th0, th0
    for k in range(len(eto_f)):
        th = float(step(th, 0.0, eto_f[k], pr_f[k], kc_f[k], par)[0])
        m = min(m, th + (0.0 if corr is None else float(corr[k])))
    return m


def ga_plan(th0, eto_f, pr_f, kc_f, par, hod0, q_today, q_full, cfg, rng, warm=None, cost_fn=None, corr=None):
    N, P, G = len(eto_f), cfg["pop"] + cfg["pop"] % 2, cfg["gens"]
    imin, imax, w = par["imin"], par["imax"], cfg["w"]
    cost = cost_fn or (lambda U: rollout_cost(th0, U, eto_f, pr_f, kc_f, par, w, corr))
    pop = rng.uniform(0, imax, (P, N)) * (rng.random((P, N)) < 0.15)
    pop[0] = 0.0
    if warm is not None and len(warm):
        pop[1, :len(warm)] = warm[:N]
    vol = max(0.0, par["theta_ref"] - free_min(th0, eto_f, pr_f, kc_f, par, corr)) * 1000 * par["zr"] / par["eff"]  # heuristico: bloque just-in-time
    pop[2, :min(N, int(np.ceil(vol / imax)))] = imax

    def decode(g):
        return repair(np.where(g < imin, 0.0, np.minimum(g, imax)), hod0, q_today, q_full)

    U = decode(pop)
    J = cost(U)
    for _ in range(G):
        elite = pop[np.argsort(J)[:2]].copy()
        a = rng.integers(0, P, (P, 3))
        par_ = pop[a[np.arange(P), np.argmin(J[a], axis=1)]]
        p1, p2 = par_[0::2], par_[1::2]
        r = rng.random(p1.shape)
        beta = np.where(r <= 0.5, (2 * r) ** (1 / 16), (1 / (2 * (1 - r) + 1e-12)) ** (1 / 16))  # SBX, eta = 15
        c1, c2 = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2), 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
        do = (rng.random((p1.shape[0], 1)) < 0.9)
        pop = np.empty_like(pop)
        pop[0::2], pop[1::2] = np.where(do, c1, p1), np.where(do, c2, p2)
        rm = rng.random(pop.shape)
        delta = np.where(rm < 0.5, (2 * rm) ** (1 / 21) - 1, 1 - (2 * (1 - rm) + 1e-12) ** (1 / 21))  # mutacion polinomial, eta = 20
        pop = np.clip(pop + (rng.random(pop.shape) < 1.5 / N) * delta * imax, 0.0, imax)
        pop[:2] = elite
        U = decode(pop)
        J = cost(U)
    i = int(np.argmin(J))
    return U[i], float(J[i])


def _fc(x, t, N):
    f = x[t:t + N]
    return np.concatenate([f, np.full(N - len(f), f[-1] if len(f) else 0.0)]) if len(f) < N else f


def mpc_plan(th, t, hod_t, used, quota, eto, pr, kc, par, cfg, rng, prev, prev_t0, rec=None):
    """Plan de N horas desde t (se aplican las primeras replan_h). Devuelve el arreglo completo."""
    N = cfg["horizon_h"]
    eto_f = _fc(eto, t, N) * np.exp(rng.normal(0, cfg["eto_noise"]))
    pr_f = _fc(pr, t, N) * cfg["rain_skill"]
    kc_f = _fc(kc, t, N) * (1 + cfg["kc_bias"])
    th_est = float(np.clip(th + rng.normal(0, cfg["sensor_noise"]), par["pmp"], par["cc"]))
    corr, cost_fn = None, None
    sur = cfg.get("surrogate")
    if sur is not None:
        if sur.no_deficit(th_est, hod_t, eto_f, pr_f, kc_f, par):
            return np.zeros(N)  # atajo con el propio sustituto (no usa el modelo fisico)
        cost_fn = sur.cost_fn(th_est, hod_t, eto_f, pr_f, kc_f, cfg["w"])
    else:
        cor = cfg.get("corrector")
        if cor is not None and rec is not None and t >= cor.hist and N == cor.fut:
            corr = cor.correction(rec, t, eto, pr, kc, eto_f, pr_f, kc_f, par)
        if free_min(th_est, eto_f, pr_f, kc_f, par, corr) >= par["theta_ref"]:
            return np.zeros(N)  # atajo: sin deficit previsto no hace falta resolver
    warm = None if prev is None else prev[cfg["replan_h"]:]
    u, _ = ga_plan(th_est, eto_f, pr_f, kc_f, par, hod_t, max(quota - used, 0.0), quota, cfg, rng, warm, cost_fn, corr)
    return u
