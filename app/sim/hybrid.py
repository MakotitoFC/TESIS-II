"""Hibridos IA + optimizacion dentro del simulador (modelos entrenados con trayectorias SIMULADAS).

Por que no se reutilizan los pronosticadores de la Fase 2: predicen la humedad a 10/30/60 cm sin recibir el riego como entrada,
asi que no pueden responder 'que pasa si riego X mm'. Estos modelos si ven el riego:
- Corrector LSTM-Attention: aprende el ERROR del modelo FAO-56 del MPC a 24 h (ventana de 48 h pasadas + 24 h de pronostico) y lo corrige.
- Sustituto XGBoost: aprende la respuesta de la humedad (checkpoints a 3/6/12/18/24 h), la percolacion y el deficit ante un plan de riego,
  entrenado con planes aleatorios sobre la fisica; el AG lo optimiza en lugar del modelo fisico.
En este mundo simulado la ventaja del LSTM solo puede venir de corregir el desajuste que se inyecta al MPC fisico (sesgo de Kc, lluvia, ruido).
"""
import time

import numpy as np

from .engine import simulate, step

HIST, FUT, NF = 48, 24, 6
CHECK = (3, 6, 12, 18, 24)
BLOCKS = ((0, 3), (3, 6), (6, 12), (12, 18), (18, 24))
PRESETS = {"fast": {"n_traj": 6, "step": 12, "epochs": 4, "sur_n": 4000, "sur_trees": 60},
           "light": {"n_traj": 16, "step": 6, "epochs": 15, "sur_n": 12000, "sur_trees": 120},
           "paper": {"n_traj": 30, "step": 4, "epochs": 30, "sur_n": 30000, "sur_trees": 250}}


def _blocks(a):
    return np.stack([a[:, i:j].sum(1) for i, j in BLOCKS], 1)


def sur_features(th0, hod, etc_f, pr_f, u):
    ang = 2 * np.pi * np.asarray(hod, float) / 24
    return np.column_stack([th0, np.sin(ang), np.cos(ang), _blocks(etc_f), _blocks(pr_f), _blocks(u), u.sum(1), (u > 0).sum(1), etc_f.sum(1)])


# ======================= sustituto XGBoost =======================
def surrogate_dataset(eto, pr, kc, hod, par, qbase, mc, n, rng):
    """Planes de riego aleatorios sobre la FISICA con la planta verdadera; las variables ven el pronostico sesgado/ruidoso del MPC."""
    T = len(eto)
    t = rng.integers(0, T - FUT, n)
    idx = t[:, None] + np.arange(FUT)
    eto_w = eto[idx] * rng.uniform(0.7, 1.4, n)[:, None]
    pr_w = pr[idx] * rng.uniform(0.0, 2.0, n)[:, None]
    kc_w = kc[idx]
    th0 = rng.uniform(par["pmp"] + 0.25 * (par["mad"] - par["pmp"]), par["cc"], n)
    u = (rng.random((n, FUT)) < rng.uniform(0.02, 0.5, (n, 1))) * rng.uniform(par["imin"], par["imax"], (n, FUT))
    u *= np.minimum(1.0, rng.uniform(0.3, 1.6, n) * qbase / np.maximum(u.sum(1), 1e-9))[:, None]
    th, Y, dps, defi = th0.copy(), np.zeros((n, 7)), np.zeros(n), np.zeros(n)
    for k in range(FUT):
        th, dp, _, _, _ = step(th, u[:, k], eto_w[:, k], pr_w[:, k], kc_w[:, k], par)
        if (k + 1) in CHECK:
            Y[:, CHECK.index(k + 1)] = th
        dps += dp
        defi += (np.maximum(0.0, par["theta_ref"] - th) * 1000 * par["zr"]) ** 2
    Y[:, 5], Y[:, 6] = dps, defi
    f_eto = eto_w * np.exp(rng.normal(0, mc["eto_noise"], (n, 1)))
    X = sur_features(th0, np.asarray(hod)[t], kc_w * (1 + mc["kc_bias"]) * f_eto, pr_w * mc["rain_skill"], u)
    return X, Y


def _tf(Y):
    """Percolacion y deficit tienen colas muy largas (hasta 1e5): se entrenan en escala log1p para resolver bien los valores pequenos."""
    Z = Y.copy()
    Z[:, 5:] = np.log1p(np.maximum(Z[:, 5:], 0))
    return Z


def _inv(Z):
    Y = Z.copy()
    Y[:, 5:] = np.maximum(np.expm1(Y[:, 5:]), 0)
    return Y


class Surrogate:
    def __init__(self, model, info):
        self.model, self.info = model, info

    def _pred(self, th0, hod, etc_f, pr_f, U):
        P = len(U)
        X = sur_features(np.full(P, th0), np.full(P, hod), np.tile(etc_f, (P, 1)), np.tile(pr_f, (P, 1)), U)
        return _inv(self.model.predict(X).reshape(P, -1))

    def cost_fn(self, th0, hod, eto_f, pr_f, kc_f, w):
        etc_f = kc_f * eto_f

        def fn(U):
            Y = self._pred(th0, hod, etc_f, pr_f, U)
            return w["q"] * np.maximum(Y[:, 6], 0) + w["dp"] * np.maximum(Y[:, 5], 0) + w["water"] * U.sum(1) + w["r"] * (np.diff(U, axis=1) ** 2).sum(1)
        return fn

    def no_deficit(self, th0, hod, eto_f, pr_f, kc_f, par):
        Y = self._pred(th0, hod, kc_f * eto_f, pr_f, np.zeros((1, FUT)))
        return bool(Y[0, 6] < 1.0 and Y[0, 4] >= par["theta_ref"])


def train_surrogate(eto, pr, kc, hod, par, qbase, mc, n=12000, trees=120, seed=0, n_jobs=2):
    from xgboost import XGBRegressor

    t0, rng = time.time(), np.random.default_rng(seed)
    X, Y = surrogate_dataset(eto, pr, kc, hod, par, qbase, mc, n, rng)
    cut = int(0.85 * n)
    m = XGBRegressor(n_estimators=trees, max_depth=6, learning_rate=0.1, subsample=0.9, tree_method="hist", n_jobs=n_jobs, random_state=seed)
    m.fit(X[:cut], _tf(Y[:cut]))
    P, V = _inv(m.predict(X[cut:])), Y[cut:]
    r2 = [float(1 - ((V[:, j] - P[:, j]) ** 2).sum() / max(((V[:, j] - V[:, j].mean()) ** 2).sum(), 1e-12)) for j in range(7)]
    names = [f"theta_{h}h" for h in CHECK] + ["percolacion", "deficit"]
    return Surrogate(m, {"n_samples": n, "n_val": n - cut, "trees": trees, "r2_validacion": dict(zip(names, r2)), "segundos": round(time.time() - t0, 1)})


# ======================= corrector LSTM-Attention =======================
def make_trajs(eto, pr, kc, ts, par, qbase, n_traj, rng):
    """Trayectorias de la planta con politicas convencionales y variantes del clima del sitio (escala y desfase en dias completos)."""
    out = []
    for _ in range(n_traj):
        shift = 24 * int(rng.integers(0, max(len(eto) // 24, 1)))
        e2, p2 = np.roll(eto, shift) * rng.uniform(0.7, 1.4), np.roll(pr, shift) * rng.uniform(0.0, 2.0)
        rec = simulate(str(rng.choice(["calendario", "umbral", "etc100"])), {"ts": ts, "eto": e2, "pr": p2}, kc, par, qbase * rng.uniform(0.4, 1.2),
                       cal_factor=float(rng.uniform(0.8, 1.6)), seed=int(rng.integers(1_000_000)))
        out.append({"theta0": par["theta0"], "theta": rec["theta"], "u": rec["u"], "eto": e2, "pr": p2, "kc": kc})
    return out


def residual_samples(trajs, par, mc, every):
    """Secuencia (48 h pasadas + 24 h de pronostico) -> residuo a 24 h = humedad real - humedad del modelo fisico sesgado (con el riego aplicado)."""
    X, Y, G = [], [], []
    for gi, tr in enumerate(trajs):
        n = len(tr["eto"])
        th_pre = np.r_[tr["theta0"], tr["theta"][:-1]]
        ts = np.arange(HIST, n - FUT, every)
        th, R = th_pre[ts].copy(), np.zeros((len(ts), FUT))
        for k in range(FUT):
            th, *_ = step(th, tr["u"][ts + k], tr["eto"][ts + k], tr["pr"][ts + k] * mc["rain_skill"], tr["kc"][ts + k] * (1 + mc["kc_bias"]), par)
            R[:, k] = tr["theta"][ts + k] - th
        idx = ts[:, None] + np.arange(-HIST, FUT)
        past = idx < ts[:, None]
        x = np.zeros((len(ts), HIST + FUT, NF), np.float32)
        x[..., 0] = np.where(past, (th_pre[idx] - par["pmp"]) / (par["cc"] - par["pmp"]), 0.0)
        x[..., 1] = np.where(past, tr["u"][idx] / par["imax"], 0.0)
        x[..., 2] = tr["eto"][idx] / 0.5
        x[..., 3] = np.where(past, tr["pr"][idx], tr["pr"][idx] * mc["rain_skill"]) / 10
        x[..., 4] = np.where(past, tr["kc"][idx], tr["kc"][idx] * (1 + mc["kc_bias"]))
        x[..., 5] = ~past
        X.append(x), Y.append(R.astype(np.float32)), G.append(np.full(len(ts), gi))
    return np.concatenate(X), np.concatenate(Y), np.concatenate(G)


class Corrector:
    hist, fut = HIST, FUT

    def __init__(self, net, ys, info):
        self.net, self.ys, self.info = net, ys, info

    def correction(self, rec, t, eto, pr, kc, eto_f, pr_f, kc_f, par):
        import torch

        s = np.arange(t - HIST, t)
        th_pre = np.where(s == 0, par["theta0"], rec["theta"][np.maximum(s - 1, 0)])
        x = np.zeros((1, HIST + FUT, NF), np.float32)
        x[0, :HIST, 0] = (th_pre - par["pmp"]) / (par["cc"] - par["pmp"])
        x[0, :HIST, 1] = rec["u"][s] / par["imax"]
        x[0, :HIST, 2], x[0, :HIST, 3], x[0, :HIST, 4] = eto[s] / 0.5, pr[s] / 10, kc[s]
        x[0, HIST:, 2], x[0, HIST:, 3], x[0, HIST:, 4], x[0, HIST:, 5] = eto_f / 0.5, pr_f / 10, kc_f, 1.0
        with torch.no_grad():
            r, _ = self.net(torch.from_numpy(x))
        return r.numpy()[0] * self.ys


def train_corrector(trajs, par, mc, epochs, every, seed=0, threads=2):
    import copy

    import torch

    from ..ml import nn

    t0 = time.time()
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    X, Y, G = residual_samples(trajs, par, mc, every)
    tr = G < max(1, int(round(len(trajs) * 0.85)))
    va = ~tr
    ys = float(Y[tr].std()) + 1e-9
    net = nn._build("lstm_attn", NF, {"hidden": 32, "layers": 1, "dropout": 0.1}, n_out=FUT)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-5)
    Xt, Yt, Xv = torch.from_numpy(X[tr]), torch.from_numpy(Y[tr] / ys), torch.from_numpy(X[va])
    rng, best, best_state, bad = np.random.default_rng(seed), float("inf"), None, 0

    def val_rmse():
        net.eval()
        with torch.no_grad():
            p = np.concatenate([net(Xv[i:i + 512])[0].numpy() for i in range(0, len(Xv), 512)]) * ys
        return float(np.sqrt(np.mean((p - Y[va]) ** 2)))

    for ep in range(epochs):
        net.train()
        perm = rng.permutation(len(Xt))
        for i in range(0, len(perm), 64):
            ix = perm[i:i + 64]
            loss = torch.nn.functional.huber_loss(net(Xt[ix])[0], Yt[ix], delta=1.0)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        v = val_rmse()
        if v < best:
            best, best_state, bad = v, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= 4:
                break
    net.load_state_dict(best_state)
    net.eval()
    zero = float(np.sqrt(np.mean(Y[va] ** 2)))
    return Corrector(net, ys, {"n_train": int(tr.sum()), "n_val": int(va.sum()), "n_trayectorias": len(trajs), "epocas": ep + 1, "rmse_sin_correccion": zero, "error_tipico_mm": zero * 1000 * par["zr"],
                               "rmse_con_lstm": best, "mejora_pct": 100 * (1 - best / zero) if zero > 0 else None, "segundos": round(time.time() - t0, 1)})
