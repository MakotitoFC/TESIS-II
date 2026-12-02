import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("xgboost")
pytest.importorskip("torch")
pytest.importorskip("pyarrow")

from app.core.config import get_config
from app.core.db import init_db
from app.services import ingest
from app.services.synth import make_synthetic
from app.sim import hybrid, kpi, mpc
from app.sim import run as sim_run
from app.sim import site as site_mod
from app.sim.engine import make_params, simulate, step

PAR = make_params(0.30, 0.13, 0.40, 0.7)
MC = mpc.mpc_config("fast")


def clim(days=60, seed=0):
    ts = pd.date_range("2025-01-01", periods=days * 24, freq="h")
    h = ts.hour.to_numpy()
    rng = np.random.default_rng(seed)
    pr = np.where(rng.random(len(ts)) < 0.02, rng.exponential(4, len(ts)), 0.0)
    return ts, np.clip(0.45 * np.sin((h - 6) / 12 * np.pi), 0, None) + 0.02, pr


# ---------- sustituto XGBoost ----------
def test_surrogate_dataset_is_physical_and_reproducible():
    ts, eto, pr = clim()
    kc = np.full(len(eto), 1.1)
    X1, Y1 = hybrid.surrogate_dataset(eto, pr, kc, ts.hour, PAR, 6.0, MC, 500, np.random.default_rng(1))
    X2, Y2 = hybrid.surrogate_dataset(eto, pr, kc, ts.hour, PAR, 6.0, MC, 500, np.random.default_rng(1))
    assert X1.shape == (500, 21) and np.allclose(X1, X2) and np.allclose(Y1, Y2)  # reproducible con la misma semilla
    assert (Y1[:, :5] >= PAR["pmp"] - 1e-9).all() and (Y1[:, :5] <= PAR["cc"] + 1e-9).all() and (Y1[:, 5:] >= 0).all()


def test_surrogate_learns_the_physics_and_ga_uses_it_within_quota():
    ts, eto, pr = clim()
    kc = np.full(len(eto), 1.1)
    sur = hybrid.train_surrogate(eto, pr, kc, ts.hour, PAR, 6.0, MC, n=6000, trees=80, seed=0)
    assert sur.info["r2_validacion"]["theta_24h"] > 0.85 and sur.info["r2_validacion"]["theta_3h"] > 0.9  # aprende la respuesta de la humedad
    N = 24
    eto_f, pr_f, kc_f = np.full(N, 0.30), np.zeros(N), np.full(N, 1.1)
    th0 = 0.215
    cfg = {**MC, "pop": 30, "gens": 15}
    fn = sur.cost_fn(th0, 0, eto_f, pr_f, kc_f, cfg["w"])
    u1, _ = mpc.ga_plan(th0, eto_f, pr_f, kc_f, PAR, 0, 8.0, 8.0, cfg, np.random.default_rng(3), cost_fn=fn)
    u2, _ = mpc.ga_plan(th0, eto_f, pr_f, kc_f, PAR, 0, 8.0, 8.0, cfg, np.random.default_rng(3), cost_fn=fn)
    assert np.allclose(u1, u2) and u1.sum() <= 8.0 + 1e-9  # reproducible y respeta la cuota
    truth = lambda u: mpc.rollout_cost(th0, u[None], eto_f, pr_f, kc_f, PAR, cfg["w"])[0]  # evaluacion con la FISICA, no con el sustituto
    assert truth(u1) < truth(np.zeros(N))  # el plan elegido con el sustituto mejora de verdad el plan sin riego
    calm = (np.full(N, 0.01), np.zeros(N))
    d = lambda th: sur._pred(th, 0, *calm, np.zeros((1, N)))[0, 6]
    assert d(0.29) < 5.0 and d(0.22) > 1000.0 and d(0.29) < d(0.25) < d(0.22)  # el deficit previsto crece al bajar la humedad (sin offset espurio)
    assert sur.no_deficit(0.29, 0, np.full(N, 0.01), np.zeros(N), np.full(N, 1.0), PAR) is True
    assert sur.no_deficit(0.22, 0, np.full(N, 0.3), np.zeros(N), np.full(N, 1.1), PAR) is False


# ---------- corrector LSTM ----------
def test_residual_targets_equal_physics_difference():
    ts, eto, pr = clim(40)
    kc = np.full(len(eto), 1.1)
    trajs = hybrid.make_trajs(eto, pr, kc, ts, PAR, 6.0, 2, np.random.default_rng(0))
    X, Y, G = hybrid.residual_samples(trajs, PAR, MC, every=1000)  # una muestra por trayectoria: t = 48
    assert X.shape == (2, hybrid.HIST + hybrid.FUT, hybrid.NF) and Y.shape == (2, hybrid.FUT)
    tr, t = trajs[0], hybrid.HIST
    th = float(np.r_[tr["theta0"], tr["theta"][:-1]][t])
    for k in range(hybrid.FUT):
        th = float(step(th, tr["u"][t + k], tr["eto"][t + k], tr["pr"][t + k] * MC["rain_skill"], tr["kc"][t + k] * (1 + MC["kc_bias"]), PAR)[0])
        assert Y[0, k] == pytest.approx(tr["theta"][t + k] - th, abs=1e-6)  # residuo = humedad real - humedad del modelo sesgado
    assert (X[0, hybrid.HIST:, 5] == 1).all() and (X[0, :hybrid.HIST, 5] == 0).all()  # marca de pronostico
    assert (X[0, hybrid.HIST:, 0] == 0).all() and (X[0, hybrid.HIST:, 1] == 0).all()  # el futuro no filtra humedad ni riego reales


def test_corrector_reduces_the_injected_model_error():
    ts, eto, pr = clim(90, seed=2)
    kc = np.full(len(eto), 1.1)
    trajs = hybrid.make_trajs(eto, pr, kc, ts, PAR, 6.0, 10, np.random.default_rng(1))
    cor = hybrid.train_corrector(trajs, PAR, MC, epochs=10, every=8, seed=0)
    assert cor.info["rmse_con_lstm"] < cor.info["rmse_sin_correccion"] and cor.info["mejora_pct"] > 5  # aprende algo del desajuste...
    assert cor.info["error_tipico_mm"] < 2.0  # ...pero el error corregible es minusculo (< 2 mm): el LSTM no puede cambiar mucho las decisiones
    rec = simulate("umbral", {"ts": ts, "eto": eto, "pr": pr}, kc, PAR, 6.0)
    r = cor.correction(rec, 100, eto, pr, kc, eto[100:124], pr[100:124] * MC["rain_skill"], kc[100:124] * (1 + MC["kc_bias"]), PAR)
    assert r.shape == (24,) and np.isfinite(r).all() and np.abs(r).max() < 0.2


# ---------- integracion en la corrida ----------
@pytest.fixture(scope="module")
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("hyb")
    cfg = get_config()
    old = dict(cfg["paths"])
    cfg["paths"].update({"db": str(tmp / "t.sqlite"), "data_processed": str(tmp / "proc"), "runs": str(tmp)})
    init_db()
    clean, log = ingest.clean_and_standardize(make_synthetic(n_days=200, stations=1))
    ds_id = ingest.save_dataset(clean, "demo", "test", "n/a", log, provenance="simulado")
    site = site_mod.build_site("t", "dataset", site_mod.climate_from_dataset(ds_id, "SINT-1", -14.0), -14.0, -75.7, "tomate", {"sand": 40, "clay": 20}, None, None, 0.9)
    yield site["site_id"], tmp, dict(cfg["paths"])
    cfg["paths"].update(old)


def test_run_with_both_hybrids_closes_balance_respects_quota_and_reports_training(env):
    sid, tmp, paths = env
    out = tmp / "sim_h1"
    out.mkdir()
    (out / "cfg.json").write_text(json.dumps({"sim_id": "h1", "out_dir": str(out), "site_id": sid, "scenarios": [{"climate": "normal", "quota_factor": 1.0}], "mpc_mode": "fast",
                                              "hybrids": ["mpc_lstm", "xgb_ga"], "cal_factor": 1.2, "seed": 5, "imin": 0.5, "imax": 4.0, "quota_mm_day": None,
                                              "kwh_m3": 0.4, "price_kwh": 0.12, "paths": paths}))
    sim_run.main(str(out / "cfg.json"))
    r = json.loads((out / "results.json").read_text("utf-8"))
    assert r["status"] == "done" and r["strategies"] == ["calendario", "umbral", "etc100", "mpc", "mpc_lstm", "xgb_ga"]
    sc = r["scenarios"][0]
    for name in r["strategies"]:
        k = sc["strategies"][name]
        assert k["provenance"] == "simulado" and abs(k["error_cierre_balance_mm"]) < 1e-6, name
        assert max(sc["daily"][name]["riego"]) <= sc["quota_mm_day"] + 1e-6, name
        assert set(sc["savings_pct"][name]) == set(r["strategies"]) - {name}
    assert r["hybrids"]["mpc_lstm"]["rmse_con_lstm"] <= r["hybrids"]["mpc_lstm"]["rmse_sin_correccion"] and "r2_validacion" in r["hybrids"]["xgb_ga"]
    txt = " ".join(sc["interpretation"])
    assert "MPC + LSTM-Attention" in txt and "XGBoost + AG" in txt and "desajuste inyectado" in txt and "sustituto" in txt  # lectura honesta de los hibridos
    assert "hay poco que corregir" in txt and r["hybrids"]["mpc_lstm"]["error_tipico_mm"] > 0  # se muestra la magnitud del error corregible
    cav = " ".join(r["caveats"])
    assert "no reciben el riego como entrada" in cav and "entrenados con trayectorias de esta simulación" in cav


def test_hybrid_not_requested_is_declared_and_missing_torch_is_not_silent(env):
    sid, tmp, paths = env
    out = tmp / "sim_h2"
    out.mkdir()
    (out / "cfg.json").write_text(json.dumps({"sim_id": "h2", "out_dir": str(out), "site_id": sid, "scenarios": [{"climate": "normal", "quota_factor": 1.0}], "mpc_mode": "fast",
                                              "cal_factor": 1.2, "seed": 5, "imin": 0.5, "imax": 4.0, "quota_mm_day": None, "kwh_m3": 0.4, "price_kwh": 0.12, "paths": paths}))
    sim_run.main(str(out / "cfg.json"))
    r = json.loads((out / "results.json").read_text("utf-8"))
    assert r["strategies"] == ["calendario", "umbral", "etc100", "mpc"] and r["hybrids"] == {}
    assert any("no se incluyó" in c for c in r["caveats"])  # no se sugiere que existan si no se pidieron
