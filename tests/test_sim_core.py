import time

import numpy as np
import pandas as pd
import pytest

from app.sim import crops, eto, kpi, mpc, soil
from app.sim.engine import make_params, simulate, step

PAR = make_params(0.30, 0.13, 0.40, 0.7)


def clim(days=30, rain=None, eto_peak=0.45, seed=0):
    ts = pd.date_range("2025-01-01", periods=days * 24, freq="h")
    h = ts.hour.to_numpy()
    e = np.clip(eto_peak * np.sin((h - 6) / 12 * np.pi), 0, None) + 0.02
    pr = np.zeros(len(ts)) if rain is None else rain
    return {"ts": ts, "eto": e, "pr": pr}


# ---------- cultivos y suelo ----------
def test_kc_curve_follows_fao56_stages():
    k = crops.kc_series("tomate", crops.season_days("tomate") * 24)
    assert k[0] == pytest.approx(0.60) and k[30 * 24] == pytest.approx(0.60)  # etapa inicial constante
    assert k[(30 + 40) * 24] == pytest.approx(1.15) and k[(30 + 40 + 20) * 24] == pytest.approx(1.15)  # etapa media
    assert 0.6 < k[50 * 24] < 1.15 and k[-1] == pytest.approx(0.80, abs=0.02)  # desarrollo lineal; final ~0.8


def test_saxton_rawls_orders_soils_and_validates():
    sand, loam, clay = soil.saxton_rawls(85, 5), soil.saxton_rawls(40, 20), soil.saxton_rawls(15, 55)
    assert sand["theta_fc"] < loam["theta_fc"] < clay["theta_fc"] and sand["theta_pmp"] < loam["theta_pmp"] < clay["theta_pmp"]
    for s in (sand, loam, clay):
        assert 0.03 < s["theta_pmp"] < s["theta_fc"] < 0.55
    assert 0.24 < loam["theta_fc"] < 0.32 and 0.10 < loam["theta_pmp"] < 0.17  # franco: rangos tipicos
    with pytest.raises(ValueError):
        soil.saxton_rawls(70, 50)


def test_soilgrids_parser_applies_d_factor_and_handles_nulls():
    def layer(name, f, vals):
        return {"name": name, "unit_measure": {"d_factor": f}, "depths": [{"label": l, "values": {"mean": v}} for l, v in zip(["0-5cm", "5-15cm", "15-30cm", "30-60cm"], vals)]}
    js = {"properties": {"layers": [layer("sand", 10, [400, 400, 400, 400]), layer("clay", 10, [200, 200, 200, 200]), layer("silt", 10, [400] * 4), layer("bdod", 100, [140] * 4)]}}
    r = soil.parse_soilgrids(js)
    assert r["sand"] == 40.0 and r["clay"] == 20.0 and r["bdod"] == 1.4  # g/kg x10 -> %, cg/cm3 -> kg/dm3
    nul = {"properties": {"layers": [layer(n, 10, [None] * 4) for n in ("sand", "clay", "silt", "bdod")]}}
    with pytest.raises(ValueError, match="no tiene datos"):  # lo que devolvio SoilGrids en Ica (zona urbana)
        soil.parse_soilgrids(nul)


# ---------- evapotranspiracion ----------
def test_eto_daily_physical_behaviour():
    base = dict(tmax=32.0, tmin=20.0, tmean=26.0, rh_mean=55.0, u2=2.0, rs_mj=22.0, lat_deg=-14.0, doy=60)
    e = float(eto.eto_daily(**base))
    assert 3.0 < e < 8.0
    assert float(eto.eto_daily(**{**base, "rs_mj": 12.0})) < e  # menos radiacion -> menos ETo
    assert float(eto.eto_daily(**{**base, "rh_mean": 90.0})) < e  # aire humedo -> menos ETo
    assert float(eto.eto_daily(**{**base, "u2": 4.0})) > e  # mas viento -> mas ETo


def test_eto_hourly_conserves_daily_total_and_peaks_at_noon():
    ts = pd.date_range("2025-01-01", periods=48, freq="h")
    h = ts.hour.to_numpy()
    df = pd.DataFrame({"timestamp": ts, "T2M": 24 + 6 * np.sin((h - 9) / 24 * 2 * np.pi), "RH2M": 55.0, "WS2M": 2.0, "SWDOWN": np.clip(800 * np.sin((h - 6) / 12 * np.pi), 0, None)})
    e = eto.eto_hourly(df, -14.0)
    assert len(e) == 48 and (e >= 0).all()
    assert e[:24].argmax() in (11, 12, 13) and e[:24][3] < e[:24][12]
    assert e[:24].sum() == pytest.approx(e[24:].sum(), rel=0.05)
    df["ETO"] = 0.1
    assert eto.eto_hourly(df, -14.0).tolist() == [0.1] * 48  # si el dataset trae ETO horario se usa tal cual


# ---------- balance hidrico ----------
def test_step_conserves_water_and_respects_limits():
    th, dp, ks, etc, ro = step(0.20, 2.0, 0.3, 5.0, 1.0, PAR)
    assert th == pytest.approx(0.20 + (2.0 * 0.9 + 5.0 - etc) / 700) and dp == 0
    th, dp, *_ = step(0.299, 4.0, 0.0, 0.0, 1.0, PAR)  # riego que excede CC -> percolacion exacta
    assert th == pytest.approx(0.30) and dp == pytest.approx((0.299 + 3.6 / 700 - 0.30) * 700)
    th, dp, ks, etc, ro = step(0.13, 0.0, 0.5, 0.0, 1.0, PAR)  # en PMP: Ks = 0, no hay ETc, theta no baja
    assert ks == 0 and etc == 0 and th == pytest.approx(0.13)
    _, _, _, _, ro = step(0.2, 0.0, 0.0, 35.0, 1.0, PAR)
    assert ro == pytest.approx(15.0)  # lluvia > infiltracion -> escorrentia
    assert PAR["mad"] == pytest.approx(0.232)
    assert float(step(0.25, 0.0, 0.3, 0.0, 1.0, PAR)[2]) == 1.0  # sobre MAD: sin estres
    assert float(step(0.20, 0.0, 0.3, 0.0, 1.0, PAR)[2]) == pytest.approx((1 - 0.1 / 0.17) / 0.6)  # bajo MAD: Ks = (1-Dr)/(1-p)


@pytest.mark.parametrize("strategy", ["calendario", "umbral", "etc100", "mpc"])
def test_every_strategy_closes_balance_and_respects_quota(strategy):
    rain = np.zeros(30 * 24)
    rain[200:204] = [8, 15, 6, 2]  # un evento de lluvia
    c = clim(30, rain)
    kc = np.full(len(c["eto"]), 1.0)
    quota = 5.0
    rec = simulate(strategy, c, kc, PAR, quota, mpc=mpc.mpc_config("fast"), seed=1)
    k = kpi.kpis(rec, PAR, ky=1.05)
    assert abs(k["error_cierre_balance_mm"]) < 1e-6  # conservacion de agua
    daily = np.bincount(rec["day"], weights=rec["u"])
    assert daily.max() <= quota + 1e-9  # cuota diaria dura
    assert (rec["theta"] >= PAR["pmp"] - 1e-9).all() and (rec["theta"] <= PAR["cc"] + 1e-9).all()
    assert (rec["u"] <= PAR["imax"] + 1e-9).all() and 0 <= k["rendimiento_relativo"] <= 1 and k["provenance"] == "simulado"


def test_etc100_replaces_crop_use_and_quota_cut_causes_stress():
    c = clim(40)
    kc = np.full(len(c["eto"]), 1.1)
    full = kpi.kpis(simulate("etc100", c, kc, PAR, 8.0), PAR, 1.05)
    assert full["horas_estres_severo"] == 0 and full["rendimiento_relativo"] > 0.97
    assert full["riego_mm"] * PAR["eff"] == pytest.approx(full["etc_pot_mm"], rel=0.12)  # repone ~100 % de la ETc
    cut = kpi.kpis(simulate("etc100", c, kc, PAR, 2.0), PAR, 1.05)
    assert cut["riego_mm"] < full["riego_mm"] * 0.6 and cut["rendimiento_relativo"] < full["rendimiento_relativo"]


def test_savings_helper():
    assert kpi.savings({"riego_mm": 100.0}, {"riego_mm": 70.0}, key="riego_mm") == pytest.approx(30.0)
    assert kpi.savings({"riego_ajustado_mm": 100.0}, {"riego_ajustado_mm": 130.0}) == pytest.approx(-30.0)  # por defecto usa el riego AJUSTADO
    assert kpi.savings({"riego_mm": 0.0}, {"riego_mm": 5.0}, key="riego_mm") is None


def test_adjusted_irrigation_credits_final_storage_and_equals_what_the_system_consumed():
    """Riego ajustado = (ETa + DP - P_efectiva)/eficiencia: no castiga a la estrategia que termina el ciclo con el suelo mas humedo."""
    c = clim(40)
    kc = np.full(len(c["eto"]), 1.1)
    for name in ("umbral", "etc100", "calendario"):
        rec = simulate(name, c, kc, PAR, 8.0)
        k = kpi.kpis(rec, PAR, 1.05)
        assert k["riego_ajustado_mm"] == pytest.approx((k["eta_mm"] + k["percolacion_mm"] - float(rec["pe"].sum())) / PAR["eff"], abs=1e-6), name
        assert k["riego_ajustado_mm"] == pytest.approx(k["riego_mm"] - k["delta_almacenamiento_mm"] / PAR["eff"], abs=1e-6)
    wet = kpi.kpis(simulate("etc100", c, kc, PAR, 8.0), PAR, 1.05)  # un solo dato: misma ETa, mas almacenamiento final -> riego bruto mayor, ajustado igual
    assert wet["riego_mm"] >= wet["riego_ajustado_mm"] or wet["delta_almacenamiento_mm"] <= 0


def test_actuator_delay_shifts_delivery_and_still_closes_balance():
    c = clim(20)
    kc = np.full(len(c["eto"]), 1.1)
    rec = simulate("etc100", c, kc, PAR, 8.0, delay_h=6)
    assert (rec["u"][:6] == 0).all() and np.allclose(rec["u"][6:], rec["u_dec"][:-6])  # el agua decidida llega 6 h despues
    assert abs(kpi.kpis(rec, PAR, 1.05)["error_cierre_balance_mm"]) < 1e-6
    assert np.bincount(rec["day"], weights=rec["u_dec"]).max() <= 8.0 + 1e-9  # la cuota se aplica al decidir


def test_threshold_controller_sees_the_same_sensor_noise_as_the_mpc():
    c = clim(40)
    kc = np.full(len(c["eto"]), 1.1)
    clean = simulate("umbral", c, kc, PAR, 8.0, sensor_noise=0.0)
    noisy = simulate("umbral", c, kc, PAR, 8.0, sensor_noise=0.03, seed=1)
    assert not np.allclose(clean["u"], noisy["u"])  # el umbral ya no lee la humedad perfecta
    assert np.allclose(noisy["u"], simulate("umbral", c, kc, PAR, 8.0, sensor_noise=0.03, seed=1)["u"])  # y es reproducible con la misma semilla
    assert abs(kpi.kpis(noisy, PAR, 1.05)["error_cierre_balance_mm"]) < 1e-6


# ---------- MPC / algoritmo genetico ----------
def test_repair_enforces_daily_quota_in_both_segments():
    u = np.full((3, 24), 3.0)
    r = mpc.repair(u.copy(), hod0=20, q_today=6.0, q_full=10.0)  # quedan 4 h del dia actual y 20 del siguiente
    assert r[:, :4].sum(1) == pytest.approx([6.0] * 3) and r[:, 4:].sum(1) == pytest.approx([10.0] * 3)
    assert mpc.repair(np.full((1, 24), 3.0), 0, 0.0, 5.0)[:, :].sum() <= 5.0 + 1e-9  # hod0 = 0: tramo 1 = dia completo con cuota 0


def test_ga_beats_zero_plan_and_is_deterministic():
    par = {**PAR, "theta0": 0.21}
    N = 24
    eto_f, pr_f, kc_f = np.full(N, 0.35), np.zeros(N), np.full(N, 1.1)
    cfg = mpc.mpc_config("light")
    u1, J1 = mpc.ga_plan(0.21, eto_f, pr_f, kc_f, par, 0, 8.0, 8.0, cfg, np.random.default_rng(3))
    u2, J2 = mpc.ga_plan(0.21, eto_f, pr_f, kc_f, par, 0, 8.0, 8.0, cfg, np.random.default_rng(3))
    zero = mpc.rollout_cost(0.21, np.zeros((1, N)), eto_f, pr_f, kc_f, par, cfg["w"])[0]
    assert J1 < zero and J1 == J2 and np.allclose(u1, u2)  # mejora el plan sin riego y es reproducible con la misma semilla
    assert u1.sum() <= 8.0 + 1e-9 and ((u1 == 0) | (u1 >= 0)).all() and u1.max() <= par["imax"] + 1e-9


def test_mpc_shortcut_skips_optimisation_when_no_deficit():
    par = {**PAR}
    N = 24
    u = mpc.mpc_plan(par["cc"], 0, 0, 0.0, 5.0, np.full(48, 0.01), np.zeros(48), np.full(48, 1.0), par, mpc.mpc_config("light"), np.random.default_rng(0), None, 0)
    assert u.sum() == 0 and len(u) == N


def test_light_mpc_scenario_runs_within_time_budget():
    c = clim(60)
    kc = np.full(len(c["eto"]), 1.1)
    t0 = time.time()
    rec = simulate("mpc", c, kc, PAR, 6.0, mpc=mpc.mpc_config("light"), seed=2)
    assert time.time() - t0 < 20  # 60 dias; un ciclo completo debe quedar bajo ~30 s en modo ligero
    assert kpi.kpis(rec, PAR, 1.05)["rendimiento_relativo"] > 0.9
