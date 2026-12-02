import json

import numpy as np
import pytest

pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

import pandas as pd
from fastapi.testclient import TestClient

from app.core.config import get_config
from app.core.db import connect, init_db
from app.main import app
from app.services import ingest
from app.services.synth import make_synthetic
from app.sim import run as sim_run
from app.sim import site as site_mod

OM = {"hourly": {"time": ["2024-03-01T00:00", "2024-03-01T01:00", "2024-03-01T02:00"], "et0_fao_evapotranspiration": [0.06, 0.04, 0.03],
                 "precipitation": [0.0, 0.0, 0.0], "temperature_2m": [24.3, 23.6, 23.1], "relative_humidity_2m": [65, 68, 69], "shortwave_radiation": [0.0, 0.0, 0.0]}}


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sim")
    cfg = get_config()
    old = dict(cfg["paths"])
    cfg["paths"].update({"db": str(tmp / "t.sqlite"), "data_processed": str(tmp / "proc"), "runs": str(tmp)})
    init_db()
    clean, log = ingest.clean_and_standardize(make_synthetic(n_days=200, stations=1))
    ds_id = ingest.save_dataset(clean, "demo", "test", "n/a", log, provenance="simulado")
    yield ds_id, tmp, dict(cfg["paths"])
    cfg["paths"].update(old)


def make_site(env, **kw):
    ds_id, _, _ = env
    cl = site_mod.climate_from_dataset(ds_id, "SINT-1", -14.0)
    args = dict(name="t", source="dataset", climate=cl, lat=-14.0, lon=-75.7, crop="tomate", soil_cfg={"sand": 40, "clay": 20}, p=None, zr=None, eff=0.9)
    args.update(kw)
    return site_mod.build_site(**args)


def test_parse_open_meteo_and_null_handling():
    df = site_mod.parse_open_meteo(OM)
    assert list(df.columns) == ["timestamp", "ETO", "PRECTOT", "T2M", "RH2M", "SWDOWN"] and len(df) == 3 and (df["ETO"] >= 0).all()
    bad = json.loads(json.dumps(OM))
    bad["hourly"]["et0_fao_evapotranspiration"] = [None, None, 0.03]
    with pytest.raises(ValueError, match="nulos"):
        site_mod.parse_open_meteo(bad)


def test_open_meteo_and_soilgrids_validate_before_any_network_call():
    with pytest.raises(ValueError, match="retraso"):  # ERA5-Land llega con ~5 dias de retraso
        site_mod.fetch_open_meteo(-14.0, -75.7, str(pd.Timestamp.today().date()), 10, "America/Lima")
    with pytest.raises(ValueError, match="zona horaria"):
        site_mod.fetch_open_meteo(-14.0, -75.7, "2024-01-01", 10, "../../etc")
    from app.sim import soil
    with pytest.raises(ValueError, match="coordenadas"):
        soil.fetch_soilgrids(120.0, 0.0)


def test_build_site_derives_taw_raw_and_labels_everything_simulated(env):
    s = make_site(env, p=0.5, zr=0.8)
    cc, pmp = s["soil"]["cc"], s["soil"]["pmp"]
    assert s["taw_mm"] == pytest.approx((cc - pmp) * 800, abs=0.1) and s["raw_mm"] == pytest.approx(0.5 * s["taw_mm"], abs=0.1)
    assert s["provenance"] == "simulado" and any("SIMULADOS" in n for n in s["notes"]) and s["hours"] == 140 * 24
    m = make_site(env, soil_cfg={"cc": 0.30, "pmp": 0.13})
    assert (m["soil"]["cc"], m["soil"]["pmp"]) == (0.30, 0.13) and m["soil"]["source"] == "manual"
    for bad in ({"soil_cfg": {"cc": 0.10, "pmp": 0.20}}, {"eff": 1.5}, {"zr": 9.0}, {"crop": "yuca"}):
        with pytest.raises(ValueError):
            make_site(env, **bad)


def test_climate_scenarios_change_only_what_they_say():
    e, p = np.full(1000, 0.2), np.full(1000, 1.0)
    e2, p2 = sim_run.apply_climate("ola_calor", e, p)
    assert (e2[500:740] == pytest.approx(0.2 * 1.28)) and (e2[:500] == 0.2).all() and (e2[740:] == 0.2).all() and (p2 == p).all()
    e3, p3 = sim_run.apply_climate("seco", e, p)
    assert e3[0] == pytest.approx(0.22) and p3[0] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        sim_run.apply_climate("marte", e, p)


def run_cfg(env, site_id, scenarios, **kw):
    _, tmp, paths = env
    out = tmp / f"sim_{kw.pop('sid', 'x1')}"
    out.mkdir(exist_ok=True)
    c = {"sim_id": out.name[4:], "out_dir": str(out), "site_id": site_id, "scenarios": scenarios, "mpc_mode": "fast", "cal_factor": 1.2, "seed": 7, "imin": 0.5, "imax": 4.0,
         "quota_mm_day": None, "kwh_m3": 0.4, "price_kwh": 0.12, "paths": paths, **kw}
    (out / "cfg.json").write_text(json.dumps(c))
    sim_run.main(str(out / "cfg.json"))
    return json.loads((out / "results.json").read_text("utf-8"))


def test_full_run_is_simulated_closes_balance_and_respects_quota(env):
    s = make_site(env)
    r = run_cfg(env, s["site_id"], [{"climate": "normal", "quota_factor": 1.0}, {"climate": "ola_calor", "quota_factor": 0.6}])
    assert r["status"] == "done" and r["provenance"] == "simulado" and len(r["scenarios"]) == 2
    assert any("SIMULADOS" in c for c in r["caveats"]) and any("LSTM" in c for c in r["caveats"]) and any("factor de sobre-riego" in c for c in r["caveats"])
    for sc in r["scenarios"]:
        assert set(sc["strategies"]) == {"calendario", "umbral", "etc100", "mpc"}
        for name, k in sc["strategies"].items():
            assert k["provenance"] == "simulado" and abs(k["error_cierre_balance_mm"]) < 1e-6, name  # conservacion de agua
            assert max(sc["daily"][name]["riego"]) <= sc["quota_mm_day"] + 1e-6, name  # cuota diaria dura
            assert 0 <= k["rendimiento_relativo"] <= 1
        assert sc["savings_pct"]["calendario"]["etc100"] is not None
        assert sc["strategies"]["calendario"]["riego_mm"] > sc["strategies"]["etc100"]["riego_mm"] * 0.95 or sc["quota_factor"] < 1  # el supuesto de sobre-riego se nota
    for sc in r["scenarios"]:  # la lectura honesta compara con la mejor referencia que no pierde rendimiento
        txt = " ".join(sc["interpretation"])
        st = sc["strategies"]
        kn, ref = sim_run._best_ref(st, st["mpc"])  # la comparacion usa el riego AJUSTADO por almacenamiento final y considera el rendimiento
        cat = sim_run.compare(ref, st["mpc"])[0]
        first = sc["interpretation"][0]
        assert sim_run.NAMES[kn] in first and "ajustados" in first and "rendimiento" in first
        assert {"equivalente": "equivalente", "mejor": "mejor:", "peor": "peor:", "compromiso": "compromiso, no ahorro"}[cat] in first
        assert "sobre-riego supuesto" in txt
    assert r["resumen_condiciones"]["n"] == 2 and sum(r["resumen_condiciones"]["conteo"].values()) == 2
    tight = r["scenarios"][1]["strategies"]
    assert tight["etc100"]["riego_mm"] <= r["scenarios"][1]["quota_mm_day"] * 140 + 1e-6
    con = connect()
    n = con.execute("SELECT COUNT(*) FROM metrics WHERE run_id=? AND provenance='simulado' AND name LIKE 'sim:%'", (r["sim_id"],)).fetchone()[0]
    assert n == 2 * 4 * 6 and con.execute("SELECT status FROM runs WHERE id=?", (r["sim_id"],)).fetchone()[0] == "done"
    con.close()


def mk(water, rend):
    return {"riego_mm": water, "riego_ajustado_mm": water, "rendimiento_relativo": rend, "productividad_agua": rend / water, "horas_estres_severo": 0, "delta_almacenamiento_mm": 0.0}


def test_compare_considers_water_and_yield():
    ref = mk(587, 0.951)
    assert sim_run.compare(ref, mk(564, 0.911))[0] == "compromiso"  # menos agua pero menos cosecha: el caso arido con cuota 60 %
    assert sim_run.compare(ref, mk(500, 0.955))[0] == "mejor"
    assert sim_run.compare(ref, mk(600, 0.950))[0] == "peor"
    assert sim_run.compare(ref, mk(587.5, 0.952))[0] == "equivalente"
    assert sim_run.compare(ref, mk(587, 0.990))[0] == "mejor"  # mismo agua, mas rendimiento
    assert sim_run.compare(ref, mk(650, 0.990))[0] == "compromiso"  # mas agua y mas rendimiento


def test_interpretation_flags_tradeoff_and_scarcity_by_yield_not_by_severe_stress_hours():
    st = {"calendario": mk(628, 0.977), "umbral": mk(537, 0.866), "etc100": mk(587, 0.951), "mpc": mk(564, 0.911)}  # valores del caso arido con cuota 60 %
    txt = " ".join(sim_run.interpret(st, 0.6, 1.2))
    assert "compromiso, no ahorro" in txt and "misma curva agua-rendimiento" in txt  # no se presenta como ahorro
    assert "SÍ fue restrictiva" in txt and "0.866" in txt  # aunque las horas de estres severo sean 0
    ok = {k: mk(w, 0.995) for k, w in (("calendario", 628), ("umbral", 537), ("etc100", 587), ("mpc", 564))}
    assert "no fue restrictiva" in " ".join(sim_run.interpret(ok, 0.6, 1.2))
    summ = sim_run.summarize([{"name": "a", "strategies": st}, {"name": "b", "strategies": ok}])
    assert summ["conteo"]["compromiso"] == 1 and summ["conteo"]["peor"] == 1 and summ["conteo"]["mejor"] == 0 and summ["n"] == 2  # el compromiso NO cuenta como ahorro; 564 mm vs umbral 537 mm es peor


def test_arid_climate_sensor_noise_and_delay_are_applied_to_every_strategy(env):
    e, p = np.full(1000, 0.2), np.full(1000, 1.0)
    assert (sim_run.apply_climate("arido", e, p)[1] == 0).all()  # clima arido: sin lluvia
    s = make_site(env)
    r = run_cfg(env, s["site_id"], [{"climate": "arido", "quota_factor": 1.0, "sensor_noise": 0.02, "delay_h": 6}], sid="c")
    sc = r["scenarios"][0]
    assert "Árido" in sc["name"] and "sensor ±0.02" in sc["name"] and "retardo 6 h" in sc["name"] and sc["delay_h"] == 6 and sc["sensor_noise"] == 0.02
    for name, k in sc["strategies"].items():
        assert abs(k["error_cierre_balance_mm"]) < 1e-6 and k["escorrentia_mm"] == 0, name  # sin lluvia no hay escorrentia; el balance cierra con retardo
        assert max(sc["daily"][name]["riego_decidido"]) <= sc["quota_mm_day"] + 1e-6, name  # cuota sobre lo decidido
        assert abs(sum(sc["daily"][name]["riego"]) - sum(sc["daily"][name]["riego_decidido"])) <= 4.0 * 6 + 1e-6  # lo entregado = decidido menos lo que sigue en transito
    assert sc["interpretation"] and sc["strategies"]["mpc"]["productividad_agua"] is not None


def test_calendar_assumption_drives_the_headline_saving_but_not_the_neutral_one(env):
    s = make_site(env)
    sc = [{"climate": "normal", "quota_factor": 1.0}]
    a = run_cfg(env, s["site_id"], sc, sid="a", cal_factor=1.0)["scenarios"][0]
    b = run_cfg(env, s["site_id"], sc, sid="b", cal_factor=1.4)["scenarios"][0]
    assert b["strategies"]["calendario"]["riego_mm"] > a["strategies"]["calendario"]["riego_mm"] * 1.2  # el supuesto cambia el calendario
    assert b["savings_pct"]["calendario"]["mpc"] > a["savings_pct"]["calendario"]["mpc"] + 10  # y con el, el 'ahorro' del MPC
    assert b["strategies"]["etc100"]["riego_mm"] == pytest.approx(a["strategies"]["etc100"]["riego_mm"])  # la referencia neutral no depende del supuesto


# ---------- API ----------
@pytest.fixture()
def client(env):
    with TestClient(app) as c:
        yield c


def test_api_validation_and_site_from_dataset(client, env):
    ds_id, _, _ = env
    assert set(client.get("/sim/crops").json()["crops"]) == {"tomate", "maiz", "papa", "pimiento"}
    base = {"name": "x", "lat": -14.0, "lon": -75.7, "crop": "tomate", "start": "2024-01-01"}
    assert client.post("/sim/site/open_meteo", json=base).status_code == 422  # sin suelo ni SoilGrids
    assert client.post("/sim/site/open_meteo", json={**base, "lat": 200}).status_code == 422
    assert client.post("/sim/site/open_meteo", json={**base, "crop": "yuca", "soil": {"sand": 40, "clay": 20}}).status_code == 422
    assert client.post("/sim/start", json={"site_id": "nope", "scenarios": [{"climate": "normal"}]}).status_code == 404
    assert client.post("/sim/start", json={"site_id": "nope", "scenarios": []}).status_code == 422
    assert client.post("/sim/start", json={"site_id": "nope", "scenarios": [{"climate": "marte"}]}).status_code == 422
    r = client.post("/sim/site/dataset", json={"name": "d", "lat": -14.0, "lon": -75.7, "crop": "papa", "dataset_id": ds_id, "station": "SINT-1", "soil": {"sand": 40, "clay": 20}})
    assert r.status_code == 200 and r.json()["provenance"] == "simulado" and r.json()["crop"] == "papa"
    assert client.post("/sim/site/dataset", json={"name": "d", "lat": -14.0, "lon": -75.7, "crop": "papa", "dataset_id": 999, "station": "SINT-1", "soil": {"sand": 40, "clay": 20}}).status_code == 404
    assert client.post("/sim/site/dataset", json={"name": "d", "lat": -14.0, "lon": -75.7, "crop": "papa", "dataset_id": ds_id, "station": "NOPE", "soil": {"sand": 40, "clay": 20}}).status_code == 422
    assert any(s["site_id"] == r.json()["site_id"] for s in client.get("/sim/sites").json())
    assert client.get("/sim/runs/zz9").status_code == 404 and client.get("/sim").status_code == 200
