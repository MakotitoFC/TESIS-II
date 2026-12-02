import json

import numpy as np
import pytest

for m in ("pandas", "sklearn", "xgboost", "optuna"):
    pytest.importorskip(m)

import optuna
from fastapi.testclient import TestClient

from app.core.config import get_config
from app.core.db import connect, init_db
from app.main import app
from app.ml import space as sp
from app.ml import train, tune
from app.services import ingest
from app.services.synth import make_synthetic


# ---------- espacios (sin entrenar) ----------
def test_validate_space_enforces_hard_caps_and_types():
    ok = sp.validate_space("rf", {"n_estimators": {"type": "int", "low": 20, "high": 80}})
    assert ok["n_estimators"] == {"type": "int", "low": 20, "high": 80} and "max_depth" in ok  # lo omitido usa el valor por defecto
    bad = [("rf", {"n_estimators": {"type": "int", "low": 20, "high": 5000}}, "limites"),  # protege la RAM
           ("rf", {"n_estimators": {"type": "int", "low": 90, "high": 20}}, "low <= high"),
           ("xgb", {"learning_rate": {"type": "float", "low": 0.0, "high": 0.1, "log": True}}, "limites"),
           ("xgb", {"reg_lambda": {"type": "float", "low": -1.0, "high": 5.0}}, "limites"),
           ("rf", {"secret_param": {"type": "int", "low": 1, "high": 2}}, "no permitido"),
           ("lstm", {"hidden": {"type": "cat", "choices": [32, 4096]}}, "opciones permitidas"),
           ("rf", {"max_depth": {"type": "float", "low": 3.0, "high": 9.0}}, "no corresponde"),
           ("nada", {}, "modelo desconocido")]
    for model, s, msg in bad:
        with pytest.raises(ValueError, match=msg):
            sp.validate_space(model, s)


def test_suggest_respects_ranges_and_default_matches_phase2():
    space = sp.default_space("xgb", quick=True)
    for seed in range(5):
        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=seed))
        p = sp.suggest_from_space(study.ask(), space)
        assert 60 <= p["n_estimators"] <= 120 and 0.02 <= p["learning_rate"] <= 0.2 and 3 <= p["max_depth"] <= 8
    assert sp.default_space("rf", True)["n_estimators"] == {"type": "int", "low": 30, "high": 60}
    assert sp.default_space("rf", False)["n_estimators"] == {"type": "int", "low": 100, "high": 200}


def test_narrow_stays_inside_original_and_contains_best():
    space = sp.default_space("xgb", False)
    best = {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 6, "subsample": 0.9, "colsample_bytree": 0.7, "reg_lambda": 1.0}
    n = sp.narrow(space, best)
    for k, s in n.items():
        o = space[k]
        assert o["low"] <= s["low"] <= best[k] <= s["high"] <= o["high"], k
    assert (n["n_estimators"]["high"] - n["n_estimators"]["low"]) < (space["n_estimators"]["high"] - space["n_estimators"]["low"])
    assert sp.validate_space("xgb", n)  # el espacio estrechado sigue siendo valido
    assert sp.narrow({"max_features": {"type": "cat", "choices": ["sqrt", 0.5]}}, {"max_features": "sqrt"})["max_features"]["choices"] == ["sqrt", 0.5]


def test_pareto_front():
    pts = [(1.0, 5.0), (2.0, 3.0), (3.0, 4.0), (4.0, 1.0), (2.0, 3.0)]
    assert sorted(sp.pareto_front(pts)) == [0, 1, 3, 4]  # (3,4) esta dominado por (2,3)


# ---------- estudio completo ----------
@pytest.fixture(scope="module")
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("tune")
    cfg = get_config()
    old = dict(cfg["paths"])
    cfg["paths"].update({"db": str(tmp / "t.sqlite"), "data_processed": str(tmp / "proc"), "runs": str(tmp)})
    init_db()
    clean, log = ingest.clean_and_standardize(make_synthetic(n_days=240, stations=2))
    ds_id = ingest.save_dataset(clean, "demo", "test", "n/a", log, provenance="simulado")
    yield ds_id, tmp, dict(cfg["paths"])
    cfg["paths"].update(old)


def run_tune(env, tid, **kw):
    ds_id, tmp, paths = env
    out = tmp / f"tune_{tid}"
    out.mkdir()
    c = {"tune_id": tid, "out_dir": str(out), "dataset_id": ds_id, "model": "rf", "depth": "sm_10", "quick": True, "trials": 3, "timeout_s": 600,
         "sampler": "tpe", "pruner": "median", "metric": "rmse_24", "seed": 42, "stride": 4, "space": None, "paths": paths, **kw}
    (out / "cfg.json").write_text(json.dumps(c))
    tune.main(str(out / "cfg.json"))
    return json.loads((out / "results.json").read_text("utf-8")), out


def test_study_uses_only_inner_cv_and_persists(env):
    r, out = run_tune(env, "ua1")
    assert r["status"] == "done" and r["provenance"] == "simulado" and len(r["trials"]) == 3
    assert r["n_inner_folds"] >= 2  # no se puede saltar la CV interna
    assert all(len(t["folds"]) == r["n_inner_folds"] for t in r["trials"] if t["state"] == "COMPLETE")
    # nunca toca validacion ni prueba: los pliegues internos terminan antes del fin del desarrollo
    assert max(hi for _, hi in r["inner_fold_val_ranges_h"]) <= r["dev_end_h"] and r["max_origin_h"] + 72 <= r["dev_end_h"] + 1e-6
    h = [x for x in r["history_best"] if x is not None]
    assert h == sorted(h, reverse=True)  # el mejor valor nunca empeora
    assert r["best"] and r["narrowed_space"] and r["notes"]
    assert r["importance"] is None or "poco fiable" in r["importance_note"]  # con < 20 ensayos fANOVA se avisa como orientativo
    ds_id, tmp, _ = env
    con = connect()
    assert con.execute("SELECT COUNT(*) FROM trials WHERE run_id='ua1' AND outer_fold=-1").fetchone()[0] == 3
    assert con.execute("SELECT status FROM runs WHERE id='ua1'").fetchone()[0] == "done"
    con.close()


def test_other_sampler_pruner_metric_and_custom_space(env):
    r, _ = run_tune(env, "ua2", sampler="random", pruner="hyperband", metric="rmse_mean",
                    space={"n_estimators": {"type": "int", "low": 20, "high": 30}, "max_depth": {"type": "int", "low": 4, "high": 6}})
    assert r["sampler"] == "random" and r["pruner"] == "hyperband" and r["objective_h"] == "media de horizontes"
    for t in r["trials"]:
        assert 20 <= t["params"]["n_estimators"] <= 30 and 4 <= t["params"]["max_depth"] <= 6


def test_timeout_stops_and_keeps_done_trials(env):
    r, _ = run_tune(env, "ua3", trials=50, timeout_s=1)
    assert r["status"] == "stopped" and r["stopped_by"] == "timeout" and 1 <= len(r["trials"]) < 50


def test_applied_space_feeds_phase2_inside_each_fold(env):
    """El espacio afinado NO fija valores: la Fase 2 sigue afinando dentro de cada pliegue, dentro del rango estrechado."""
    ds_id, tmp, paths = env
    narrowed = {"n_estimators": {"type": "int", "low": 25, "high": 27}}
    rd = tmp / "tr_space"
    rd.mkdir()
    (rd / "cfg.json").write_text(json.dumps({"run_id": "trspace", "run_dir": str(rd), "dataset_id": ds_id, "model": "rf", "depth": "sm_10", "quick": True,
                                             "trials": 2, "stride": 4, "space": narrowed, "paths": paths}))
    train.main(str(rd / "cfg.json"))
    res = json.loads((rd / "results.json").read_text("utf-8"))
    assert res["outer_folds_effective"] >= 1
    for f in res["folds"]:
        if f["inner_folds"]:
            assert 25 <= f["params"]["n_estimators"] <= 27
    bad = rd.parent / "tr_bad"
    bad.mkdir()
    (bad / "cfg.json").write_text(json.dumps({"run_id": "trbad", "run_dir": str(bad), "dataset_id": ds_id, "model": "rf", "depth": "sm_10", "quick": True,
                                              "trials": 1, "stride": 4, "space": {"n_estimators": {"type": "int", "low": 10, "high": 99999}}, "paths": paths}))
    with pytest.raises(SystemExit):  # un espacio fuera de limites se rechaza tambien en la Fase 2
        train.main(str(bad / "cfg.json"))


def test_api_validation_and_defaults():
    with TestClient(app) as c:
        d = c.get("/tune/space", params={"model": "xgb", "quick": "false"}).json()
        assert d["space"]["n_estimators"]["high"] == 600 and d["caps"]["n_estimators"] == [10, 800]
        base = {"dataset_id": 1, "model": "rf"}
        assert c.post("/tune/start", json={**base, "space": {"n_estimators": {"type": "int", "low": 1, "high": 99999}}}).status_code == 422
        assert c.post("/tune/start", json={**base, "trials": 500}).status_code == 422  # tope de ensayos
        assert c.post("/tune/start", json={**base, "sampler": "cmaes"}).status_code == 422  # CMA-ES no disponible
        assert c.post("/tune/runs/zz9/apply").status_code == 404
        assert c.post("/train/start", json={"dataset_id": 1, "model": "rf", "tune_id": "nope"}).status_code in (404, 422)
