import json

import numpy as np
import pytest

pytest.importorskip("pandas")
pytest.importorskip("sklearn")
pytest.importorskip("xgboost")
pytest.importorskip("optuna")
pytest.importorskip("torch")

from app.core.config import get_config
from app.core.db import connect, init_db
from app.ml import evaluate, train
from app.services import ingest
from app.services.synth import make_synthetic


def test_holm_and_dm_basics():
    assert evaluate.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    rng = np.random.default_rng(0)
    obs = rng.normal(size=400)
    good, bad = obs + rng.normal(0, 0.1, 400), obs + rng.normal(0, 1.0, 400)
    r = evaluate.dm_test(bad - obs, good - obs, h=1, stride=1)
    assert r["stat"] > 0 and r["p"] < 0.01  # el modelo 1 (malo) es peor, significativo
    same = evaluate.dm_test(good - obs, good - obs + 1e-12, h=1, stride=1)
    assert same["p"] is None or same["p"] > 0.05


def test_decision_stats():
    obs = np.array([1, 1, 0, 0, 1, 0], bool)
    pred = np.array([1, 0, 0, 1, 1, 0], bool)
    d = evaluate.decision_stats(obs, pred)
    assert (d["tp"], d["fp"], d["fn"], d["tn"]) == (2, 1, 1, 2)
    assert d["precision"] == pytest.approx(2 / 3) and d["recall"] == pytest.approx(2 / 3)


@pytest.fixture()
def trained(tmp_path):
    cfg = get_config()
    old = dict(cfg["paths"])
    cfg["paths"].update({"db": str(tmp_path / "t.sqlite"), "data_processed": str(tmp_path / "proc"), "runs": str(tmp_path)})
    init_db()
    clean, log = ingest.clean_and_standardize(make_synthetic(n_days=240, stations=2))
    ds_id = ingest.save_dataset(clean, "demo", "test", "n/a", log, provenance="simulado")
    ids = []
    for model, stride in (("rf", 4), ("xgb", 4), ("lstm_attn", 8)):
        rd = tmp_path / f"run_{model}"
        rd.mkdir()
        (rd / "cfg.json").write_text(json.dumps({"run_id": f"t{model}", "run_dir": str(rd), "dataset_id": ds_id, "model": model, "depth": "sm_10",
                                                 "quick": True, "trials": 1, "stride": stride, "paths": dict(cfg["paths"])}))
        train.main(str(rd / "cfg.json"))
        ids.append(rd)
    yield ds_id, tmp_path, ids
    cfg["paths"].update(old)


def test_evaluate_end_to_end(trained):
    ds_id, tmp, rds = trained
    # evaluate espera runs_dir/<run_id>/results.json: enlazar run_dir -> run_id
    for rd in rds:
        (tmp / f"t{rd.name[4:]}").mkdir(exist_ok=True)
        for fn in ("results.json", "model.joblib", "model.pt"):
            if (rd / fn).exists():
                (tmp / f"t{rd.name[4:]}" / fn).write_bytes((rd / fn).read_bytes())
    out = tmp / "eval_x"
    out.mkdir()
    (out / "cfg.json").write_text(json.dumps({"eval_id": "x", "out_dir": str(out), "runs_dir": str(tmp), "run_ids": ["trf", "txgb", "tlstm_attn"],
                                              "dataset_id": ds_id, "paths": dict(get_config()["paths"])}))
    evaluate.main(str(out / "cfg.json"))
    r = json.loads((out / "results.json").read_text("utf-8"))
    assert r["provenance"] == "simulado" and r["n_test"] >= 30
    assert set(r["models"]) == {"persistencia", "rf", "xgb", "lstm_attn"}
    for m in r["models"]:
        x = r["metrics"][m]["24"]
        assert x["rmse_ci95"][0] <= x["rmse"] <= x["rmse_ci95"][1] * 1.0001
    assert r["classification"]["by_horizon"]["24"]["models"]["rf"]["tp"] >= 0
    assert r["stats"]["dm"]["24"] and r["interpretation"]
    # la persistencia de 1 h debe ser un baseline fuerte (error bajo) y empeorar con el horizonte
    assert r["metrics"]["persistencia"]["1"]["rmse"] < r["metrics"]["persistencia"]["72"]["rmse"]
    con = connect()
    assert con.execute("SELECT COUNT(*) FROM metrics WHERE fold=-1 AND provenance='simulado'").fetchone()[0] > 0
    con.close()
