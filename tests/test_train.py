import json

import pytest

pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("sklearn")
pytest.importorskip("xgboost")
pytest.importorskip("optuna")

from app.core.config import get_config
from app.core.db import connect, init_db
from app.ml import train
from app.services import ingest
from app.services.synth import make_synthetic


@pytest.fixture()
def ds(tmp_path):
    cfg = get_config()
    old = dict(cfg["paths"])
    cfg["paths"].update({"db": str(tmp_path / "t.sqlite"), "data_processed": str(tmp_path / "proc"), "runs": str(tmp_path)})
    init_db()
    clean, log = ingest.clean_and_standardize(make_synthetic(n_days=240, stations=2))
    ds_id = ingest.save_dataset(clean, "demo", "test", "n/a", log, provenance="simulado")
    yield ds_id, tmp_path
    cfg["paths"].update(old)


def run(ds, model, tmp, trials=1, stride=4):
    ds_id, _ = ds
    rd = tmp / f"run_{model}"
    rd.mkdir()
    cfgp = rd / "cfg.json"
    cfgp.write_text(json.dumps({"run_id": f"t{model}", "run_dir": str(rd), "dataset_id": ds_id, "model": model, "depth": "sm_10",
                                "quick": True, "trials": trials, "stride": stride,
                                "paths": dict(get_config()["paths"])}))
    train.main(str(cfgp))
    return json.loads((rd / "results.json").read_text("utf-8")), rd


@pytest.mark.parametrize("model", ["rf", "xgb"])
def test_trees_nested_cv(ds, model):
    res, rd = run(ds, model, ds[1])
    assert res["provenance"] == "simulado"  # la etiqueta viaja con los resultados
    assert 1 <= res["outer_folds_effective"] <= 5
    assert all(f["metrics"] for f in res["folds"])
    agg = res["aggregate"]
    assert set(agg) == {"1", "6", "12", "24", "48", "72"}
    assert agg["1"]["rmse"]["mean"] < agg["72"]["rmse"]["mean"] * 1.5  # error no mejora absurdamente con el horizonte
    assert (rd / "model.joblib").exists() and res["importance"]
    con = connect()
    n = con.execute("SELECT COUNT(*) FROM metrics WHERE run_id=? AND provenance='simulado'", (res["run_id"],)).fetchone()[0]
    assert n == len(res["folds"]) * 6 * 4
    assert con.execute("SELECT COUNT(*) FROM trials WHERE run_id=?", (res["run_id"],)).fetchone()[0] >= 1
    con.close()


def test_test_partition_never_used(ds):
    """Ningun origen de entrenamiento/validacion alcanza la zona de prueba."""
    from app.ml import cv
    from app.ml.features import prepare
    from app.services.ingest import load_dataset

    sysc = get_config()
    prep = prepare(load_dataset(ds[0]), "sm_10", [1, 24, 72], 168, stride=4)
    part = cv.partition(prep.total_h, 0.70, 0.15, 240)
    used = list(cv.dev_idx(prep.ot, part)) + list(cv.val_idx(prep.ot, part))
    assert max(prep.ot[used]) + 72 <= part["val_end"] < part["test_start"]


@pytest.mark.parametrize("model", ["lstm", "lstm_attn"])
def test_networks(ds, model):
    pytest.importorskip("torch")
    res, rd = run(ds, model, ds[1], stride=8)
    assert (rd / "model.pt").exists() and res["final_params"]["hidden"] in (32, 48, 64)
    assert res["curve"]
    if model == "lstm_attn":
        a = res["attention"]
        assert len(a) == 168 and abs(sum(a) - 1.0) < 1e-3  # pesos de atencion normalizados
