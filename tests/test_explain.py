import json

import numpy as np
import pytest

pytest.importorskip("pandas")
pytest.importorskip("sklearn")
pytest.importorskip("xgboost")
pytest.importorskip("optuna")
pytest.importorskip("torch")

from app.core.config import get_config
from app.core.db import init_db
from app.ml import explain, train
from app.services import ingest
from app.services.synth import make_synthetic


@pytest.fixture()
def runs(tmp_path):
    cfg = get_config()
    old = dict(cfg["paths"])
    cfg["paths"].update({"db": str(tmp_path / "t.sqlite"), "data_processed": str(tmp_path / "proc"), "runs": str(tmp_path)})
    init_db()
    clean, log = ingest.clean_and_standardize(make_synthetic(n_days=240, stations=2))
    ds_id = ingest.save_dataset(clean, "demo", "test", "n/a", log, provenance="simulado")
    for model, stride in (("rf", 4), ("lstm_attn", 8)):
        rd = tmp_path / f"t{model}"
        rd.mkdir()
        (rd / "cfg.json").write_text(json.dumps({"run_id": f"t{model}", "run_dir": str(rd), "dataset_id": ds_id, "model": model, "depth": "sm_10",
                                                 "quick": True, "trials": 1, "stride": stride, "paths": dict(cfg["paths"])}))
        train.main(str(rd / "cfg.json"))
    yield ds_id, tmp_path
    cfg["paths"].update(old)


def explain_run(ds_id, tmp, run_id):
    out = tmp / f"explain_{run_id}"
    out.mkdir()
    (out / "cfg.json").write_text(json.dumps({"explain_id": run_id, "out_dir": str(out), "runs_dir": str(tmp), "run_id": run_id,
                                              "dataset_id": ds_id, "paths": dict(get_config()["paths"])}))
    explain.main(str(out / "cfg.json"))
    return json.loads((out / "results.json").read_text("utf-8"))


def test_groups_cover_all_columns():
    from types import SimpleNamespace
    prep = SimpleNamespace(seq_cols=["sm_10", "sm_30", "T2M", "PRECTOT", "hsin", "hcos"], depth_col="sm_10",
                           feat_names=["y_lag0", "y_lag1", "sm_30_now", "sm_30_lag24", "PRECTOT_now", "P_sum24", "T2M_m24", "hsin", "dcos"])
    g = explain.groups_for(prep, False)
    assert sorted(i for v in g.values() for i in v) == list(range(9))
    assert g["sm_10"] == [0, 1] and set(g["PRECTOT"]) == {4, 5} and g["tiempo"] == [7, 8]
    assert explain.groups_for(prep, True)["tiempo"] == [4, 5]


def test_explain_tree_and_attention(runs):
    ds_id, tmp = runs
    r = explain_run(ds_id, tmp, "trf")
    assert r["provenance"] == "simulado" and r["importance"] and r["masks"]["obs"]
    names = [x["group"] for x in r["importance"]]
    assert "sm_10" in names and len(names) == len(set(names))
    d = r["deletion"]
    assert len(d["most_important_first"]) == len(d["least_important_first"]) == len(names)
    # ambas curvas terminan en el mismo punto (todas las variables reemplazadas por su media)
    assert d["most_important_first"][-1]["rmse"] == pytest.approx(d["least_important_first"][-1]["rmse"])
    assert r["agreement"] and -1 <= r["agreement"]["spearman"] <= 1
    assert r["attention"] is None and r["local"] and r["interpretation"]
    txt = " ".join(r["interpretation"])
    # el texto no puede afirmar fidelidad ni importancia si las diferencias son insignificantes
    base = r["base_rmse"]
    if r["importance"][0]["importance"] / base < 0.02:
        assert "AVISO" in txt
    gap = (np.mean([c["rmse"] for c in d["most_important_first"]]) - np.mean([c["rmse"] for c in d["least_important_first"]])) / base
    assert ("es coherente" in txt) == (gap > 0.05)

    a = explain_run(ds_id, tmp, "tlstm_attn")["attention"]
    assert len(a["mean"]) == 168 and abs(sum(a["mean"]) - 1.0) < 1e-3
    assert np.array(a["heat"]).shape == (24, 56) and 0 <= a["mass_last_24h"] <= 1
