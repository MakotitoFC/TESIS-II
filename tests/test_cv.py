import numpy as np
import pytest

pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from app.ml.cv import dev_idx, metrics, mean_sd_ci, partition, val_idx, wf_folds
from app.ml.features import prepare
from app.services import ingest
from app.services.synth import make_synthetic


def test_metrics_known_values():
    m = metrics([1, 2, 3, 4], [1, 2, 3, 4])
    assert m["rmse"] == 0 and m["r2"] == 1 and m["pbias"] == 0
    m = metrics([10, 10], [9, 9])
    assert m["pbias"] == pytest.approx(-10.0) and m["rmse"] == pytest.approx(1.0)  # negativo = subestima


def test_ci95_uses_t_not_normal():
    r = mean_sd_ci([1, 2, 3, 4, 5])
    assert r["mean"] == 3 and r["n"] == 5
    assert r["ci95"] == pytest.approx(2.776 * np.std([1, 2, 3, 4, 5], ddof=1) / np.sqrt(5))


def test_partition_gaps():
    p = partition(1000, 0.70, 0.15, 240)
    assert p["val_start"] - p["dev_end"] == 240 and p["test_start"] - p["val_end"] == 240


def test_walk_forward_no_overlap_and_gap():
    ot = np.arange(0, 4000, dtype=float)
    folds, skipped = wf_folds(ot, np.arange(len(ot)), 0, 4000, 6, gap_h=240)
    assert folds
    for f in folds:
        tr, va = ot[f["train"]], ot[f["val"]]
        assert tr.max() + 72 < va.min() - 167  # objetivos de train no tocan ventanas de val
        assert va.min() - tr.max() >= 240
        assert not set(f["train"]) & set(f["val"])
    # expansivo: cada fold entrena con mas datos
    sizes = [len(f["train"]) for f in folds]
    assert sizes == sorted(sizes)


def test_features_no_leakage_and_alignment():
    clean, _ = ingest.clean_and_standardize(make_synthetic(n_days=60, stations=1))
    prep = prepare(clean, "sm_10", [1, 24, 72], window_h=168, stride=5)
    assert prep.X.shape[0] == prep.Y.shape[0] == len(prep.ot) and prep.X.shape[1] == len(prep.feat_names)
    s = prep.seq[0]
    yi = prep.y_col_idx
    for r in (0, len(prep.ot) // 2, len(prep.ot) - 1):
        p = prep.pos[r]
        assert p >= 167  # ventana completa
        # el objetivo a h horas es exactamente la humedad en pos+h (sin desfase)
        assert prep.Y[r, 23] == pytest.approx(clean.sort_values("timestamp")["sm_10"].to_numpy()[p + 24], rel=1e-5)
        # la ultima entrada de la ventana es el instante t, nunca el futuro
        assert s[p, yi] == pytest.approx(prep.X[r, prep.feat_names.index("y_lag0")], rel=1e-5)
    part = partition(prep.total_h, 0.70, 0.15, 240)
    d, v = dev_idx(prep.ot, part), val_idx(prep.ot, part)
    assert len(d) and prep.ot[d].max() + 72 <= part["dev_end"]
    if len(v):
        assert prep.ot[v].min() - prep.ot[d].max() >= 240 - 1e-6
