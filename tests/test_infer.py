import json

import numpy as np
import pytest

for m in ("pandas", "sklearn", "xgboost", "optuna", "torch"):
    pytest.importorskip(m)

from app.core.config import get_config
from app.core.db import init_db
from app.ml import infer_prep, train
from app.services import infer, ingest
from app.services.synth import make_synthetic


# ---------- reglas puras ----------
def test_stress_index_fao56():
    assert infer.stress_index(0.32, 0.32, 0.12, 0.55) == (0.0, 1.0)  # a capacidad de campo
    dr, ks = infer.stress_index(0.12, 0.32, 0.12, 0.55)  # punto de marchitez
    assert dr == 1.0 and ks == 0.0
    mad = 0.32 - 0.55 * 0.20
    assert infer.stress_index(mad, 0.32, 0.12, 0.55)[1] == pytest.approx(1.0)  # justo en MAD
    assert 0 < infer.stress_index(mad - 0.03, 0.32, 0.12, 0.55)[1] < 1
    assert [infer.stress_class(k) for k in (1.0, 0.8, 0.3)] == ["sin estres", "moderado", "severo"]


def test_cross_time_and_recommend():
    hs = [1, 6, 12, 24, 48, 72]
    assert infer.cross_time(hs, [0.3, 0.29, 0.28, 0.27, 0.26, 0.25], 0.2) is None
    assert infer.cross_time(hs, [0.1] * 6, 0.2) == 0.0
    t = infer.cross_time(hs, [0.30, 0.28, 0.24, 0.20, 0.18, 0.16], 0.22)
    assert 12 < t < 24
    soil = {"theta_cc": 0.32, "theta_pmp": 0.12, "p_depletion": 0.55, "root_depth_m": 0.6}
    none = infer.recommend(hs, [0.3] * 6, [0.29] * 6, soil, None, 0.9)
    assert "No regar" in none["action"]
    r = infer.recommend(hs, [0.25, 0.22, 0.2, 0.18, 0.17, 0.16], [0.24, 0.2, 0.18, 0.16, 0.15, 0.14], soil, 5.0, 0.9)
    assert r["volume_mm"] > 5 and r["quota_limited"] and r["applied_mm"] == 5.0 and r["n_days"] >= 2  # la cuota es DIARIA: se reparte en dias
    assert "mm/dia" in r["action"]
    assert "conservador" not in r["action"]  # la prediccion puntual tambien cruza el umbral
    c = infer.recommend(hs, [0.26] * 6, [0.30, 0.25, 0.22, 0.2, 0.19, 0.18], soil, None, 0.9)
    assert "conservador" in c["action"] and c["t_cross_point_h"] is None  # solo el limite inferior cruza: se avisa


def test_merge_soil_and_coverage_warnings():
    d = {"theta_cc": 0.32, "theta_pmp": 0.12, "p_depletion": 0.55, "root_depth_m": 0.6}
    assert infer.merge_soil(d, {"theta_cc": 0.30, "theta_pmp": None, "p_depletion": None, "root_depth_m": None}) == {**d, "theta_cc": 0.30}
    assert infer.merge_soil(None, {"theta_cc": None}) is None
    w = infer.coverage_warnings([0.9, 0.88, 0.73], [1, 24, 72], 0.9)
    assert len(w) == 1 and "t+72" in w[0] and "73 %" in w[0]  # solo avisa cuando queda >5 puntos bajo el nominal


def test_conformal_coverage_on_iid_residuals():
    rng = np.random.default_rng(0)
    cal, test = np.abs(rng.normal(size=800)), np.abs(rng.normal(size=20000))
    q = infer_prep.conformal_q(cal, 0.9)
    assert np.mean(test <= q) >= 0.88  # cobertura >= nominal (con margen estadistico)


# ---------- pipeline completo ----------
@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("inf")
    cfg = get_config()
    old = dict(cfg["paths"])
    cfg["paths"].update({"db": str(tmp / "t.sqlite"), "data_processed": str(tmp / "proc"), "runs": str(tmp)})
    init_db()
    clean, log = ingest.clean_and_standardize(make_synthetic(n_days=240, stations=2))
    ds_id = ingest.save_dataset(clean, "demo", "test", "n/a", log, provenance="simulado")
    paths = dict(cfg["paths"])
    for model, stride in (("rf", 4), ("lstm_attn", 8)):
        rd = tmp / f"t{model}"
        rd.mkdir()
        (rd / "cfg.json").write_text(json.dumps({"run_id": f"t{model}", "run_dir": str(rd), "dataset_id": ds_id, "model": model, "depth": "sm_10",
                                                 "quick": True, "trials": 1, "stride": stride, "paths": paths}))
        train.main(str(rd / "cfg.json"))
        ip = tmp / f"ip_{model}"
        ip.mkdir()
        (ip / "cfg.json").write_text(json.dumps({"run_id": f"t{model}", "runs_dir": str(tmp), "dataset_id": ds_id, "paths": paths}))
        infer_prep.main(str(ip / "cfg.json"))
    infer._CACHE.clear()
    yield ds_id, tmp, clean
    cfg["paths"].update(old)


def rows_until(clean, end_idx, n=200, station="SINT-1"):
    d = clean[clean["station"] == station].sort_values("timestamp").reset_index(drop=True)
    w = d.iloc[end_idx - n + 1:end_idx + 1].drop(columns=["station"]).copy()
    w["timestamp"] = w["timestamp"].astype(str)
    return json.loads(w.to_json(orient="records")), d


def test_infer_json_has_coverage_and_ood(prepared):
    _, tmp, _ = prepared
    i = json.loads((tmp / "trf" / "infer.json").read_text("utf-8"))
    assert len(i["q"]) == len(i["coverage_test"]) == 6 and all(0 <= c <= 1 for c in i["coverage_test"])
    assert i["provenance"] == "simulado" and 0 <= i["ood"]["rate_test"] <= 1 and i["level"] == 0.9


def test_prediction_matches_batch_pipeline(prepared):
    """La inferencia individual debe coincidir con la prediccion por lotes del entrenamiento (mismas variables)."""
    from app.ml.features import prepare
    from app.services.ingest import load_dataset
    ds_id, tmp, clean = prepared
    sysc = get_config()
    prep = prepare(load_dataset(ds_id), "sm_10", sysc["time"]["horizons_h"], 168, stride=1)
    import joblib
    m = joblib.load(tmp / "trf" / "model.joblib")
    r = next(k for k in range(len(prep.ot) - 1, 0, -1) if prep.st[k] == 0)  # ultimo origen valido de la estacion 0
    batch = m.predict(prep.X[r:r + 1]).reshape(-1) + prep.y0[r]
    rows, _ = rows_until(clean, int(prep.pos[r]))
    out = infer.get_predictor("trf").predict(rows)
    assert np.allclose([x["pred"] for x in out["forecast"]], batch, atol=1e-5)


def test_latency_and_structure(prepared):
    ds_id, tmp, clean = prepared
    for run, limit in (("trf", 200), ("tlstm_attn", 1000)):
        p = infer.get_predictor(run)
        rows, _ = rows_until(clean, 4000)
        p.predict(rows)  # calentamiento
        out = p.predict(rows)
        assert out["latency_ms"] < limit, (run, out["latency_ms"])
        f = out["forecast"]
        assert len(f) == 6 and all(x["lo"] <= x["pred"] <= x["hi"] for x in f) and out["provenance"] == "simulado"
        assert out["severity"]["now"]["class"] and out["explanation"]["contributions"] and out["recommendation"]["action"]
        assert out["ood"]["flag"] is False
    assert "attention" in out["explanation"]


def test_missing_data_handling(prepared):
    _, _, clean = prepared
    p = infer.get_predictor("trf")
    rows, _ = rows_until(clean, 4000)
    for k in range(100, 102):  # hueco corto (2 h): se interpola
        rows[k]["sm_10"] = None
    out = p.predict(rows)
    assert "sm_10" in out["quality"]["imputed"] and out["quality"]["missing_pct"] > 0
    bad = [dict(r) for r in rows]
    for k in range(60, 140):  # >20 % faltante en la ventana
        bad[k]["T2M"] = None
        bad[k]["sm_30"] = None
        bad[k]["RH2M"] = None
    with pytest.raises(ValueError, match="faltantes"):
        p.predict(bad)
    with pytest.raises(ValueError, match="al menos"):
        p.predict(rows[:100])
    with pytest.raises(ValueError, match="columnas"):
        p.predict([{k: v for k, v in r.items() if k != "T2M"} for r in rows])
    cur = [dict(r) for r in rows]
    cur[-1]["sm_10"] = None  # sin humedad actual no se puede predecir el cambio
    cur[-2]["sm_10"] = None
    cur[-3]["sm_10"] = None
    cur[-4]["sm_10"] = None
    with pytest.raises(ValueError, match="humedad actual"):
        p.predict(cur)


def test_needs_169_hours_not_168(prepared):
    _, _, clean = prepared
    p = infer.get_predictor("trf")
    rows, _ = rows_until(clean, 4000, n=168)
    with pytest.raises(ValueError, match="al menos 169"):  # el rezago de 168 h necesita una hora mas
        p.predict(rows)
    rows, _ = rows_until(clean, 4000, n=169)
    assert p.predict(rows)["quality"]["notes"] == []  # con 169 h las variables derivadas estan completas


def test_15_minute_input_is_averaged_like_training(prepared):
    _, _, clean = prepared
    p = infer.get_predictor("trf")
    rows, _ = rows_until(clean, 4000)
    base = p.predict(rows)
    dense = []
    for r in rows:  # mismo valor en HH:00 y HH:30 -> el promedio horario no cambia nada
        dense += [r, dict(r, timestamp=str(__import__("pandas").Timestamp(r["timestamp"]) + __import__("pandas").Timedelta(minutes=30)))]
    out = p.predict(dense)
    assert np.allclose([x["pred"] for x in out["forecast"]], [x["pred"] for x in base["forecast"]], atol=1e-6)


def test_out_of_range_values_are_treated_as_missing(prepared):
    _, _, clean = prepared
    p = infer.get_predictor("trf")
    rows, _ = rows_until(clean, 4000)
    rows[100]["T2M"] = 999.0
    rows[101]["sm_30"] = 5.0  # humedad imposible
    out = p.predict(rows)
    assert out["quality"]["out_of_range"] == {"T2M": 1, "sm_30": 1} and any("fuera de rango" in n for n in out["quality"]["notes"])
    assert all(0 <= x["pred"] <= 1 for x in out["forecast"])


def test_old_runs_are_rejected_with_clear_message(prepared, tmp_path):
    import shutil
    _, tmp, _ = prepared
    old = tmp_path / "old"
    shutil.copytree(tmp / "trf", old)
    res = json.loads((old / "results.json").read_text("utf-8"))
    res.pop("target")
    (old / "results.json").write_text(json.dumps(res))
    with pytest.raises(ValueError, match="reentrene"):
        infer.Predictor(old)


def test_interval_reports_coverage_and_nn_note(prepared):
    _, _, clean = prepared
    rows, _ = rows_until(clean, 4000)
    rf, nn = infer.get_predictor("trf").predict(rows)["interval"], infer.get_predictor("tlstm_attn").predict(rows)["interval"]
    assert len(rf["coverage_test"]) == 6 and "warnings" in rf and "note" not in rf
    assert "optimistas" in nn["note"]  # la red eligio su epoca con la misma validacion que calibra


def test_ood_flag_and_soil_severity(prepared):
    _, _, clean = prepared
    p = infer.get_predictor("trf")
    rows, _ = rows_until(clean, 4000)
    hot = [dict(r, T2M=50.0, RH2M=2.0, WS2M=40.0) for r in rows]  # extremo pero fisicamente posible (rango <= 55 C)
    out = p.predict(hot)
    assert out["ood"]["flag"] is True and out["quality"]["out_of_range"] == {}
    impossible = [dict(r, T2M=80.0) for r in rows]  # imposible: se descarta como faltante, no llega al modelo
    with pytest.raises(ValueError, match="faltantes en T2M"):
        p.predict(impossible)
    soil = {"theta_cc": 0.32, "theta_pmp": 0.12, "p_depletion": 0.55, "root_depth_m": 0.6}
    out = p.predict(rows, soil=soil, quota_mm=3.0)
    assert out["severity"]["basis"].startswith("FAO-56") and "ks" in out["severity"]["now"]
    assert out["recommendation"]["basis"].startswith("heuristica")
