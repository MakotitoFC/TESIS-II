import pytest

pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from fastapi.testclient import TestClient

from app.core.config import get_config
from app.main import app


@pytest.fixture()
def client(tmp_path):
    cfg = get_config()
    old = dict(cfg["paths"])
    cfg["paths"].update({"db": str(tmp_path / "t.sqlite"), "data_processed": str(tmp_path / "proc"), "runs": str(tmp_path)})
    # path_of antepone ROOT; con rutas absolutas pathlib respeta la absoluta
    with TestClient(app) as c:
        yield c
    cfg["paths"].update(old)


def test_synthetic_pipeline(client):
    r = client.post("/data/synthetic")
    assert r.status_code == 200
    ds = r.json()["id"]
    log = r.json()["log"]
    assert log["fuera_de_rango"], "debe detectar T2M=99 fuera de rango"
    assert log["provenance"] == "simulado"

    s = client.get(f"/data/{ds}/series", params={"station": "SINT-1", "var": "sm_10", "max_points": 500}).json()
    assert len(s["y"]) <= 500 and s["n_original"] > 2000

    st = client.get(f"/data/{ds}/stats").json()
    assert st["describe"] and all("interpretation" in d for d in st["describe"])

    acf = client.get(f"/data/{ds}/acf", params={"station": "SINT-1", "var": "T2M"}).json()
    assert acf["acf24"] > 0.5  # ciclo diurno sintetico

    v = client.get(f"/data/{ds}/validate").json()
    names = {c["check"]: c["ok"] for c in v["checks"]}
    assert names[[k for k in names if k.startswith("brecha")][0]] is True


def test_schema_rejected(client):
    r = client.put("/data/upload", params={"name": "x.csv"}, content=b"a,b\n1,2\n")
    assert r.status_code == 422 and "faltan columnas" in r.json()["detail"]


def test_meta_validation(client):
    ds = client.post("/data/synthetic").json()["id"]
    bad = {"code": "SINT-1", "theta_cc": 0.2, "theta_pmp": 0.3}
    assert client.post(f"/data/{ds}/meta", json=bad).status_code == 422
    ok = {"code": "SINT-1", "theta_cc": 0.32, "theta_pmp": 0.12, "p_depletion": 0.55, "crop": "tomate", "provenance": "simulado"}
    assert client.post(f"/data/{ds}/meta", json=ok).status_code == 200
    assert client.get(f"/data/{ds}").status_code == 200


def test_nan_run_and_warn_levels():
    import numpy as np
    import pandas as pd

    from app.services.stats import _max_nan_run, validate_groups

    s = pd.Series([1, np.nan, np.nan, np.nan, 2, np.nan, 3.0])
    assert _max_nan_run(s) == 3 and _max_nan_run(pd.Series([1.0, 2.0])) == 0

    idx = pd.date_range("2024-01-01", periods=24 * 60, freq="h")
    df = pd.DataFrame({"timestamp": idx, "station": "A", "sm_10": 0.25, "T2M": 20.0})
    df.loc[100:130, "sm_10"] = np.nan  # hueco de 31 h
    v = validate_groups(df)
    by = {c["check"]: c for c in v["checks"]}
    gap = [c for k, c in by.items() if k.startswith("huecos")][0]
    assert gap["level"] == "fail" and "sm_10=31 h" in gap["detail"] and v["ok"] is False
    grp = by["estaciones para separar por grupo"]
    assert grp["level"] == "warn"  # limitacion, no error
