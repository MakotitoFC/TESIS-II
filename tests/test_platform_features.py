"""Pruebas para PostgreSQL adaptador, bitácora de auditoría, chatbot OpenAI, dataset de muestra y motor Streamlit."""
import ast
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from app.core.db import _adapt_sql_for_pg, init_db
from app.main import app


def test_postgres_sql_adapter():
    sql, ret = _adapt_sql_for_pg("INSERT INTO datasets(name,source,license,rows) VALUES(?,?,?,?)")
    assert "%s" in sql and "RETURNING id" in sql and ret is True

    sql2, ret2 = _adapt_sql_for_pg(
        "INSERT OR REPLACE INTO runs(id,kind,model,status,started_at) VALUES(?,?,?,?,datetime('now'))"
    )
    assert "ON CONFLICT (id) DO UPDATE SET" in sql2
    assert "CURRENT_TIMESTAMP" in sql2
    assert ret2 is False


def test_audit_log_and_export():
    init_db()
    with TestClient(app) as c:
        r = c.post(
            "/api/audit",
            json={
                "action": "THEME_CHANGE",
                "module": "ui",
                "actor": "usuario",
                "summary": "Switched to dark",
                "details": {"theme": "dark"},
            },
        )
        assert r.status_code == 200 and r.json()["ok"] is True

        lst = c.get("/api/audit?module=ui&limit=20")
        assert lst.status_code == 200
        items = lst.json()["items"]
        assert any(i["action"] == "THEME_CHANGE" for i in items)

        csv_res = c.get("/api/audit/export?fmt=csv")
        assert csv_res.status_code == 200
        assert "THEME_CHANGE" in csv_res.text

        json_res = c.get("/api/audit/export?fmt=json")
        assert json_res.status_code == 200
        assert any(i["action"] == "THEME_CHANGE" for i in json.loads(json_res.text))


def test_chatbot_fallback_voice_commands(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with TestClient(app) as c:
        r1 = c.post("/api/chat", json={"message": "Modo oscuro", "language": "es", "theme": "light"})
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["used_openai"] is False
        assert {"type": "set_theme", "value": "dark"} in d1["actions"]

        r2 = c.post("/api/chat", json={"message": "Cambia a Inglés", "language": "es", "theme": "dark"})
        assert r2.status_code == 200
        d2 = r2.json()
        assert {"type": "set_language", "value": "en"} in d2["actions"]

        r3 = c.post("/api/chat", json={"message": "Ir al simulador", "language": "es", "theme": "dark"})
        assert r3.status_code == 200
        assert {"type": "navigate", "value": "/sim"} in r3.json()["actions"]


def test_root_redirects_to_react_frontend(monkeypatch):
    frontend_url = "https://ap03-frontend.onrender.com"
    monkeypatch.setenv("FRONTEND_URL", frontend_url)
    with TestClient(app) as c:
        response = c.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == frontend_url


def test_root_keeps_local_home_without_frontend_url(monkeypatch):
    monkeypatch.delenv("FRONTEND_URL", raising=False)
    with TestClient(app) as c:
        response = c.get("/")
    assert response.status_code == 200
    assert "Riego de precisión" in response.text


def test_chatbot_openai_tool_calls_mocked(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-fake-key")
    first_resp = MagicMock(status_code=200)
    first_resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "set_theme", "arguments": '{"theme": "dark"}'},
                        },
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {"name": "set_language", "arguments": '{"language": "en"}'},
                        },
                    ],
                }
            }
        ]
    }
    second_resp = MagicMock(status_code=200)
    second_resp.json.return_value = {
        "choices": [{"message": {"role": "assistant", "content": "Switched to dark mode and English."}}]
    }

    mock_client = MagicMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.post = AsyncMock(side_effect=[first_resp, second_resp])

    with patch("httpx.AsyncClient", return_value=mock_client):
        with TestClient(app) as c:
            res = c.post("/api/chat", json={"message": "Dark mode and English", "language": "es", "theme": "light"})
            assert res.status_code == 200
            body = res.json()
            assert body["used_openai"] is True
            assert {"type": "set_theme", "value": "dark"} in body["actions"]
            assert {"type": "set_language", "value": "en"} in body["actions"]
            assert "dark mode" in body["reply"].lower()


def test_sample_dataset_and_overview():
    sample_csv = Path("datasets/ap03_irrigation_sample.csv")
    assert sample_csv.is_file()
    with TestClient(app) as c:
        r = c.post("/api/sample-dataset/load")
        assert r.status_code == 200
        ds_id = r.json()["id"]
        ov = c.get("/api/overview")
        assert ov.status_code == 200
        assert ov.json()["counts"]["datasets"] >= 1
        ds_list = c.get("/api/datasets")
        assert ds_list.status_code == 200
        assert any(d["id"] == ds_id for d in ds_list.json())


def test_streamlit_engine_syntax():
    src = Path("streamlit_app.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    text_assignment = next(
        node for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "TEXT" for target in node.targets)
    )
    translations = ast.literal_eval(text_assignment.value)
    assert set(translations["es"]) == set(translations["en"])
