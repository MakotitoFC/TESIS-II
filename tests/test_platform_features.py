"""Pruebas para PostgreSQL adaptador, bitácora de auditoría, chatbot OpenAI, dataset de muestra y motor Streamlit."""
import ast
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from app.core.db import _adapt_sql_for_pg, init_db
from app import main as main_module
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
    monkeypatch.setenv("OPENAI_API_KEY", "")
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

        r4 = c.post("/api/chat", json={"message": "iniciar entrenamiento con XGBoost", "language": "es"})
        assert r4.status_code == 200
        assert {"type": "start_training", "value": "xgb"} in r4.json()["actions"]

        r5 = c.post("/api/chat", json={"message": "abrir la sección de reportes", "language": "es"})
        assert r5.status_code == 200
        assert {"type": "navigate", "value": "/report"} in r5.json()["actions"]


def test_frontend_is_served_by_backend_for_app_routes(monkeypatch, tmp_path):
    index = tmp_path / "index.html"
    index.write_text("<div id='root'>React app</div>", encoding="utf-8")
    monkeypatch.setattr(main_module, "frontend_index", index)
    with TestClient(app) as c:
        root = c.get("/")
        data_page = c.get("/data")
    assert root.status_code == 200 and "React app" in root.text
    assert data_page.status_code == 200 and "React app" in data_page.text


def test_root_keeps_local_home_without_frontend_build(monkeypatch, tmp_path):
    monkeypatch.setattr(main_module, "frontend_index", tmp_path / "missing-index.html")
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
            assert mock_client.post.await_count == 1


def test_chatbot_returns_start_training_action_from_model_tool_call(monkeypatch):
            monkeypatch.setenv("OPENAI_API_KEY", "sk-test-fake-key")
            response = MagicMock(status_code=200)
            response.json.return_value = {
                "choices": [{
                    "message": {
                        "content": None,
                        "tool_calls": [{
                            "id": "call_train",
                            "type": "function",
                            "function": {"name": "start_training", "arguments": '{"model":"xgb"}'},
                        }],
                    }
                }]
            }

            mock_client = MagicMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client.post = AsyncMock(return_value=response)

            with patch("httpx.AsyncClient", return_value=mock_client):
                with TestClient(app) as c:
                    res = c.post("/api/chat", json={"message": "Inicia el entrenamiento con XGBoost"})
            assert res.status_code == 200
            assert {"type": "start_training", "value": "xgb"} in res.json()["actions"]
            assert mock_client.post.await_count == 1


def test_chatbot_openai_executes_explicit_commands_without_tool_calls(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-fake-key")
    response = MagicMock(status_code=200)
    response.json.return_value = {
        "choices": [{"message": {"role": "assistant", "content": "I will switch the interface."}}]
    }

    mock_client = MagicMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.post = AsyncMock(return_value=response)

    with patch("httpx.AsyncClient", return_value=mock_client):
        with TestClient(app) as c:
            res = c.post(
                "/api/chat",
                json={"message": "Cambia a inglés y modo oscuro", "language": "es", "theme": "light"},
            )
    assert res.status_code == 200
    body = res.json()
    assert body["used_openai"] is True
    assert {"type": "set_language", "value": "en"} in body["actions"]
    assert {"type": "set_theme", "value": "dark"} in body["actions"]


def test_chatbot_executes_explicit_commands_when_openai_quota_is_unavailable(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-fake-key")
    response = MagicMock(status_code=429)
    response.json.return_value = {"error": {"code": "insufficient_quota"}}

    mock_client = MagicMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.post = AsyncMock(return_value=response)

    with patch("httpx.AsyncClient", return_value=mock_client):
        with TestClient(app) as c:
            res = c.post(
                "/api/chat",
                json={"message": "Modo oscuro", "language": "es", "theme": "light"},
            )
    assert res.status_code == 200
    body = res.json()
    assert body["used_openai"] is False
    assert {"type": "set_theme", "value": "dark"} in body["actions"]
    assert "modo oscuro" in body["reply"].lower()


def test_voice_transcription_uses_openai_gpt_transcribe(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-fake-key")
    response = MagicMock(status_code=200)
    response.json.return_value = {"text": "Cambia a Inglés"}

    mock_client = MagicMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.post = AsyncMock(return_value=response)

    with patch("httpx.AsyncClient", return_value=mock_client):
        with TestClient(app) as c:
            res = c.post(
                "/api/chat/transcribe?language=es",
                content=b"test-audio",
                headers={"content-type": "audio/webm"},
            )
    assert res.status_code == 200
    assert res.json() == {"text": "Cambia a Inglés", "used_openai": True}
    request_data = mock_client.post.await_args.kwargs["data"]
    assert request_data == {"model": "gpt-transcribe", "languages[]": "es"}


def test_voice_transcription_explains_exhausted_openai_quota(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-fake-key")
    response = MagicMock(status_code=429)
    response.json.return_value = {
        "error": {"code": "insufficient_quota", "message": "You exceeded your current quota."}
    }

    mock_client = MagicMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.post = AsyncMock(return_value=response)

    with patch("httpx.AsyncClient", return_value=mock_client):
        with TestClient(app) as c:
            res = c.post(
                "/api/chat/transcribe",
                json={"audio_base64": "dGVzdA==", "language": "es"},
            )
    assert res.status_code == 502
    assert "cuota o límite" in res.json()["detail"]
    assert "facturación" in res.json()["detail"]


def test_voice_transcription_explains_temporary_rate_limit(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-fake-key")
    response = MagicMock(status_code=429)
    response.json.return_value = {"error": {"code": "rate_limit_exceeded"}}

    mock_client = MagicMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.post = AsyncMock(return_value=response)

    with patch("httpx.AsyncClient", return_value=mock_client):
        with TestClient(app) as c:
            res = c.post(
                "/api/chat/transcribe",
                json={"audio_base64": "dGVzdA==", "language": "en"},
            )
    assert res.status_code == 502
    assert "rate-limited" in res.json()["detail"]


def test_voice_speech_uses_openai_audio_api(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-fake-key")
    response = MagicMock(status_code=200, content=b"fake-mp3-audio")

    mock_client = MagicMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.post = AsyncMock(return_value=response)

    with patch("httpx.AsyncClient", return_value=mock_client):
        with TestClient(app) as c:
            res = c.post("/api/chat/speech", json={"text": "Entrenamiento iniciado.", "language": "es"})

    assert res.status_code == 200
    assert res.headers["content-type"] == "audio/mpeg"
    assert res.content == b"fake-mp3-audio"
    payload = mock_client.post.await_args.kwargs["json"]
    assert payload["model"] == "gpt-4o-mini-tts"
    assert payload["voice"] == "coral"
    assert payload["response_format"] == "mp3"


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
