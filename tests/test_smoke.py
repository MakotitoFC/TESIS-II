import time

from fastapi.testclient import TestClient

from app.core.config import get_config
from app.main import app


def test_health_and_ram():
    with TestClient(app) as c:
        r = c.get("/health")
        assert r.status_code == 200 and r.json()["status"] == "ok"
        assert c.get("/").status_code == 200
        assert "RAM app" in c.get("/ui/health").text


def test_idle_ram_in_fresh_process():
    """La RAM en reposo se mide en un proceso limpio (pytest ya carga torch/pandas en otras pruebas)."""
    import subprocess
    import sys

    code = "import psutil; from app.main import app; print(psutil.Process().memory_info().rss/1e6)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert float(out.stdout.strip().splitlines()[-1]) < get_config()["resources"]["idle_ram_mb"], out.stderr


def test_job_queue_single_slot_and_whitelist():
    with TestClient(app) as c:
        assert c.post("/jobs/os").status_code == 400  # modulo no permitido
        r = c.post("/jobs/dummy")
        assert r.status_code == 200
        assert c.post("/jobs/dummy").status_code == 409  # solo 1 a la vez
        jid = r.json()["id"]
        body = c.get(f"/jobs/{jid}/events").text
        assert "fin" in body and "event: end" in body
        time.sleep(0.2)
