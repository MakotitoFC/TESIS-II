"""Cola de 1 trabajo: subproceso aislado, tope de RAM, log para SSE, cancelacion.

Seguridad: solo se ejecutan modulos de la lista blanca y el subproceso recibe un
entorno minimo (sin variables con claves/tokens del usuario). Los logs no incluyen entorno.
"""
import os
import subprocess
import sys
import threading
import time
import uuid
from collections import deque

import psutil

from .config import ROOT, get_config

ALLOWED_MODULES = {"app.ml.dummy", "app.ml.train", "app.ml.evaluate", "app.ml.explain", "app.report.build", "app.ml.infer_prep", "app.ml.tune", "app.sim.run"}  # se ampliara: app.ml.opt, ...
_SAFE_ENV_KEYS = {"PATH", "SYSTEMROOT", "TEMP", "TMP", "PYTHONIOENCODING", "USERPROFILE", "AP03_HOME", "DATABASE_URL", "POSTGRES_URL"}  # sin claves de APIs externas (OpenAI, etc.)


class Job:
    def __init__(self, module: str, args: list[str]):
        self.id = uuid.uuid4().hex[:8]
        self.module, self.args = module, args
        self.status = "running"
        self.log: deque[str] = deque(maxlen=2000)
        self.peak_ram_mb = 0.0
        self.proc: subprocess.Popen | None = None


class JobManager:
    def __init__(self):
        self.current: Job | None = None
        self._lock = threading.Lock()

    def busy(self) -> bool:
        return self.current is not None and self.current.status == "running"

    def start(self, module: str, args: list[str] | None = None) -> Job:
        if module not in ALLOWED_MODULES:
            raise ValueError("modulo no permitido")
        with self._lock:
            if self.busy():
                raise RuntimeError("ya hay un trabajo en ejecucion")
            job = Job(module, args or [])
            env = {k: v for k, v in os.environ.items() if k.upper() in _SAFE_ENV_KEYS}
            env["PYTHONIOENCODING"] = "utf-8"
            env["OMP_NUM_THREADS"] = str(get_config()["resources"]["n_jobs"])
            job.proc = subprocess.Popen(
                [sys.executable, "-m", job.module, *job.args],
                cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8",
            )
            self.current = job
            threading.Thread(target=self._watch, args=(job,), daemon=True).start()
            return job

    def _watch(self, job: Job) -> None:
        limit = get_config()["resources"]["max_ram_mb"]
        ps = psutil.Process(job.proc.pid)

        def reader():
            for line in job.proc.stdout:
                job.log.append(line.rstrip())

        threading.Thread(target=reader, daemon=True).start()
        while job.proc.poll() is None:
            try:
                rss = ps.memory_info().rss / 1e6
            except psutil.Error:
                break
            job.peak_ram_mb = max(job.peak_ram_mb, rss)
            if rss > limit:
                job.log.append(f"[PAUSA] RAM {rss:.0f} MB supera tope {limit} MB; job detenido")
                job.proc.terminate()
                job.status = "paused_ram"
                return
            time.sleep(0.5)
        if job.status == "running":
            job.status = "done" if job.proc.returncode == 0 else "failed"

    def cancel(self) -> bool:
        if self.busy():
            self.current.status = "cancelled"
            self.current.proc.terminate()
            return True
        return False


jobs = JobManager()
