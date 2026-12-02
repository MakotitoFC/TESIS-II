"""ap03: linea de comandos del motor de riego de precision (instalacion, servidor, autodiagnostico, demostracion y plantillas del articulo)."""
import argparse
import importlib.util as iu
import os
import shutil
import sys
from importlib import metadata
from pathlib import Path

ESSENTIAL = ["fastapi", "uvicorn", "jinja2", "yaml", "psutil", "httpx", "numpy", "pandas", "pyarrow", "scipy", "sklearn", "xgboost", "optuna", "matplotlib", "docx", "openpyxl", "reportlab"]
OPTIONAL = {"torch": "LSTM y LSTM-Attention (pip install torch --index-url https://download.pytorch.org/whl/cpu)"}
GITIGNORE = ".env\n.env.*\n!.env.example\nkaggle.json\n*.key\n*.pem\nsecrets/\n__pycache__/\ndata/raw/*\ndata/interim/*\ndata/processed/*\nruns/*\nreports/*\n*.sqlite\n*.parquet\n"
ENV_EXAMPLE = "# Plantilla SIN valores. Copiar a .env (ignorado por git). Nunca pegar claves en config.yaml, codigo, logs ni reportes.\n"


def _version():
    try:
        return metadata.version("ap03-riego")
    except metadata.PackageNotFoundError:
        return "desarrollo"


def _use_home(home):
    if home:
        os.environ["AP03_HOME"] = str(Path(home).resolve())  # debe fijarse ANTES de importar app.core.config


def cmd_init(a):
    home = Path(a.home or os.environ.get("AP03_HOME") or Path.cwd()).resolve()
    for d in ("data/raw", "data/interim", "data/processed", "runs", "reports", "entregables"):
        (home / d).mkdir(parents=True, exist_ok=True)
    cfg = home / "config.yaml"
    if not cfg.exists():
        shutil.copy(Path(__file__).parent / "default_config.yaml", cfg)
    for name, txt in ((".gitignore", GITIGNORE), (".env.example", ENV_EXAMPLE)):
        if not (home / name).exists():
            (home / name).write_text(txt, "utf-8")
    print(f"Carpeta de trabajo lista: {home}")
    print("Siguiente paso:  ap03 check   y luego   ap03 serve" + ("" if home == Path.cwd() else f"   (use --home \"{home}\" o defina AP03_HOME)"))
    return 0


def cmd_serve(a):
    _use_home(a.home)
    import uvicorn
    from .core.config import ROOT
    print(f"AP-03 {_version()} en http://{a.host}:{a.port}   (datos en {ROOT})   Ctrl+C para salir")
    uvicorn.run("app.main:app", host=a.host, port=a.port, workers=1, log_level="warning")
    return 0


def cmd_check(a):
    _use_home(a.home)
    import platform

    import psutil
    from .core.config import ROOT, get_config
    bad = 0
    print(f"ap03 {_version()} | Python {platform.python_version()} | {platform.system()} | carpeta de trabajo: {ROOT}")
    if sys.version_info < (3, 11):
        print("  [FALLA] se requiere Python >= 3.11")
        bad += 1
    for m in ESSENTIAL:
        ok = iu.find_spec(m) is not None
        bad += not ok
        print(f"  [{'ok' if ok else 'FALLA'}] {m}")
    for m, why in OPTIONAL.items():
        print(f"  [ok] {m} (opcional)" if iu.find_spec(m) else f"  [opcional] {m}  ->  falta; se usa para {why}")
    cfg = get_config()
    try:
        probe = ROOT / "runs"
        probe.mkdir(parents=True, exist_ok=True)
        (probe / ".escritura").write_text("ok")
        (probe / ".escritura").unlink()
        print("  [ok] carpeta de trabajo con permiso de escritura")
    except OSError as e:
        bad += 1
        print(f"  [FALLA] sin permiso de escritura en {ROOT}: {e}")
    vm = psutil.virtual_memory()
    print(f"  RAM total {vm.total / 1e9:.1f} GB, libre {vm.available / 1e9:.1f} GB (tope por trabajo: {cfg['resources']['max_ram_mb']} MB, hilos: {cfg['resources']['n_jobs']})")
    print("RESULTADO: " + ("el motor esta listo" if not bad else f"{bad} problema(s): instale lo que falta con  pip install \"ap03-riego\""))
    return 1 if bad else 0


def cmd_demo(a):
    _use_home(a.home)
    from .demo import run_demo
    r = run_demo()
    print(f"\nListo en {r['segundos']} s. Informe: {r['informe']}\nPlantillas del articulo: {r['plantillas']}")
    for n, v in r["articulos"].items():
        au = v["auditoria"]
        print(f"  {n}: cumple guia Ingeniare = {au['cumple']} | ~{au['paginas_estimadas']} paginas | {au['tablas']} tablas, {au['figuras']} figuras, {au['referencias']} referencias | {au['campos_por_completar']} campos por completar")
    return 0


def cmd_article(a):
    _use_home(a.home)
    from .core.config import path_of
    from .report import articles
    out = Path(a.out) if a.out else path_of("runs").parent / "entregables"
    r = articles.generate(path_of("runs"), out, eval_id=a.eval, sim_id=a.sim, explain_ids=a.explain or ())
    for n, v in r.items():
        au = v["auditoria"]
        print(f"{out / n}\n  guia Ingeniare: {'cumple' if au['cumple'] else 'NO cumple: ' + ', '.join(k for k, ok in au['checks'].items() if not ok)} | ~{au['paginas_estimadas']} paginas (limite 25) | "
              f"{au['tablas']} tablas, {au['figuras']} figuras, {au['referencias']} referencias | {au['campos_por_completar']} campos por completar")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ap03", description="Motor ligero de optimizacion del riego de precision (AP-03).")
    ap.add_argument("--version", action="version", version=f"ap03 {_version()}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn, hlp in (("init", cmd_init, "crea la carpeta de trabajo (config, datos, runs)"), ("serve", cmd_serve, "inicia la aplicacion web"),
                          ("check", cmd_check, "autodiagnostico del entorno"), ("demo", cmd_demo, "demostracion completa con datos sinteticos"),
                          ("article", cmd_article, "genera plantilla.docx y plantilla mejorada.docx con las ultimas corridas")):
        s = sub.add_parser(name, help=hlp)
        s.add_argument("--home", help="carpeta de trabajo (por defecto AP03_HOME o el directorio actual)")
        s.set_defaults(fn=fn)
        if name == "serve":
            s.add_argument("--host", default="127.0.0.1", help="por defecto solo local")
            s.add_argument("--port", type=int, default=8000)
        if name == "article":
            s.add_argument("--out", help="carpeta de salida (por defecto <home>/entregables)")
            s.add_argument("--eval", help="id de evaluacion")
            s.add_argument("--sim", help="id de simulacion")
            s.add_argument("--explain", nargs="*", help="ids de explicabilidad")
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
