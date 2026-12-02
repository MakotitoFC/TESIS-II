"""Genera el informe (Word, PDF, Excel, figuras 600 DPI y valores del manuscrito).

Puede combinar modulos de ML (evaluacion + explicabilidad) y/o simulaciones del riego (FAO-56, MPC e hibridos). Debe haber al menos uno.
Uso: python -m app.report.build --config runs/report_<id>/cfg.json
"""
import argparse
import json
import time
from pathlib import Path

from ..core.config import get_config
from ..core.db import connect
from ..ml import cv
from ..ml.train import emit
from . import content, render

ORDER = {"rf": 0, "xgb": 1, "lstm": 2, "lstm_attn": 3}


def load(p: Path):
    return json.loads(p.read_text("utf-8"), parse_constant=lambda c: None)


def main(cfg_path):
    cfg = json.loads(Path(cfg_path).read_text("utf-8"))
    get_config()["paths"].update(cfg.get("paths", {}))
    t0, out = time.time(), Path(cfg["out_dir"])
    rdir = Path(cfg["runs_dir"])
    sims = [load(rdir / f"sim_{s}" / "results.json") for s in cfg.get("sim_ids", [])]
    if any(s["status"] != "done" for s in sims):
        raise SystemExit("hay simulaciones sin terminar")
    emit(stage="content")
    if cfg.get("eval_id"):
        ev = load(rdir / f"eval_{cfg['eval_id']}" / "results.json")
        ds_id = load(rdir / f"eval_{cfg['eval_id']}" / "cfg.json")["dataset_id"]
        runs = sorted((load(rdir / rid / "results.json") for rid in ev["runs"]), key=lambda r: ORDER.get(r["model"], 9))
        exs = [x for x in (load(rdir / f"explain_{e}" / "results.json") for e in cfg.get("explain_ids", [])) if x["depth"] == ev["depth"]]
        con = connect()
        row = con.execute("SELECT id,name,source,license,sha256 FROM datasets WHERE id=?", (ds_id,)).fetchone()
        con.close()
        ds_info = dict(zip(["id", "name", "source", "license", "sha256"], row))
        blocks, vals = content.build(ev, runs, exs, ds_info, out, sims)
        provs = {ev["provenance"], *(["simulado"] if sims else [])}
        meta = {"Evaluación": ev["eval_id"], "Provenance": " + ".join(sorted(provs)), "Dataset": f"{ds_info['name']} (#{ds_info['id']})", "Modelos": ", ".join(ev["models"])}
    else:
        if not sims:
            raise SystemExit("indique una evaluacion y/o al menos una simulacion")
        blocks, vals = content.build_sim_only(sims, out)
        provs = {"simulado"}
        meta = {"Provenance": "simulado", "Simulaciones": ", ".join(s["sim_id"] for s in sims), "Sitios": ", ".join(s["site"]["name"] for s in sims)}
    if sims:
        meta["Simulaciones"] = ", ".join(s["sim_id"] for s in sims)
    files, fmts = [], cfg.get("formats", ["docx", "pdf", "xlsx"])
    if "docx" in fmts:
        emit(stage="docx")
        render.to_docx(blocks, out / "informe.docx")
        files.append("informe.docx")
    if "pdf" in fmts:
        emit(stage="pdf")
        render.to_pdf(blocks, out / "informe.pdf")
        files.append("informe.pdf")
    if "xlsx" in fmts:
        emit(stage="xlsx")
        render.to_xlsx(blocks, out / "tablas.xlsx", meta)
        files.append("tablas.xlsx")
    (out / "valores_manuscrito.json").write_text(json.dumps(cv.jsonable(vals), ensure_ascii=False, indent=2), "utf-8")
    files.append("valores_manuscrito.json")
    files += [f"figures/{p.name}" for p in sorted((out / "figures").glob("*.png"))]
    (out / "manifest.json").write_text(json.dumps({"report_id": cfg["report_id"], "provenance": " + ".join(sorted(provs)), "files": files,
                                                   "seconds": round(time.time() - t0, 1)}, ensure_ascii=False), "utf-8")
    con = connect()
    with con:
        con.execute("INSERT INTO reports(kind,path) VALUES('report',?)", (str(out),))
    con.close()
    emit(stage="done", files=len(files), seconds=round(time.time() - t0, 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    main(ap.parse_args().config)
