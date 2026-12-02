"""Construye el documento como lista de bloques (independiente del formato de salida).

Reglas: toda tabla lleva 'Fuente' con provenance y un pie Hallazgo / Implicacion / Limitacion generado por reglas.
Las cifras del manuscrito se comparan con las de la app y se marcan SIN RESPALDO si ninguna corrida las produce.
"""
from importlib import metadata
from pathlib import Path

from . import figs

# Valores de la Tabla 1 del manuscrito (RMSE, % v/v). NO provienen de esta app.
MS_T1 = {"rf": {1: 2.85, 24: 3.72, 48: 3.98, 72: 4.12}, "xgb": {1: 2.34, 24: 3.05, 48: 3.31, 72: 3.56},
         "lstm": {1: 1.78, 24: 2.36, 48: 2.63, 72: 2.87}, "lstm_attn": {1: 1.42, 24: 1.87, 48: 2.09, 72: 2.31}}
# (afirmacion, ¿el simulador calcula una cifra comparable?). Las que no son comparables nunca pueden respaldarse con la simulacion.
MS_CLAIMS = [("Ahorro hidrico simulado 36,8 %", True), ("Ahorro hidrico MEDIDO 32,4 % (ensayo de campo)", False), ("Reduccion de percolacion profunda 44,2 %", True),
             ("Ganancia de WUE_I +52 %", True), ("Rendimiento relativo 93,1 % con delta = 0,60", True),
             ("Latencia end-to-end 171 ms; 240 msg/s; 64 estaciones concurrentes", False), ("Retorno de inversion 2,1 temporadas", False),
             ("Ensayo de campo de 2,4 ha, tomate, 4 bloques, 140 dias", False), ("Costo de bombeo -29,7 % y de cuota hidrica -32,1 %", True),
             ("Cumplimiento de cuota 100 % y horas de estres severo -68,9 %", False)]


def _f(v, d=4):
    return "–" if v is None or v != v else f"{v:.{d}f}"


def _ver(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "no instalada"


def tri(h, i, l):
    return f"Hallazgo: {h} Implicación: {i} Limitación: {l}"


SRC_SIM = "Fuente: simulación FAO-56 propia; provenance: simulado."


def _doc(blocks, src):
    """Contadores de tablas/figuras y funciones para agregar bloques (src se puede reemplazar por bloque)."""
    nT, nF = [0], [0]

    def table(cap, cols, rows, note=None, src_=None):
        nT[0] += 1
        blocks.append({"t": "table", "cap": f"Tabla {nT[0]}. {cap}", "cols": cols, "rows": rows, "src": src_ or src, "note": note, "sheet": f"T{nT[0]}"})

    def fig(path, cap, note=None, src_=None):
        if not path:
            return
        nF[0] += 1
        blocks.append({"t": "fig", "path": path, "cap": f"Figura {nF[0]}. {cap}", "src": src_ or src, "note": note})

    return table, fig


def build(ev, runs, exs, ds_info, out_dir: Path, sims=()):
    """Devuelve (bloques, valores_manuscrito)."""
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    prov = ev["provenance"]
    blocks = []
    src = f"Fuente: elaboración propia; provenance de los datos: {prov}."
    table, fig = _doc(blocks, src)

    models = [r["model"] for r in runs]
    hs = ev["horizons"]
    blocks.append({"t": "title", "es": "Resultados del módulo experimental: optimización del riego con IA híbrida y sensores IoT",
                   "en": "Experimental results: hybrid AI and IoT-based irrigation optimization"})
    if prov == "simulado":
        blocks.append({"t": "banner", "x": "Los resultados de este informe provienen de datos con provenance «simulado». No deben presentarse como resultados experimentales ni como ahorro medido."})
    else:
        blocks.append({"t": "banner", "x": f"Provenance de los datos: {prov}."})

    # ---- 1. Metodos ----
    blocks.append({"t": "h1", "x": "MATERIALES Y MÉTODOS (RESUMEN OPERATIVO)"})
    r0 = runs[0]
    blocks.append({"t": "p", "x": f"Se predijo la humedad volumétrica a {r0['depth'].replace('sm_', '')} cm para los horizontes {', '.join(str(h) for h in hs)} h. "
                   f"Las particiones fueron cronológicas (70 % desarrollo, 15 % validación, 15 % prueba) con brecha de {r0['gap_outer_h']} h; "
                   f"la validación cruzada externa usó {r0['outer_folds_effective']} pliegues efectivos con purga interna de {r0['gap_inner_h']} h. "
                   "Los modelos predicen el cambio de humedad respecto al instante actual; la persistencia (repetir la última humedad) se incluye como referencia."})
    table("Configuración experimental.", ["Parámetro", "Valor"], [
        ["Dataset (id / sha256)", f"{ds_info['id']} / {str(ds_info['sha256'])[:16]}…"], ["Profundidad", r0["depth"]],
        ["Ventana de entrada (h)", "168"], ["Brecha externa / interna (h)", f"{r0['gap_outer_h']} / {r0['gap_inner_h']}"],
        ["Pliegues externos efectivos", str(r0["outer_folds_effective"])], ["Ensayos Optuna (TPE + MedianPruner)", ", ".join(f"{r['model']}: {r['trials']}" for r in runs)],
        ["Submuestreo de orígenes (stride)", ", ".join(f"{r['model']}: {r['stride']}" for r in runs)], ["Modo", "rápido" if r0["quick"] else "completo"],
        ["Muestras de prueba", str(ev["n_test"])], ["Bootstrap por bloques", "500 réplicas, bloque de 24 h"]],
        tri("Se fijó un protocolo único para todos los modelos.", "Las diferencias entre modelos no se deben a particiones ni presupuestos distintos.",
            "El modo rápido usa pocos ensayos y épocas; no es el presupuesto final." if r0["quick"] else "Los ensayos son los configurados, no necesariamente óptimos."))

    # ---- 2. CV ----
    blocks.append({"t": "h1", "x": "RESULTADOS Y DISCUSIÓN"})
    blocks.append({"t": "h2", "x": "Validación cruzada anidada"})
    rows = [[r["model"], f"t+{h}", f"{_f(r['aggregate'][str(h)]['rmse']['mean'])} ± {_f(r['aggregate'][str(h)]['rmse']['sd'])}",
             f"{_f(r['aggregate'][str(h)]['r2']['mean'], 3)}", f"{_f(r['aggregate'][str(h)]['pbias']['mean'], 2)}"] for r in runs for h in hs]
    best24 = min(runs, key=lambda r: r["aggregate"]["24"]["rmse"]["mean"])["model"] if "24" in runs[0]["aggregate"] else runs[0]["model"]
    table("Desempeño en validación cruzada externa (media ± DE entre pliegues).", ["Modelo", "Horizonte", "RMSE (m³ m⁻³)", "R²", "PBias (%)"], rows,
          tri(f"A t+24 h el menor RMSE medio corresponde a {best24}.", "Es la estimación del error esperado sin tocar la prueba.",
              f"Solo {r0['outer_folds_effective']} pliegues: el IC es amplio y los pliegues iniciales con poca historia pueden descartarse."))
    fig(figs.f_cv_rmse(runs, fig_dir / "fig_cv_rmse.png"), "RMSE en validación cruzada externa frente al horizonte de pronóstico (media ± IC95 %).")

    # ---- 3. Prueba ----
    blocks.append({"t": "h2", "x": "Evaluación en la partición de prueba"})
    rows = [[m, f"t+{h}", f"{_f(ev['metrics'][m][str(h)]['rmse'])} [{_f(ev['metrics'][m][str(h)]['rmse_ci95'][0])}, {_f(ev['metrics'][m][str(h)]['rmse_ci95'][1])}]",
             _f(ev["metrics"][m][str(h)]["mae"]), _f(ev["metrics"][m][str(h)]["r2"], 3), _f(ev["metrics"][m][str(h)]["pbias"], 2)] for m in ev["models"] for h in hs]
    r24 = {m: ev["metrics"][m]["24"]["rmse"] for m in ev["models"]} if "24" in ev["metrics"][ev["models"][0]] else {}
    bm = min(r24, key=r24.get) if r24 else "-"
    beats = bm != "persistencia"
    ci_b, ci_p = ev["metrics"][bm]["24"]["rmse_ci95"], ev["metrics"]["persistencia"]["24"]["rmse_ci95"]
    overlap = not (ci_b[1] < ci_p[0])
    table("Desempeño en prueba por modelo y horizonte (RMSE con IC95 % por bootstrap de bloques).", ["Modelo", "Horizonte", "RMSE [IC95 %]", "MAE", "R²", "PBias (%)"], rows,
          tri(f"A t+24 h el menor RMSE es de {bm}" + (f", con {100 * (1 - r24[bm] / r24['persistencia']):.0f} % menos error que la persistencia." if beats else ", es decir, ningún modelo supera a la persistencia."),
              "Solo un modelo que supere a la persistencia aporta valor operativo." if not (beats and overlap) else "La mejora frente a la persistencia no es distinguible: los intervalos se solapan.",
              "La prueba se usó una sola vez; el resultado depende de un único tramo temporal."))
    fig(figs.f_test_rmse(ev, fig_dir / "fig_test_rmse.png"), "RMSE en la partición de prueba frente al horizonte (banda: IC95 % por bootstrap de bloques).")

    # ---- 4. Decision ----
    blocks.append({"t": "h2", "x": "Decisión de riego"})
    cl = ev["classification"]
    e24 = cl["by_horizon"].get("24")
    if e24:
        rows = [[m, str(d["tp"]), str(d["fp"]), str(d["fn"]), str(d["tn"]), _f(d["precision"], 2), _f(d["recall"], 2), _f(d["f1"], 2), _f(d["mcc"], 2), _f(d.get("auc"), 3)]
                for m, d in e24["models"].items()]
        table("Clasificación de la decisión de riego a t+24 h (humedad bajo el umbral).", ["Modelo", "TP", "FP", "FN", "TN", "Precisión", "Recall", "F1", "MCC", "AUC"], rows,
              tri(f"Hay {e24['n_pos']} casos de estrés y {e24['n_neg']} sin estrés en prueba.", "Los falsos negativos implican no regar cuando hacía falta; los falsos positivos, regar de más.",
                  f"Umbral: {cl['threshold_source']}."))
        fig(figs.f_roc_pr(ev, fig_dir / "fig_roc_pr.png"), "Curvas ROC y Precisión-Recall de la decisión de riego a t+24 h.")

    # ---- 5. Estadistica ----
    blocks.append({"t": "h2", "x": "Pruebas estadísticas"})
    rows = [[f"t+{h}", k, _f(v["stat"], 2), _f(v["p"], 3)] for h in hs for k, v in ev["stats"]["dm"][str(h)].items()]
    sig = sum(1 for h in hs for v in ev["stats"]["dm"][str(h)].values() if v["p"] is not None and v["p"] < 0.05)
    table("Prueba de Diebold-Mariano (corrección HLN, pérdida cuadrática; estadístico > 0 indica que el primer modelo es peor).", ["Horizonte", "Comparación", "Estadístico", "p"], rows,
          tri(f"{sig} de {len(rows)} comparaciones son significativas (p < 0,05).", "Las diferencias significativas sustentan el orden de los modelos.",
              "Sin corrección por comparaciones múltiples en esta tabla; la serie de prueba es autocorrelacionada."))
    fr, wh = ev["stats"]["friedman"], ev["stats"]["wilcoxon_holm"]
    rows = [[f"t+{h}", "Friedman", f"{v['blocks']} bloques", _f(v["chi2"], 2), _f(v["p"], 3)] for h, v in fr.items()]
    rows += [[f"t+{h}", "Wilcoxon + Holm", k, _f(v["p"], 3), _f(v["p_holm"], 3)] for h, d in wh.items() for k, v in d.items()]
    if rows:
        table("Friedman y Wilcoxon con corrección de Holm sobre los pliegues externos.", ["Horizonte", "Prueba", "Detalle", "Estadístico / p crudo", "p (ajustado)"], rows,
              tri("Se compararon los modelos pliegue a pliegue.", "Complementa a Diebold-Mariano con un análisis por bloques.",
                  " ".join(ev["stats"]["notes"]) or "Pocos bloques reducen la potencia."))

    # ---- 6. Explicabilidad ----
    if exs:
        blocks.append({"t": "h2", "x": "Explicabilidad"})
        for ex in exs:
            rows = [[x["group"], _f(x["importance"], 5), _f(x["sd"], 5)] for x in ex["importance"]]
            top = ex["importance"][0]
            table(f"Importancia por permutación de grupos de variables ({ex['model']}).", ["Variable", "Δ RMSE", "DE"], rows,
                  tri(f"La variable más influyente es {top['group']} (Δ RMSE = {_f(top['importance'], 5)}).", " ".join(ex["interpretation"][:2]),
                      " ".join(ex["limits"][:2])))
            fig(figs.f_importance(ex, fig_dir / f"fig_importance_{ex['model']}.png"), f"Importancia por permutación y curvas de fidelidad ({ex['model']}).")
            fig(figs.f_attention(ex, fig_dir / f"fig_attention_{ex['model']}.png"), "Mapa de atención del LSTM-Attention.")
            fig(figs.f_masks(ex, fig_dir / f"fig_masks_{ex['model']}.png"), f"Máscaras de estrés observado y alerta predicha a t+{ex['masks']['h']} h ({ex['model']}).")

    # ---- 6b. Simulacion del riego (Fase 3b) ----
    if sims:
        sim_blocks(sims, fig_dir, blocks, table, fig)

    # ---- 7. Anexo ----
    blocks.append({"t": "h1", "x": "ANEXO: REPRODUCIBILIDAD"})
    table("Entorno y trazabilidad.", ["Elemento", "Valor"], [
        ["Corridas de entrenamiento", ", ".join(r["run_id"] for r in runs)], ["Evaluación", ev["eval_id"]], ["Semilla global", "42"],
        ["Tiempo de entrenamiento (s)", ", ".join(f"{r['model']}: {r['seconds']}" for r in runs)],
        ["RAM pico por modelo (MB)", ", ".join(f"{r['model']}: {r['peak_ram_mb']}" for r in runs)],
        ["Versiones", ", ".join(f"{n} {_ver(n)}" for n in ("numpy", "pandas", "scikit-learn", "xgboost", "optuna", "torch"))],
        ["Provenance", prov], ["Licencia/fuente del dataset", f"{ds_info['source']} / {ds_info['license']}"]],
        tri("Se registran identificadores, semilla, versiones y recursos.", "Permite repetir la corrida.", "No incluye el contenido de los datos."))

    # ---- 8. Valores del manuscrito ----
    blocks.append({"t": "h1", "x": "VALORES PARA EL MANUSCRITO"})
    vals = {"K_pliegues_externos": r0["outer_folds_effective"], "pliegues_internos": 3, "B_bootstrap": 500,
            "ensayos_optuna": {r["model"]: r["trials"] for r in runs}, "friedman": fr, "wilcoxon_holm": wh,
            "diebold_mariano": {h: ev["stats"]["dm"][h] for h in ev["stats"]["dm"]}, "provenance": prov,
            "metodo_explicabilidad": "importancia por permutación (el manuscrito menciona SHAP: ajustar el texto o instalar SHAP)"}
    rows = [["K (pliegues externos efectivos)", str(vals["K_pliegues_externos"])], ["B (réplicas bootstrap)", "500"],
            ["Ensayos Optuna por modelo", ", ".join(f"{k}: {v}" for k, v in vals["ensayos_optuna"].items())]]
    if "lstm_attn" in ev["models"] and "72" in ev["metrics"]["lstm_attn"]:
        c = ev["metrics"]["lstm_attn"]["72"]["rmse_ci95"]
        vals["ic95_rmse_lstm_attn_t72"] = c
        rows.append(["IC95 % bootstrap RMSE LSTM-Attention t+72 h", f"[{_f(c[0])}, {_f(c[1])}] m³ m⁻³"])
    for h, v in fr.items():
        rows.append([f"Friedman t+{h} h", f"χ²F = {_f(v['chi2'], 2)} (gl = {len(ev['models']) - 2}), p = {_f(v['p'], 3)}, {v['blocks']} bloques"])
    for h in ("1", "24", "48", "72"):
        for k, v in ev["stats"]["dm"].get(h, {}).items():
            if "lstm_attn" in k:
                rows.append([f"Diebold-Mariano t+{h} h: {k}", f"{_f(v['stat'], 2)} (p = {_f(v['p'], 3)})"])
    rows.append(["Método de explicabilidad", vals["metodo_explicabilidad"]])
    table("Valores para completar los campos del manuscrito (secciones 2.5, 2.6 y 3.6).", ["Campo", "Valor"], rows,
          tri("Estos son los valores que la app puede aportar a los campos [completar] del manuscrito.", "Reemplazan a los marcadores del texto.",
              "Solo valen si provienen de una corrida con datos reales; con provenance «simulado» son de prueba."))
    rows = []
    for m in ("rf", "xgb", "lstm", "lstm_attn"):
        for h in (1, 24, 48, 72):
            app = ev["metrics"].get(m, {}).get(str(h), {}).get("rmse")
            rows.append([m, f"t+{h}", f"{MS_T1[m][h]:.2f}", "no evaluado" if app is None else f"{100 * app:.2f}",
                         "⚠ sin respaldo de esta app" if app is None else ("⚠ no coincide (>25 %)" if abs(100 * app - MS_T1[m][h]) / MS_T1[m][h] > 0.25 else "similar")])
    table("RMSE de la Tabla 1 del manuscrito frente a los de esta app (% v/v; ×100 respecto de m³ m⁻³).", ["Modelo", "Horizonte", "Manuscrito", "App", "Estado"], rows,
          tri("Las cifras de la Tabla 1 del manuscrito no provienen de ninguna corrida registrada.", "Deben reemplazarse por las de la columna «App» obtenidas con datos reales.",
              "La comparación solo es válida con el mismo dataset y protocolo."))
    if sims:
        vals["simulacion"] = sim_values(sims)
    claims_and_comparison(table, sims)
    return blocks, vals


def build_sim_only(sims, out_dir: Path):
    """Informe solo de simulacion (sin modulos de ML)."""
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    blocks = [{"t": "title", "es": "Resultados de la simulación del riego (balance FAO-56, MPC e híbridos con IA)", "en": "Irrigation simulation results (FAO-56 water balance, MPC and AI hybrids)"},
              {"t": "banner", "x": "Todos los resultados de este informe son SIMULADOS (provenance «simulado»). No deben presentarse como resultados experimentales ni como ahorro medido."}]
    table, fig = _doc(blocks, SRC_SIM)
    sim_blocks(sims, fig_dir, blocks, table, fig)
    blocks.append({"t": "h1", "x": "VALORES PARA EL MANUSCRITO"})
    claims_and_comparison(table, sims)
    return blocks, {"provenance": "simulado", "simulacion": sim_values(sims)}


def _pick(sm, climate="normal", qf=1.0):
    return next((s for s in sm["scenarios"] if s["climate"] == climate and abs(s["quota_factor"] - qf) < 1e-9), None)


def sim_values(sims):
    out = []
    for sm in sims:
        for s in sm["scenarios"]:
            out.append({"sitio": sm["site"]["name"], "cultivo": sm["site"]["crop"], "escenario": s["name"], "provenance": "simulado",
                        "ahorro_pct": {b: {k: v for k, v in s["savings_pct"][b].items() if k in figs.ADV} for b in ("calendario", "etc100", "umbral")},
                        "lectura": s["interpretation"]})
    return out


def sim_blocks(sims, fig_dir, blocks, table, fig):
    blocks.append({"t": "h1", "x": "SIMULACIÓN DEL RIEGO (FAO-56, MPC E HÍBRIDOS)"})
    for si, sm in enumerate(sims):
        site, s, m = sm["site"], sm["soil"], sm["mpc"]
        names = figs.SIM_NAMES
        blocks.append({"t": "h2", "x": f"Sitio: {site['name']} ({site['crop']})"})
        blocks.append({"t": "banner", "x": "Resultados simulados (provenance: simulado). No son ahorro medido."})
        table("Configuración de la simulación.", ["Parámetro", "Valor"], [
            ["Cultivo / eficiencia de riego", f"{site['crop']} / {site['eff']}"], ["Capacidad de campo / marchitez (m³ m⁻³)", f"{_f(s['cc'], 3)} / {_f(s['pmp'], 3)} ({s['source']})"],
            ["TAW / RAW / Zr / p", f"{site['taw_mm']} mm / {site['raw_mm']} mm / {site['zr']} m / {site['p']}"], ["Cuota base (mm/día brutos)", f"{sm['quota_base_mm_day']}"],
            ["Estrategias", ", ".join(names.get(k, k) for k in sm["strategies"])],
            ["MPC", f"horizonte {m['horizon_h']} h, replanifica cada {m['replan_h']} h, AG población {m['pop']} × {m['gens']} generaciones"],
            ["Desajuste del modelo del MPC", f"sesgo Kc {m['kc_bias']}, ruido ETo {m['eto_noise']}, lluvia prevista ×{m['rain_skill']}, ruido sensor {m['sensor_noise']}"],
            ["Sobre-riego del calendario (SUPUESTO)", f"{sm['cal_factor']}"], ["Escenarios", "; ".join(x["name"] for x in sm["scenarios"])]],
            tri("Se simuló un ciclo completo con 4 a 6 estrategias bajo la misma cuota y clima.", "Todas las estrategias comparten suelo, cultivo y cuota diaria.",
                " ".join(sm["caveats"][2:4])), SRC_SIM)
        for sc in sm["scenarios"]:
            st, sav = sc["strategies"], sc["savings_pct"]
            rows = [[names.get(k, k), _f(st[k]["riego_mm"], 0), _f(st[k]["riego_ajustado_mm"], 0), _f(st[k]["percolacion_mm"], 1), _f(st[k]["eta_mm"], 0), _f(st[k]["rendimiento_relativo"], 3), str(st[k]["horas_estres_severo"]),
                     _f(st[k]["costo_bombeo_usd_ha"], 0), "—" if k == "calendario" else _f(sav["calendario"][k], 1), "—" if k == "etc100" else _f(sav["etc100"][k], 1),
                     "—" if k == "umbral" else _f(sav["umbral"][k], 1)] for k in sm["strategies"]]
            table(f"Resultados simulados: {sc['name']} (cuota {sc['quota_mm_day']:.1f} mm/día).",
                  ["Estrategia", "Riego bruto (mm)", "Riego ajustado (mm)", "Percolación (mm)", "ETa (mm)", "Rend. relativo", "Estrés (h)", "Costo bombeo (USD/ha)", "Ahorro ajustado vs calendario (%)", "vs ETc 100 % (%)", "vs umbral (%)"], rows,
                  tri(sc["interpretation"][0] if sc["interpretation"] else "Sin lectura.", "El ahorro frente al calendario depende del sobre-riego supuesto; la referencia exigente es el umbral de humedad.",
                      " ".join(sc["interpretation"][1:])), SRC_SIM)
        rs = sm.get("resumen_condiciones")
        if rs and rs["n"] >= 2 and rs["filas"] and "categoria" in rs["filas"][0]:
            c = rs["conteo"]
            table("Resumen por condición: el MPC frente a la referencia convencional comparable (agua ajustada y rendimiento).",
                  ["Condición", "Referencia", "Resultado", "MPC (mm / rend.)", "Referencia (mm / rend.)", "Δ agua (%)", "Δ rendimiento"],
                  [[f["escenario"], f["referencia"], f["categoria"], f"{f['mpc_mm']:.0f} / {f['mpc_rend']:.3f}", f"{f['ref_mm']:.0f} / {f['ref_rend']:.3f}",
                    _f(f["dif_agua_pct"], 1), f"{f['dif_rend']:+.3f}"] for f in rs["filas"]],
                  tri(f"Frente a la referencia comparable, el MPC resulta mejor en {c['mejor']}, equivalente en {c['equivalente']}, peor en {c['peor']} y de compromiso "
                      f"(ahorra agua pero pierde rendimiento) en {c['compromiso']} de {rs['n']} condiciones.",
                      "Un menor riego con menor cosecha no es un ahorro: es moverse por la misma curva agua-rendimiento.",
                      "Tolerancias: ±0,5 % de agua y ±0,01 de rendimiento relativo; se fijaron antes de ver los resultados y solo cubren al MPC físico."), SRC_SIM)
        first = sm["scenarios"][0]
        fig(figs.f_sim_cum(first, fig_dir / f"fig_sim{si}_riego.png"), f"Riego acumulado por estrategia ({first['name']}).", src_=SRC_SIM)
        fig(figs.f_sim_theta(sm, first, fig_dir / f"fig_sim{si}_humedad.png"), f"Humedad de la zona radicular durante 72 h con los límites CC, MAD y PMP ({first['name']}).", src_=SRC_SIM)
        fig(figs.f_sim_scenarios(sm, fig_dir / f"fig_sim{si}_ahorro.png"), "Ahorro de agua de las estrategias avanzadas por escenario: frente al umbral de humedad (referencia exigente) y frente al calendario (sobre-riego supuesto).", src_=SRC_SIM)
        h = sm.get("hybrids") or {}
        if h:
            rows = []
            if "mpc_lstm" in h:
                i = h["mpc_lstm"]
                rows += [["MPC + LSTM-Attention", "Trayectorias / muestras / épocas", f"{i['n_trayectorias']} / {i['n_train']} / {i['epocas']}"],
                         ["MPC + LSTM-Attention", "Error del modelo físico a 24 h (RMSE; mm)", f"{_f(i['rmse_sin_correccion'], 5)} m³ m⁻³; {_f(i['error_tipico_mm'], 2)} mm"],
                         ["MPC + LSTM-Attention", "RMSE con corrección; mejora", f"{_f(i['rmse_con_lstm'], 5)}; {_f(i['mejora_pct'], 0)} %"]]
            if "xgb_ga" in h:
                i = h["xgb_ga"]
                rows += [["XGBoost + AG", "Planes aleatorios / árboles", f"{i['n_samples']} / {i['trees']}"],
                         ["XGBoost + AG", "R² en validación (θ 3, 24 h; déficit; percolación)", f"{_f(i['r2_validacion']['theta_3h'], 3)}, {_f(i['r2_validacion']['theta_24h'], 3)}; {_f(i['r2_validacion']['deficit'], 3)}; {_f(i['r2_validacion']['percolacion'], 3)}"]]
            table("Entrenamiento de los híbridos con trayectorias simuladas.", ["Híbrido", "Medida", "Valor"], rows,
                  tri("Los modelos de los híbridos se entrenaron con la propia simulación, no con datos medidos.", "Su calidad de ajuste no equivale a utilidad en campo.",
                      "En este mundo simulado la ventaja del LSTM solo puede venir de corregir el desajuste inyectado al MPC físico, y el XGBoost es un sustituto de la física de la simulación."), SRC_SIM)


def sim_ms_rows(sm):
    s = _pick(sm) or sm["scenarios"][0]
    st, sv = s["strategies"], s["savings_pct"]
    pct = lambda a, b: None if not a else 100 * (b - a) / a
    cal, mpc_ = st["calendario"], st["mpc"]
    wue = None if not cal.get("wue_relativo_por_mm") or not mpc_.get("wue_relativo_por_mm") else 100 * (mpc_["wue_relativo_por_mm"] / cal["wue_relativo_por_mm"] - 1)
    tight = _pick(sm, "normal", 0.6)
    why = f"⚠ no comparable: el manuscrito no declara protocolo ni referencia; esto es una simulación (sitio {sm['site']['name']}, {s['name']}, provenance simulado)"
    return [["Ahorro hídrico simulado", "36,8 %", f"MPC vs calendario {_f(sv['calendario']['mpc'], 1)} %; vs ETc 100 % {_f(sv['etc100']['mpc'], 1)} %; vs umbral {_f(sv['umbral']['mpc'], 1)} %", why],
            ["Reducción de percolación profunda", "−44,2 %", f"MPC vs calendario {_f(pct(cal['percolacion_mm'], mpc_['percolacion_mm']), 1)} %; vs umbral {_f(pct(st['umbral']['percolacion_mm'], mpc_['percolacion_mm']), 1)} %", why],
            ["Ganancia de WUE", "+52 %", f"MPC vs calendario {_f(wue, 1)} % (eficiencia relativa por mm)", why],
            ["Costo de bombeo", "−29,7 %", f"MPC vs calendario {_f(pct(cal['costo_bombeo_usd_ha'], mpc_['costo_bombeo_usd_ha']), 1)} % (supuestos de costo propios)", why],
            ["Rendimiento relativo con δ = 0,60", "93,1 %", "no simulado (agregue el escenario normal con cuota 60 %)" if not tight else f"MPC {_f(tight['strategies']['mpc']['rendimiento_relativo'], 3)} (estrés {tight['strategies']['mpc']['horas_estres_severo']} h)", why]]


def claims_and_comparison(table, sims):
    """Comparacion con el manuscrito y lista de cifras sin respaldo (el simulador solo cubre las comparables, y no las respalda)."""
    if sims:
        rows = []
        for sm in sims:
            rows += [[sm["site"]["name"], *r] for r in sim_ms_rows(sm)]
        table("Cifras del manuscrito frente a las de la simulación.", ["Sitio", "Concepto", "Manuscrito", "Simulación (esta app)", "Estado"], rows,
              tri("La app calcula sus propios valores simulados para varios conceptos del manuscrito.", "Ninguno respalda la cifra del manuscrito: no comparten protocolo, referencia ni datos.",
                  "El ahorro MEDIDO (32,4 %) no puede salir de una simulación."), SRC_SIM)
    table("Cifras del manuscrito sin respaldo.", ["Afirmación", "Estado"],
          [[c, ("⚠ la app calcula su propio valor (tabla anterior); NO respalda esta cifra" if (sims and comp) else "⚠ SIN RESPALDO")] for c, comp in MS_CLAIMS],
          tri("Ninguna corrida de esta app produce ahorro medido, latencias de campo, retorno de inversión ni resultados de un ensayo real.", "Esas cifras no pueden citarse como resultado.",
              "El ahorro simulado y el medido deben reportarse por separado y con su provenance."))
