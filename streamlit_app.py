"""Motor AP-03 de optimización del riego de precisión en Streamlit.

Expone directamente el motor Python (ingesta/validación, balance hídrico FAO-56,
MPC con algoritmo genético, pronóstico ML CPU, chatbot por voz/texto con OpenAI
y bitácora de auditoría en PostgreSQL/SQLite).
"""
import io
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from app.core.audit import log_audit
from app.core.db import connect, db_backend_info, init_db
from app.core.env import load_dotenv_once
from app.services import ingest, stats
from app.services.synth import make_synthetic
from app.sim import crops, kpi, soil
from app.sim.engine import make_params, simulate
from app.sim.eto import eto_hourly
from app.sim.mpc import mpc_config
from app.sim.run import apply_climate

load_dotenv_once()
init_db()

st.set_page_config(
    page_title="AP-03 · Motor de Riego de Precisión",
    page_icon="🌱",
    layout="wide",
)

TEXT = {
    "es": {
        "title": "AP-03 · Motor de Riego de Precisión (Python + Streamlit)",
        "subtitle": "Balance hídrico FAO-56 · MPC con Algoritmo Genético · Pronóstico ML · Bitácora PostgreSQL/SQLite",
        "warn": "Los resultados conservan su procedencia y trazabilidad.",
        "theme_label": "Modo oscuro",
        "lang_label": "Idioma",
        "db_label": "Base de datos",
        "chat_title": "Chatbot IA (Voz y Texto)",
        "chat_hint": "Ej: 'Modo oscuro', 'Cambia a Inglés', 'Ir al balance hídrico'",
        "voice_label": "Orden por voz (OpenAI GPT-Transcribe)",
        "tabs": ["1. Datos y Validación", "2. Motor FAO-56 y MPC", "3. Motor ML (Pronóstico)", "4. Bitácora de Auditoría"],
        "load_sample": "Cargar conjunto incluido (GitHub)",
        "gen_synth": "Generar serie de datos (240 d)",
        "upload_lbl": "O subir CSV / Parquet propio",
        "dataset_active": "Dataset activo: **{name}** · {rows:,} filas",
        "station_label": "Estación",
        "cleaning_stats": "Bitácora de limpieza y estadística",
        "crop_label": "Cultivo",
        "crop_options": {"tomate": "Tomate", "maiz": "Maíz", "papa": "Papa", "pimiento": "Pimiento"},
        "climate_label": "Escenario climático",
        "climate_options": {
            "normal": "Normal", "seco": "Seco", "humedo": "Húmedo",
            "ola_calor": "Ola de calor", "mas2c": "+2 °C", "arido": "Árido",
        },
        "quota_label": "Factor de cuota hídrica",
        "mpc_mode_label": "Modo MPC",
        "mpc_mode_options": {"fast": "Rápido", "light": "Ligero"},
        "sand_label": "Arena (%)",
        "clay_label": "Arcilla (%)",
        "om_label": "Materia orgánica (%)",
        "latitude_label": "Latitud",
        "simulation_done": "Análisis completado en {elapsed} s (CC={cc:.3f}, MAD={mad:.3f}, PMP={pmp:.3f})",
        "strategy_names": {
            "calendario": "Calendario", "umbral": "Umbral", "etc100": "ETc 100 %", "mpc": "MPC",
        },
        "simulation_columns": {
            "strategy": "Estrategia",
            "irrigation_mm": "Riego total (mm)",
            "adj_irrigation_mm": "Riego ajustado (mm)",
            "percolation_mm": "Percolación (mm)",
            "eta_mm": "ETa (mm)",
            "rel_yield": "Rendimiento relativo",
            "severe_stress_h": "Estrés severo (h)",
            "provenance": "Procedencia",
        },
        "cumulative_irrigation": "Riego acumulado (mm)",
        "root_moisture": "Humedad radicular θ (primeras 168 h)",
        "rmse": "RMSE (24 h)",
        "mae": "MAE (24 h)",
        "r2": "R²",
        "actual": "Observado",
        "forecast": "Pronóstico RF",
        "audit_columns": ["ID", "Fecha / hora", "Actor", "Acción", "Módulo", "Estado", "Resumen"],
        "run_sim": "Ejecutar balance hídrico FAO-56 y MPC",
        "run_ml": "Entrenar y evaluar pronóstico 24 h",
        "refresh_audit": "Actualizar bitácora",
        "download_csv": "Descargar bitácora CSV",
        "openai_unavailable": "OpenAI no está disponible ({error}). La orden reconocida se ejecutó localmente.",
        "openai_local_fallback": "Modo local: OpenAI no respondió. Puedo ejecutar órdenes directas como cambiar el tema o el idioma.",
        "openai_status": "Estado de OpenAI",
        "openai_ready": "Conectado",
        "openai_missing": "Falta OPENAI_API_KEY",
        "voice_key_missing": "Configura OPENAI_API_KEY para transcribir audio con OpenAI.",
        "voice_api_error": "OpenAI respondió con error HTTP {status} al transcribir. Revisa la clave y la cuota.",
        "voice_no_speech": "No se detectó voz en el audio. Intenta grabar de nuevo.",
    },
    "en": {
        "title": "AP-03 · Precision Irrigation Engine (Python + Streamlit)",
        "subtitle": "FAO-56 Water Balance · Genetic Algorithm MPC · ML Forecasting · PostgreSQL/SQLite Audit Log",
        "warn": "Results preserve their source and traceability.",
        "theme_label": "Dark mode",
        "lang_label": "Language",
        "db_label": "Database",
        "chat_title": "AI Chatbot (Voice & Text)",
        "chat_hint": "e.g. 'Dark mode', 'Switch to Spanish', 'Go to water balance'",
        "voice_label": "Voice command (OpenAI GPT-Transcribe)",
        "tabs": ["1. Data & Validation", "2. FAO-56 & MPC Engine", "3. ML Forecast Engine", "4. Audit Log"],
        "load_sample": "Load bundled dataset (GitHub)",
        "gen_synth": "Generate data series (240 d)",
        "upload_lbl": "Or upload your own CSV / Parquet",
        "dataset_active": "Active dataset: **{name}** · {rows:,} rows",
        "station_label": "Station",
        "cleaning_stats": "Cleaning log and statistics",
        "crop_label": "Crop",
        "crop_options": {"tomate": "Tomato", "maiz": "Corn", "papa": "Potato", "pimiento": "Pepper"},
        "climate_label": "Climate scenario",
        "climate_options": {
            "normal": "Normal", "seco": "Dry", "humedo": "Humid",
            "ola_calor": "Heat wave", "mas2c": "+2 °C", "arido": "Arid",
        },
        "quota_label": "Water quota factor",
        "mpc_mode_label": "MPC mode",
        "mpc_mode_options": {"fast": "Fast", "light": "Light"},
        "sand_label": "Sand (%)",
        "clay_label": "Clay (%)",
        "om_label": "Organic matter (%)",
        "latitude_label": "Latitude",
        "simulation_done": "Simulation completed in {elapsed} s (FC={cc:.3f}, MAD={mad:.3f}, PWP={pmp:.3f})",
        "strategy_names": {
            "calendario": "Calendar", "umbral": "Threshold", "etc100": "ETc 100%", "mpc": "MPC",
        },
        "simulation_columns": {
            "strategy": "Strategy",
            "irrigation_mm": "Total irrigation (mm)",
            "adj_irrigation_mm": "Adjusted irrigation (mm)",
            "percolation_mm": "Percolation (mm)",
            "eta_mm": "Actual ET (mm)",
            "rel_yield": "Relative yield",
            "severe_stress_h": "Severe stress (h)",
            "provenance": "Provenance",
        },
        "cumulative_irrigation": "Cumulative irrigation (mm)",
        "root_moisture": "Root-zone moisture θ (first 168 h)",
        "rmse": "RMSE (24 h)",
        "mae": "MAE (24 h)",
        "r2": "R²",
        "actual": "Observed",
        "forecast": "RF forecast",
        "audit_columns": ["ID", "Timestamp", "Actor", "Action", "Module", "Status", "Summary"],
        "run_sim": "Run FAO-56 & MPC simulation",
        "run_ml": "Train & evaluate 24h forecast",
        "refresh_audit": "Refresh audit log",
        "download_csv": "Download audit CSV",
        "openai_unavailable": "OpenAI is unavailable ({error}). The recognized command was executed locally.",
        "openai_local_fallback": "Local mode: OpenAI did not respond. I can still execute direct theme and language commands.",
        "openai_status": "OpenAI status",
        "openai_ready": "Connected",
        "openai_missing": "OPENAI_API_KEY is missing",
        "voice_key_missing": "Set OPENAI_API_KEY to transcribe audio with OpenAI.",
        "voice_api_error": "OpenAI returned HTTP {status} while transcribing. Check the API key and quota.",
        "voice_no_speech": "No speech was detected. Try recording again.",
    },
}

if "st_theme" not in st.session_state:
    st.session_state.st_theme = "light"
if "st_lang" not in st.session_state:
    st.session_state.st_lang = "es"
if "st_chat" not in st.session_state:
    st.session_state.st_chat = []
if "st_df" not in st.session_state:
    st.session_state.st_df = None
    st.session_state.st_ds_name = None


def _apply_theme_css(mode: str) -> None:
    if mode == "dark":
        palette = {
            "bg": "#151a17",
            "surface": "#1d2420",
            "muted_surface": "#232b26",
            "border": "#343e37",
            "text": "#e7eae6",
            "muted": "#a4aea6",
            "primary": "#91aa98",
            "primary_text": "#17211b",
        }
    else:
        palette = {
            "bg": "#f5f6f4",
            "surface": "#ffffff",
            "muted_surface": "#f0f2ef",
            "border": "#dce2dc",
            "text": "#202a25",
            "muted": "#65736b",
            "primary": "#496b5a",
            "primary_text": "#ffffff",
        }

    css = """
    <style>
    [data-testid="stAppViewContainer"] { background: __BG__; color: __TEXT__; }
    [data-testid="stHeader"] { background: transparent; }
    section[data-testid="stSidebar"] {
      background: __SURFACE__;
      border-right: 1px solid __BORDER__;
      color: __TEXT__;
    }
    .block-container { max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem; }
    h1, h2, h3 { color: __TEXT__; letter-spacing: -0.025em; }
    p, label, .stCaption { color: __MUTED__; }
    div[data-testid="stMetric"] {
      background: __SURFACE__;
      border: 1px solid __BORDER__;
      border-radius: 12px;
      padding: 1rem 1.1rem;
    }
    div[data-testid="stMetricLabel"] { color: __MUTED__; }
    div[data-testid="stMetricValue"] { color: __PRIMARY__; }
    .stTabs [data-baseweb="tab-list"] { gap: .35rem; border-bottom: 1px solid __BORDER__; }
    .stTabs button[data-baseweb="tab"] {
      color: __MUTED__;
      border-radius: 8px 8px 0 0;
      padding: .65rem .9rem;
    }
    .stTabs button[aria-selected="true"] {
      color: __PRIMARY__ !important;
      border-bottom-color: __PRIMARY__ !important;
    }
    div[data-baseweb="select"] > div, input, textarea {
      background: __SURFACE__ !important;
      border-color: __BORDER__ !important;
      border-radius: 8px !important;
      color: __TEXT__ !important;
    }
    .stButton button, [data-testid="stDownloadButton"] button {
      background: __PRIMARY__;
      border: 1px solid __PRIMARY__;
      border-radius: 8px;
      color: __PRIMARY_TEXT__;
      font-weight: 600;
      transition: filter .15s ease, box-shadow .15s ease;
    }
    .stButton button:hover, [data-testid="stDownloadButton"] button:hover {
      filter: brightness(.94);
      box-shadow: 0 3px 10px rgba(32, 42, 37, .1);
    }
    [data-testid="stFileUploaderDropzone"] {
      background: __MUTED_SURFACE__;
      border: 1px dashed __BORDER__;
      border-radius: 10px;
    }
    [data-testid="stAlert"] { border-radius: 10px; }
    [data-testid="stDataFrame"], [data-testid="stTable"] {
      border: 1px solid __BORDER__;
      border-radius: 10px;
      overflow: hidden;
    }
    </style>
    """
    for token, value in palette.items():
        css = css.replace(f"__{token.upper()}__", value)
    st.markdown(css, unsafe_allow_html=True)


def _process_chat_command(prompt: str) -> str:
    """Usa OpenAI API si OPENAI_API_KEY existe; si no, aplica parser local de comandos."""
    from app.api.chat import SYSTEM_PROMPT, TOOLS, _actions_from_tool_calls, _fallback_parse_commands, _fallback_reply

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
    actions = _fallback_parse_commands(prompt)
    reply = ""
    used_openai = False
    api_error = None

    if api_key:
        import httpx

        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        messages = [
            {"role": "system", "content": f"{SYSTEM_PROMPT}\nIdioma={st.session_state.st_lang}, tema={st.session_state.st_theme}."},
            {"role": "user", "content": prompt},
        ]
        try:
            r = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers=headers,
                json={"model": model, "messages": messages, "tools": TOOLS, "tool_choice": "auto", "temperature": 0.2},
                timeout=25.0,
            )
            if r.status_code >= 400:
                api_error = f"HTTP {r.status_code}"
            else:
                used_openai = True
                ch = r.json()["choices"][0]["message"]
                actions = _actions_from_tool_calls(prompt, ch.get("tool_calls") or [])
                reply = ch.get("content") or _fallback_reply(actions, st.session_state.st_lang)
        except (httpx.HTTPError, json.JSONDecodeError) as exc:
            api_error = type(exc).__name__

    if not used_openai:
        if api_error and not actions:
            reply = TEXT[st.session_state.st_lang]["openai_local_fallback"]
        else:
            reply = _fallback_reply(actions, st.session_state.st_lang)
    if api_error:
        reply = f"{reply}\n{TEXT[st.session_state.st_lang]['openai_unavailable'].format(error=api_error)}"

    for a in actions:
        if a["type"] == "set_theme":
            st.session_state.st_theme = a["value"]
        elif a["type"] == "set_language":
            st.session_state.st_lang = a["value"]

    log_audit(
        action="STREAMLIT_CHAT_COMMAND" if actions else "STREAMLIT_CHAT",
        module="streamlit",
        actor="chatbot",
        summary=prompt[:200],
        details={"actions": actions, "used_openai": used_openai},
    )
    return reply


# --- Sidebar ---
with st.sidebar:
    lang_choice = st.radio(
        TEXT[st.session_state.st_lang]["lang_label"],
        options=["es", "en"],
        index=0 if st.session_state.st_lang == "es" else 1,
        horizontal=True,
        format_func=lambda value: "Español" if value == "es" else "English",
    )
    if lang_choice != st.session_state.st_lang:
        st.session_state.st_lang = lang_choice
        log_audit("LANG_CHANGE", "streamlit", f"Streamlit language -> {lang_choice}", {"language": lang_choice})
        st.rerun()

    t = TEXT[st.session_state.st_lang]
    dark_on = st.toggle(t["theme_label"], value=(st.session_state.st_theme == "dark"))
    next_theme = "dark" if dark_on else "light"
    if next_theme != st.session_state.st_theme:
        st.session_state.st_theme = next_theme
        log_audit("THEME_CHANGE", "streamlit", f"Streamlit theme -> {next_theme}", {"theme": next_theme})
        st.rerun()

    db_info = db_backend_info()
    st.caption(f"{t['db_label']}: **{db_info['engine'].upper()}**")
    openai_ready = bool(os.environ.get("OPENAI_API_KEY", "").strip())
    st.caption(f"{t['openai_status']}: **{t['openai_ready'] if openai_ready else t['openai_missing']}**")
    st.divider()

    st.subheader(t["chat_title"])
    st.caption(t["chat_hint"])

    if hasattr(st, "audio_input"):
        audio_val = st.audio_input(t["voice_label"])
        if audio_val is not None:
            raw_audio = audio_val.getvalue()
            audio_sig = hash(raw_audio)
            if st.session_state.get("last_audio_sig") != audio_sig:
                st.session_state.last_audio_sig = audio_sig
                if not openai_ready:
                    st.error(t["voice_key_missing"])
                else:
                    import httpx

                    try:
                        r = httpx.post(
                            "https://api.openai.com/v1/audio/transcriptions",
                            headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY'].strip()}"},
                            files={"file": ("voice.wav", raw_audio, "audio/wav")},
                            data={"model": "gpt-transcribe", "languages[]": st.session_state.st_lang},
                            timeout=30.0,
                        )
                        if r.status_code >= 400:
                            st.error(t["voice_api_error"].format(status=r.status_code))
                        else:
                            txt = r.json().get("text", "").strip()
                            if not txt:
                                st.warning(t["voice_no_speech"])
                            else:
                                rep = _process_chat_command(txt)
                                st.session_state.st_chat.append(("user", txt))
                                st.session_state.st_chat.append(("assistant", rep))
                                st.rerun()
                    except (httpx.HTTPError, json.JSONDecodeError) as exc:
                        st.error(t["openai_unavailable"].format(error=type(exc).__name__))

    for role, msg in st.session_state.st_chat[-6:]:
        st.chat_message(role).write(msg)

    chat_prompt = st.chat_input(t["chat_hint"])
    if chat_prompt:
        rep = _process_chat_command(chat_prompt)
        st.session_state.st_chat.append(("user", chat_prompt))
        st.session_state.st_chat.append(("assistant", rep))
        st.rerun()

_apply_theme_css(st.session_state.st_theme)
t = TEXT[st.session_state.st_lang]

st.title(t["title"])
st.caption(t["subtitle"])
st.warning(t["warn"])

tab1, tab2, tab3, tab4 = st.tabs(t["tabs"])

# --- Tab 1: Data & Validation ---
with tab1:
    c1, c2 = st.columns(2)
    with c1:
        if st.button(t["load_sample"], type="primary"):
            sample_p = Path("datasets/ap03_irrigation_sample.csv")
            if sample_p.is_file():
                raw_df = pd.read_csv(sample_p)
                clean_df, clean_log = ingest.clean_and_standardize(raw_df)
                st.session_state.st_df = clean_df
                st.session_state.st_ds_name = "AP03-Conjunto-GitHub"
                st.session_state.st_clean_log = clean_log
                log_audit("STREAMLIT_LOAD_SAMPLE", "streamlit", f"Loaded {len(clean_df)} rows from sample CSV")
    with c2:
        if st.button(t["gen_synth"]):
            clean_df, clean_log = ingest.clean_and_standardize(make_synthetic(n_days=240, stations=2, seed=42))
            st.session_state.st_df = clean_df
            st.session_state.st_ds_name = "SERIE-240d"
            st.session_state.st_clean_log = clean_log
            log_audit("STREAMLIT_GEN_SYNTH", "streamlit", f"Generated {len(clean_df)} synthetic rows")

    up = st.file_uploader(t["upload_lbl"], type=["csv", "parquet"])
    if up is not None:
        raw_df = ingest.read_table(up.getvalue(), up.name)
        errs = ingest.validate_schema(raw_df)
        if errs:
            st.error("; ".join(errs))
        else:
            clean_df, clean_log = ingest.clean_and_standardize(raw_df)
            st.session_state.st_df = clean_df
            st.session_state.st_ds_name = up.name
            st.session_state.st_clean_log = clean_log
            log_audit("STREAMLIT_UPLOAD", "streamlit", f"Uploaded {up.name} ({len(clean_df)} rows)")

    if st.session_state.st_df is not None:
        df_cur = st.session_state.st_df
        st.success(t["dataset_active"].format(name=st.session_state.st_ds_name, rows=len(df_cur)))
        st.dataframe(df_cur.head(50), use_container_width=True)
        station_sel = st.selectbox(t["station_label"], sorted(df_cur["station"].unique()))
        sub = df_cur[df_cur["station"] == station_sel].sort_values("timestamp").set_index("timestamp")
        st.line_chart(sub[["sm_10", "sm_30", "sm_60"]].iloc[:500])
        with st.expander(t["cleaning_stats"]):
            st.json(st.session_state.get("st_clean_log", {}))
            st.json(stats.describe(df_cur))

# --- Tab 2: FAO-56 & MPC Engine ---
with tab2:
    if st.session_state.st_df is None:
        sample_p = Path("datasets/ap03_irrigation_sample.csv")
        if sample_p.is_file():
            df_auto, _ = ingest.clean_and_standardize(pd.read_csv(sample_p))
            st.session_state.st_df = df_auto
            st.session_state.st_ds_name = "AP03-Conjunto-GitHub"

    col_a, col_b, col_c, col_d = st.columns(4)
    crop_sel = col_a.selectbox(
        t["crop_label"], list(crops.CROPS.keys()),
        format_func=lambda value: t["crop_options"].get(value, value),
    )
    climate_values = ["normal", "seco", "humedo", "ola_calor", "mas2c", "arido"]
    clim_sel = col_b.selectbox(
        t["climate_label"], climate_values,
        format_func=lambda value: t["climate_options"].get(value, value),
    )
    quota_factor = col_c.slider(t["quota_label"], 0.4, 1.2, 0.8, 0.1)
    mpc_mode = col_d.selectbox(
        t["mpc_mode_label"], ["fast", "light"],
        format_func=lambda value: t["mpc_mode_options"].get(value, value),
    )

    col_s1, col_s2, col_s3, col_s4 = st.columns(4)
    sand = col_s1.number_input(t["sand_label"], 0.0, 95.0, 40.0)
    clay = col_s2.number_input(t["clay_label"], 0.0, 95.0, 20.0)
    om = col_s3.number_input(t["om_label"], 0.0, 12.0, 1.5)
    lat = col_s4.number_input(t["latitude_label"], -60.0, 60.0, -14.1)

    if st.button(t["run_sim"], type="primary") and st.session_state.st_df is not None:
        t0 = time.time()
        df_s = st.session_state.st_df
        st_code = sorted(df_s["station"].unique())[0]
        d = df_s[df_s["station"] == st_code].sort_values("timestamp").reset_index(drop=True)
        n_hours = min(len(d), crops.season_days(crop_sel) * 24)
        d = d.iloc[:n_hours].copy()
        eto_arr = eto_hourly(d, lat)
        pr_arr = d["PRECTOT"].fillna(0.0).clip(lower=0).to_numpy(float)
        eto_scn, pr_scn = apply_climate(clim_sel, eto_arr, pr_arr)

        sr = soil.saxton_rawls(sand, clay, om)
        zr = crops.default_zr(crop_sel)
        p_dep = crops.CROPS[crop_sel]["p"]
        ky = crops.CROPS[crop_sel]["ky"]
        par = make_params(sr["theta_fc"], sr["theta_pmp"], p_dep, zr, eff=0.9)
        kc = crops.kc_series(crop_sel, n_hours)
        clim_dict = {"ts": pd.to_datetime(d["timestamp"]), "eto": eto_scn, "pr": pr_scn}
        quota_base = float((kc * eto_scn).sum() / (n_hours / 24.0) * 1.15 / 0.9)
        quota_mm = quota_base * quota_factor
        mpc_cfg = mpc_config(mpc_mode)

        rows_kpi = []
        theta_df = pd.DataFrame()
        cum_df = pd.DataFrame()
        for strat in ("calendario", "umbral", "etc100", "mpc"):
            rec = simulate(strat, clim_dict, kc, par, quota_mm, mpc=mpc_cfg if strat == "mpc" else None, seed=42)
            k = kpi.kpis(rec, par, ky)
            rows_kpi.append({
                "strategy": strat,
                "irrigation_mm": round(k["riego_mm"], 1),
                "adj_irrigation_mm": round(k["riego_ajustado_mm"], 1),
                "percolation_mm": round(k["percolacion_mm"], 1),
                "eta_mm": round(k["eta_mm"], 1),
                "rel_yield": round(k["rendimiento_relativo"], 3),
                "severe_stress_h": k["horas_estres_severo"],
                "provenance": k["provenance"],
            })
            theta_df[strat] = rec["theta"][:168]
            cum_df[strat] = np.cumsum(rec["u"])

        elapsed = round(time.time() - t0, 2)
        log_audit("STREAMLIT_SIM_RUN", "streamlit", f"FAO-56 + MPC ({crop_sel}, {clim_sel}, q={quota_factor}) en {elapsed}s")
        st.success(t["simulation_done"].format(
            elapsed=elapsed,
            cc=sr["theta_fc"],
            mad=par["mad"],
            pmp=sr["theta_pmp"],
        ))
        results_df = pd.DataFrame(rows_kpi)
        results_df["strategy"] = results_df["strategy"].map(t["strategy_names"])
        st.dataframe(results_df.rename(columns=t["simulation_columns"]), use_container_width=True)
        c_ch1, c_ch2 = st.columns(2)
        c_ch1.subheader(t["cumulative_irrigation"])
        c_ch1.line_chart(cum_df)
        c_ch2.subheader(t["root_moisture"])
        c_ch2.line_chart(theta_df)

# --- Tab 3: ML Forecast Engine ---
with tab3:
    if st.button(t["run_ml"], type="primary") and st.session_state.st_df is not None:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

        df_m = st.session_state.st_df
        st_code = sorted(df_m["station"].unique())[0]
        d = df_m[df_m["station"] == st_code].sort_values("timestamp").reset_index(drop=True).dropna()
        feats = ["sm_10", "sm_30", "T2M", "RH2M", "WS2M", "PRECTOT", "SWDOWN"]
        horizon = 24
        X = d[feats].iloc[:-horizon].to_numpy(np.float32)
        y = d["sm_10"].iloc[horizon:].to_numpy(np.float32)
        split = int(len(X) * 0.8)
        X_tr, X_te = X[:split], X[split:]
        y_tr, y_te = y[:split], y[split:]
        rf = RandomForestRegressor(n_estimators=60, max_depth=10, random_state=42, n_jobs=2)
        rf.fit(X_tr, y_tr)
        pred = rf.predict(X_te)
        rmse = float(np.sqrt(mean_squared_error(y_te, pred)))
        mae = float(mean_absolute_error(y_te, pred))
        r2 = float(r2_score(y_te, pred))
        log_audit("STREAMLIT_ML_TRAIN", "streamlit", f"RF 24h RMSE={rmse:.4f}, R2={r2:.3f}")
        m1, m2, m3 = st.columns(3)
        m1.metric(t["rmse"], f"{rmse:.4f} m³/m³")
        m2.metric(t["mae"], f"{mae:.4f} m³/m³")
        m3.metric(t["r2"], f"{r2:.3f}")
        comp = pd.DataFrame({t["actual"]: y_te[:200], t["forecast"]: pred[:200]})
        st.line_chart(comp)

# --- Tab 4: Audit Log ---
with tab4:
    if st.button(t["refresh_audit"]):
        st.rerun()
    con = connect()
    audit_rows = con.execute(
        "SELECT id, timestamp, actor, action, module, status, summary FROM audit_logs ORDER BY id DESC LIMIT 200"
    ).fetchall()
    con.close()
    audit_df = pd.DataFrame(audit_rows, columns=t["audit_columns"])
    st.dataframe(audit_df, use_container_width=True)
    st.download_button(t["download_csv"], data=audit_df.to_csv(index=False).encode("utf-8"), file_name="audit_log.csv", mime="text/csv")
