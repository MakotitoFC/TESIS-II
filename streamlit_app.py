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
        "warn": "Regla de provenance: los datos sintéticos o simulados llevan provenance='simulado' y no representan ahorro medido en campo.",
        "theme_label": "Modo oscuro",
        "lang_label": "Idioma / Language",
        "db_label": "Base de datos",
        "chat_title": "Chatbot IA (Voz y Texto)",
        "chat_hint": "Ej: 'Modo oscuro', 'Cambia a Inglés', 'Ir a simulación'",
        "voice_label": "Orden por voz (OpenAI Whisper)",
        "tabs": ["1. Datos y Validación", "2. Motor FAO-56 y MPC", "3. Motor ML (Pronóstico)", "4. Bitácora de Auditoría"],
        "load_sample": "Cargar dataset de muestra (GitHub)",
        "gen_synth": "Generar datos sintéticos (240 d)",
        "upload_lbl": "O subir CSV / Parquet propio",
        "run_sim": "Ejecutar simulación FAO-56 y MPC",
        "run_ml": "Entrenar y evaluar pronóstico 24 h",
        "refresh_audit": "Actualizar bitácora",
        "download_csv": "Descargar bitácora CSV",
    },
    "en": {
        "title": "AP-03 · Precision Irrigation Engine (Python + Streamlit)",
        "subtitle": "FAO-56 Water Balance · Genetic Algorithm MPC · ML Forecasting · PostgreSQL/SQLite Audit Log",
        "warn": "Provenance rule: synthetic or simulated outputs carry provenance='simulado' and do not represent measured field savings.",
        "theme_label": "Dark mode",
        "lang_label": "Idioma / Language",
        "db_label": "Database",
        "chat_title": "AI Chatbot (Voice & Text)",
        "chat_hint": "e.g. 'Dark mode', 'Switch to Spanish', 'Go to simulation'",
        "voice_label": "Voice command (OpenAI Whisper)",
        "tabs": ["1. Data & Validation", "2. FAO-56 & MPC Engine", "3. ML Forecast Engine", "4. Audit Log"],
        "load_sample": "Load bundled sample dataset (GitHub)",
        "gen_synth": "Generate synthetic data (240 d)",
        "upload_lbl": "Or upload your own CSV / Parquet",
        "run_sim": "Run FAO-56 & MPC simulation",
        "run_ml": "Train & evaluate 24h forecast",
        "refresh_audit": "Refresh audit log",
        "download_csv": "Download audit CSV",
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
        st.markdown(
            """
            <style>
            .stApp { background-color: #0b1310; color: #e7f2ec; }
            section[data-testid="stSidebar"] { background-color: #121e19; color: #e7f2ec; }
            .stTabs [data-baseweb="tab"] { color: #98b0a3; }
            .stTabs [aria-selected="true"] { color: #2dd4bf !important; }
            </style>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <style>
            .stApp { background-color: #f4f7f5; color: #14221b; }
            section[data-testid="stSidebar"] { background-color: #ffffff; color: #14221b; }
            </style>
            """,
            unsafe_allow_html=True,
        )


def _process_chat_command(prompt: str) -> str:
    """Usa OpenAI API si OPENAI_API_KEY existe; si no, aplica parser local de comandos."""
    from app.api.chat import ALLOWED_ROUTES, SYSTEM_PROMPT, TOOLS, _fallback_parse_commands, _fallback_reply

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
    actions = []
    reply = ""
    used_openai = False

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
            if r.status_code < 400:
                used_openai = True
                ch = r.json()["choices"][0]["message"]
                for tc in ch.get("tool_calls") or []:
                    fn = tc["function"]["name"]
                    args = json.loads(tc["function"].get("arguments") or "{}")
                    if fn == "set_theme" and args.get("theme") in ("light", "dark"):
                        actions.append({"type": "set_theme", "value": args["theme"]})
                    elif fn == "set_language" and args.get("language") in ("es", "en"):
                        actions.append({"type": "set_language", "value": args["language"]})
                    elif fn == "navigate_to" and args.get("route") in ALLOWED_ROUTES:
                        actions.append({"type": "navigate", "value": args["route"]})
                reply = ch.get("content") or _fallback_reply(actions, st.session_state.st_lang)
        except Exception:
            pass

    if not used_openai:
        actions = _fallback_parse_commands(prompt)
        reply = _fallback_reply(actions, st.session_state.st_lang)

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
        "Idioma / Language",
        options=["es", "en"],
        index=0 if st.session_state.st_lang == "es" else 1,
        horizontal=True,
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
    st.divider()

    st.subheader(t["chat_title"])
    st.caption(t["chat_hint"])

    if hasattr(st, "audio_input"):
        audio_val = st.audio_input(t["voice_label"])
        if audio_val is not None and os.environ.get("OPENAI_API_KEY", "").strip():
            import httpx

            raw_audio = audio_val.getvalue()
            audio_sig = hash(raw_audio)
            if st.session_state.get("last_audio_sig") != audio_sig:
                st.session_state.last_audio_sig = audio_sig
                r = httpx.post(
                    "https://api.openai.com/v1/audio/transcriptions",
                    headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY'].strip()}"},
                    files={"file": ("voice.wav", raw_audio, "audio/wav")},
                    data={"model": "whisper-1", "language": st.session_state.st_lang},
                    timeout=30.0,
                )
                if r.status_code < 400:
                    txt = r.json().get("text", "").strip()
                    if txt:
                        rep = _process_chat_command(txt)
                        st.session_state.st_chat.append(("user", txt))
                        st.session_state.st_chat.append(("assistant", rep))
                        st.rerun()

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
                st.session_state.st_ds_name = "AP03-Sample-GitHub"
                st.session_state.st_clean_log = clean_log
                log_audit("STREAMLIT_LOAD_SAMPLE", "streamlit", f"Loaded {len(clean_df)} rows from sample CSV")
    with c2:
        if st.button(t["gen_synth"]):
            clean_df, clean_log = ingest.clean_and_standardize(make_synthetic(n_days=240, stations=2, seed=42))
            st.session_state.st_df = clean_df
            st.session_state.st_ds_name = "SINTETICO-240d"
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
        st.success(f"Dataset activo: **{st.session_state.st_ds_name}** · {len(df_cur):,} filas")
        st.dataframe(df_cur.head(50), use_container_width=True)
        station_sel = st.selectbox("Estación / Station", sorted(df_cur["station"].unique()))
        sub = df_cur[df_cur["station"] == station_sel].sort_values("timestamp").set_index("timestamp")
        st.line_chart(sub[["sm_10", "sm_30", "sm_60"]].iloc[:500])
        with st.expander("Bitácora de limpieza & estadística / Cleaning log & stats"):
            st.json(st.session_state.get("st_clean_log", {}))
            st.json(stats.describe(df_cur))

# --- Tab 2: FAO-56 & MPC Engine ---
with tab2:
    if st.session_state.st_df is None:
        sample_p = Path("datasets/ap03_irrigation_sample.csv")
        if sample_p.is_file():
            df_auto, _ = ingest.clean_and_standardize(pd.read_csv(sample_p))
            st.session_state.st_df = df_auto
            st.session_state.st_ds_name = "AP03-Sample-GitHub"

    col_a, col_b, col_c, col_d = st.columns(4)
    crop_sel = col_a.selectbox("Cultivo / Crop", list(crops.CROPS.keys()))
    clim_sel = col_b.selectbox("Clima / Climate", ["normal", "seco", "humedo", "ola_calor", "mas2c", "arido"])
    quota_factor = col_c.slider("Cuota hídrica / Quota factor", 0.4, 1.2, 0.8, 0.1)
    mpc_mode = col_d.selectbox("Modo MPC", ["fast", "light"])

    col_s1, col_s2, col_s3, col_s4 = st.columns(4)
    sand = col_s1.number_input("Arena % / Sand %", 0.0, 95.0, 40.0)
    clay = col_s2.number_input("Arcilla % / Clay %", 0.0, 95.0, 20.0)
    om = col_s3.number_input("MO % / OM %", 0.0, 12.0, 1.5)
    lat = col_s4.number_input("Latitud", -60.0, 60.0, -14.1)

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
        st.success(f"Simulación completada en {elapsed} s (CC={sr['theta_fc']:.3f}, MAD={par['mad']:.3f}, PMP={sr['theta_pmp']:.3f})")
        st.dataframe(pd.DataFrame(rows_kpi), use_container_width=True)
        c_ch1, c_ch2 = st.columns(2)
        c_ch1.subheader("Riego acumulado (mm)")
        c_ch1.line_chart(cum_df)
        c_ch2.subheader("Humedad radicular θ primeras 168 h")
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
        m1.metric("RMSE (24h)", f"{rmse:.4f} m³/m³")
        m2.metric("MAE (24h)", f"{mae:.4f} m³/m³")
        m3.metric("R²", f"{r2:.3f}")
        comp = pd.DataFrame({"actual": y_te[:200], "pred_rf": pred[:200]})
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
    audit_df = pd.DataFrame(audit_rows, columns=["id", "timestamp", "actor", "action", "module", "status", "summary"])
    st.dataframe(audit_df, use_container_width=True)
    st.download_button(t["download_csv"], data=audit_df.to_csv(index=False).encode("utf-8"), file_name="audit_log.csv", mime="text/csv")
