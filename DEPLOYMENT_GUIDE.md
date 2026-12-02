# Guía de Despliegue Gratuito: GitHub + PostgreSQL + FastAPI + Vercel (React) + Streamlit

Este proyecto está estructurado para desplegar cada capa de forma gratuita manteniendo el **código fuente y el dataset de muestra (`datasets/ap03_irrigation_sample.csv`)** en GitHub:

---

## Paso 1: Subir el código y el dataset a GitHub

1. Crea un repositorio nuevo en GitHub (por ejemplo `ap03-riego-precision`).
2. Verifica que `datasets/ap03_irrigation_sample.csv` (1.8 MB) y `datasets/README.md` existan y **no** estén ignorados por `.gitignore`.
3. Ejecuta en la raíz del proyecto:
   ```bash
   git init
   git add .
   git commit -m "AP-03: React + FastAPI + PostgreSQL + OpenAI Voice/Text Chatbot + Bitacora + Streamlit"
   git branch -M main
   git remote add origin https://github.com/TU_USUARIO/ap03-riego-precision.git
   git push -u origin main
   ```
   > **Nota de seguridad:** `.env` está en `.gitignore`. Nunca subas `OPENAI_API_KEY` ni `DATABASE_URL` al repositorio.

---

## Paso 2: Crear la Base de Datos PostgreSQL gratuita (Neon o Render)

- **Opción A (Neon.tech - recomendado, sin expiración gratuita):**
  1. Inicia sesión en https://neon.tech con tu cuenta de GitHub.
  2. Crea un proyecto (`ap03-riego`) y copia el **Connection String** (`postgresql://usuario:password@ep-xxx.neon.tech/neondb?sslmode=require`).
- **Opción B (Render PostgreSQL):** incluido automáticamente en `render.yaml`.

---

## Paso 3: Desplegar el Backend Python (FastAPI) en Render (plan gratuito)

1. Ve a https://dashboard.render.com e inicia sesión con GitHub.
2. Haz clic en **New + → Web Service** (o **Blueprint** para usar `render.yaml` directamente).
3. Conecta tu repositorio `ap03-riego-precision`:
   - **Runtime:** Python 3
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
4. En **Environment Variables** configura:
   - `DATABASE_URL` = tu URL de PostgreSQL (`postgresql://...`)
   - `OPENAI_API_KEY` = tu clave de OpenAI (`sk-...`)
   - `OPENAI_MODEL` = `gpt-4o-mini`
   - `ALLOWED_ORIGINS` = `*` (o la URL exacta de tu frontend en Vercel cuando la obtengas)
5. Copia la URL pública generada, por ejemplo: `https://ap03-backend.onrender.com`.

---

## Paso 4: Desplegar el Frontend React en Vercel (hosting gratuito)

1. Ve a https://vercel.com e inicia sesión con GitHub.
2. Haz clic en **Add New → Project** e importa tu repositorio `ap03-riego-precision`.
3. En **Configure Project**:
   - **Framework Preset:** `Vite`
   - **Root Directory:** haz clic en *Edit* y selecciona **`frontend`**
   - **Build Command:** `npm run build` (ya definido en `frontend/vercel.json`)
   - **Output Directory:** `dist`
4. En **Environment Variables** agrega:
   - `VITE_API_URL` = `https://ap03-backend.onrender.com` (la URL del Paso 3, sin barra final)
5. Haz clic en **Deploy**. Vercel publicará tu aplicación React en `https://tu-proyecto.vercel.app`.
6. *(Opcional recomendado)* Vuelve a Render y actualiza `ALLOWED_ORIGINS` con `https://tu-proyecto.vercel.app`.

---

## Paso 5: Desplegar el Motor Python en Streamlit Community Cloud (gratuito)

1. Ve a https://share.streamlit.io e inicia sesión con GitHub.
2. Haz clic en **Create app → Deploy a public app from GitHub**.
3. Configura:
   - **Repository:** `TU_USUARIO/ap03-riego-precision`
   - **Branch:** `main`
   - **Main file path:** `streamlit_app.py`
4. Abre **Advanced settings → Secrets** y pega:
   ```toml
   DATABASE_URL = "postgresql://usuario:password@host/bd?sslmode=require"
   OPENAI_API_KEY = "sk-..."
   OPENAI_MODEL = "gpt-4o-mini"
   ```
5. Haz clic en **Deploy**. Tu motor Streamlit quedará publicado y conectado a la misma base PostgreSQL y bitácora de auditoría que React + FastAPI.
