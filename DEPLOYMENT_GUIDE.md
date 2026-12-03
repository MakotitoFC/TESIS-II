# Despliegue en Render: React + FastAPI + PostgreSQL + Streamlit

El Blueprint de [render.yaml](./render.yaml) define dos servicios y una base de datos PostgreSQL:

- `ap03-backend`: API FastAPI que también sirve el frontend React/Vite compilado.
- `ap03-streamlit`: motor Streamlit independiente.
- `ap03-postgres`: base de datos compartida por FastAPI y Streamlit.

El repositorio también incluye `datasets/ap03_irrigation_sample.csv` y su documentación. El dataset está etiquetado como simulado; no debe presentarse como medición de campo.

## 1. Subir los cambios a GitHub

Confirma que el CSV está en el repositorio y no agregues `.env`:

```powershell
git add render.yaml DEPLOYMENT_GUIDE.md app/main.py frontend tests/test_platform_features.py
git commit -m "Integra el frontend React en FastAPI para Render"
git push origin main
```

Agrega por separado los archivos de interfaz que quieras publicar. No uses `git add .` si hay cambios locales ajenos a este despliegue.

## 2. Crear los servicios

1. Inicia sesión en <https://dashboard.render.com/> con GitHub.
2. Selecciona **New → Blueprint**.
3. Conecta `MakotitoFC/TESIS-II`, rama `main`.
4. Revisa los recursos que Render detecta y pulsa **Apply**.
5. Cuando Render lo solicite, introduce una **clave nueva** para `OPENAI_API_KEY` en el backend y, si usas Streamlit, también en ese servicio. No la guardes en GitHub ni en `render.yaml`.

El backend compila React durante el build y sirve la interfaz y la API desde el mismo dominio. Render asignará URLs públicas para estos servicios:

```text
https://ap03-backend.onrender.com
https://ap03-streamlit.onrender.com
```

## 3. Verificar cada servicio

- Frontend React y backend: abre la URL de `ap03-backend`; `/health` debe devolver `{"status":"ok", ...}`. No se requiere un servicio Static Site separado ni configurar `VITE_API_URL` en producción.
- Streamlit: abre la URL de `ap03-streamlit` y prueba cargar el dataset, ejecutar el motor y consultar la bitácora.
- Base de datos: en el resumen de la aplicación, confirma que el motor reportado sea `postgresql`.

El plan gratuito puede suspender servicios inactivos. Si una URL responde `503`, revisa en Render **Events** y **Logs** antes de dar el despliegue por válido.

## 4. Variables y secretos

El Blueprint conecta `DATABASE_URL` a PostgreSQL y fija los modelos de chat, transcripción (`gpt-transcribe`) y voz (`gpt-4o-mini-tts`). Configura `OPENAI_API_KEY` como variable privada del backend; el archivo `.env` local no se publica ni se carga automáticamente en Render. El frontend llama a esa API y nunca debe contener la clave. Si OpenAI devuelve un error de cuota aunque la cuenta tenga saldo, revisa Usage, facturación y el límite del proyecto asociado específicamente a esa clave.

No publiques `.env`, claves de API ni cadenas de conexión en GitHub.
