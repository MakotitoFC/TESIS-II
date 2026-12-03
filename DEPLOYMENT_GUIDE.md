# Despliegue en Render: React + FastAPI + PostgreSQL + Streamlit

El Blueprint de [render.yaml](./render.yaml) define tres servicios y una base de datos PostgreSQL:

- `ap03-frontend`: frontend React/Vite como sitio estático.
- `ap03-backend`: API FastAPI y redirección de `/` al frontend.
- `ap03-streamlit`: motor Streamlit independiente.
- `ap03-postgres`: base de datos compartida por FastAPI y Streamlit.

El repositorio también incluye `datasets/ap03_irrigation_sample.csv` y su documentación. El dataset está etiquetado como simulado; no debe presentarse como medición de campo.

## 1. Subir los cambios a GitHub

Confirma que el CSV está en el repositorio y no agregues `.env`:

```powershell
git add render.yaml DEPLOYMENT_GUIDE.md app/main.py
git commit -m "Configura despliegue integrado en Render"
git push origin main
```

Agrega por separado los archivos de interfaz que quieras publicar. No uses `git add .` si hay cambios locales ajenos a este despliegue.

## 2. Crear los servicios

1. Inicia sesión en <https://dashboard.render.com/> con GitHub.
2. Selecciona **New → Blueprint**.
3. Conecta `MakotitoFC/TESIS-II`, rama `main`.
4. Revisa los recursos que Render detecta y pulsa **Apply**.
5. Cuando Render lo solicite, introduce una **clave nueva** para `OPENAI_API_KEY` en los servicios backend y Streamlit. No la guardes en GitHub ni en `render.yaml`.

Render asignará URLs públicas. El Blueprint espera estos dominios:

```text
https://ap03-frontend.onrender.com
https://ap03-backend.onrender.com
https://ap03-streamlit.onrender.com
```

Si Render asigna un dominio diferente, actualiza `VITE_API_URL`, `ALLOWED_ORIGINS` y `FRONTEND_URL` con las URLs reales y vuelve a desplegar.

## 3. Verificar cada servicio

- Frontend React: abre la URL de `ap03-frontend`. El chat, tema e idioma están en la aplicación React.
- Backend: `https://TU-BACKEND.onrender.com/health` debe devolver `{"status":"ok", ...}`; la ruta `/` redirige al frontend.
- Streamlit: abre la URL de `ap03-streamlit` y prueba cargar el dataset, ejecutar el motor y consultar la bitácora.
- Base de datos: en el resumen de la aplicación, confirma que el motor reportado sea `postgresql`.

El plan gratuito puede suspender servicios inactivos. Si una URL responde `503`, revisa en Render **Events** y **Logs** antes de dar el despliegue por válido.

## 4. Variables y secretos

El Blueprint conecta `DATABASE_URL` a PostgreSQL y configura `VITE_API_URL` y CORS para los dominios previstos. Configura una clave de OpenAI nueva en `OPENAI_API_KEY` para habilitar conversación completa y transcripción Whisper. Sin ella, las órdenes directas del chatbot tienen un modo local limitado.

No publiques `.env`, claves de API ni cadenas de conexión en GitHub.
