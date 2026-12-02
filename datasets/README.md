# Dataset de Muestra AP-03 (`ap03_irrigation_sample.csv`)

Este archivo contiene el dataset de referencia incluido en el repositorio para pruebas reproducibles del motor **AP-03** (FastAPI, React y Streamlit) y despliegue en GitHub/Vercel/Streamlit Cloud.

- **Archivo:** `datasets/ap03_irrigation_sample.csv`
- **Filas:** 11,520 registros horarios (240 días × 24 horas × 2 estaciones: `SINT-1` y `SINT-2`)
- **Provenance:** `simulado` (generado con `app.services.synth.make_synthetic(n_days=240, stations=2, seed=42)`). Incluye valores faltantes y atípicos intencionales para ejercitar el módulo de limpieza y validación.

## Esquema de columnas

| Columna | Unidad | Descripción |
|---|---|---|
| `timestamp` | ISO-8601 | Marca temporal horaria |
| `station` | texto | Código de estación (`SINT-1`, `SINT-2`) |
| `sm_10` | m³/m³ | Humedad volumétrica del suelo a 10 cm |
| `sm_30` | m³/m³ | Humedad volumétrica del suelo a 30 cm |
| `sm_60` | m³/m³ | Humedad volumétrica del suelo a 60 cm |
| `T2M` | °C | Temperatura del aire a 2 m |
| `RH2M` | % | Humedad relativa a 2 m |
| `WS2M` | m/s | Velocidad del viento a 2 m |
| `PRECTOT` | mm/h | Precipitación horaria |
| `SWDOWN` | W/m² | Radiación solar incidente de onda corta |
