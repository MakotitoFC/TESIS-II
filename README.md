# AP-03 · Motor de optimización del riego de precisión

Motor ligero (CPU, 8 GB de RAM, sin GPU) que integra: carga y validación de datos, pronóstico de humedad del suelo (Random Forest, XGBoost, LSTM, LSTM-Attention) con validación cronológica anidada y Optuna, evaluación estadística, explicabilidad, balance hídrico FAO-56, MPC con algoritmo genético e híbridos con IA, informes (Word, PDF, Excel, figuras a 600 DPI) y las plantillas del artículo en el formato de Ingeniare.

> **Regla central:** toda cifra lleva su *provenance* (`simulado`, `retrospectivo`, `experimental`). Nada de lo que produce el motor con datos sintéticos o simulados es ahorro medido.

## Instalación

```bash
pip install ap03_riego-1.0.0-py3-none-any.whl
pip install torch --index-url https://download.pytorch.org/whl/cpu   # opcional: LSTM y MPC + LSTM
```

Requiere Python 3.11 o superior.

## Uso

```bash
ap03 init --home MI_PROYECTO     # crea la carpeta de trabajo (config.yaml, data/, runs/, entregables/)
ap03 check --home MI_PROYECTO    # autodiagnóstico del entorno
ap03 serve --home MI_PROYECTO    # aplicación web en http://127.0.0.1:8000 (solo local)
ap03 demo --home MI_PROYECTO     # demostración completa con datos sintéticos (unos minutos)
ap03 article --home MI_PROYECTO  # plantilla.docx y plantilla mejorada.docx con las últimas corridas
```

También se puede definir la variable de entorno `AP03_HOME` en lugar de `--home`.

## Flujo en la aplicación web

| Página | Qué hace |
|---|---|
| `/data` | carga CSV/Parquet o descarga NASA POWER; metadata; estadística y validación de grupos |
| `/train` | entrena RF, XGBoost, LSTM o LSTM-Attention (CV anidada 5×3, brechas de 240 h y 72 h) |
| `/eval` | evalúa en la partición de prueba: métricas con IC, ROC/PR, Diebold-Mariano, Friedman, Wilcoxon-Holm |
| `/explain` | importancia por permutación, curvas de fidelidad, atención, máscaras, explicación local |
| `/infer` | pronóstico individual con intervalo conforme, severidad FAO-56, recomendación y explicación |
| `/tune` | estudios Optuna sobre la CV interna; «aplicar» estrecha el espacio de la Fase 2 |
| `/sim` | balance FAO-56, estrategias (calendario, umbral, ETc 100 %, MPC, MPC + LSTM, XGBoost + AG), escenarios |
| `/report` | informe con ML y/o simulaciones (Word, PDF, Excel, figuras 600 DPI) |

## Reglas de diseño

- **Ligero:** un solo proceso, un trabajo a la vez, tope de 2 GB de RAM por trabajo, `float32`, Parquet.
- **Sin fuga temporal:** partición cronológica 70/15/15 con brecha de 240 h; escaladores solo con entrenamiento; la prueba no interviene en la selección.
- **Honestidad:** riego ajustado por el agua almacenada al final del ciclo; cada comparación considera agua **y** rendimiento; el simulado nunca se presenta como medido.
- **Seguridad:** sin claves en código, configuración ni registros; los trabajos corren con un entorno mínimo y módulos en lista blanca.

## Límites conocidos

Balance de una sola capa; los modelos de los híbridos se entrenan con la propia simulación; sin ensayo de campo no existe ahorro medido; con series cortas la brecha de 240 h deja pocas muestras útiles.
