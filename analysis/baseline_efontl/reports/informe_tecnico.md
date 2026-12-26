# Informe técnico del baseline EF-OnTL

Baseline congelado de 10 ejecuciones (5 CartPole-v1 + 5 ALE/MsPacman-v5), semillas `7,21,42,84,123`, configuración original efectiva, 1800 episodios, 5 agentes, TF=200, TS=600, TB=5000, dispositivo `cpu`.
Procedencia completa: `reports/reproducibilidad_baseline.md`, `data/provenance_runs.csv`.

## 1. Aprendizaje por entorno

Las semillas se tratan como unidades experimentales independientes (n=5 por entorno); los episodios dentro de una misma ejecución no se usan como observaciones independientes para inferencia.

### 1.1 Resumen por ejecución

| environment | seed | eval_mean_reward_all | eval_median_reward_all | eval_mean_reward_first200 | eval_mean_reward_last100 | eval_mean_reward_last200 | eval_slope_reward_per_100ep | total_environment_steps |
|---|---|---|---|---|---|---|---|---|
| CartPole | 7 | 128.69 | 35.00 | 21.55 | 465.82 | 427.82 | 25.08 | 1158166 |
| CartPole | 21 | 124.88 | 35.00 | 23.07 | 440.13 | 421.48 | 24.28 | 1123915 |
| CartPole | 42 | 133.71 | 33.00 | 20.94 | 368.37 | 389.96 | 25.52 | 1203417 |
| CartPole | 84 | 109.19 | 33.00 | 21.62 | 341.95 | 361.22 | 20.57 | 982669 |
| CartPole | 123 | 119.59 | 36.00 | 21.61 | 406.64 | 381.36 | 22.47 | 1076277 |
| MsPacman | 7 | 396.87 | 330.00 | 300.10 | 434.94 | 430.53 | 6.74 | 4919526 |
| MsPacman | 21 | 446.76 | 350.00 | 317.41 | 417.80 | 429.41 | 4.81 | 5150090 |
| MsPacman | 42 | 323.02 | 250.00 | 289.38 | 350.40 | 355.68 | 4.25 | 5132534 |
| MsPacman | 84 | 402.92 | 300.00 | 290.64 | 387.32 | 396.94 | 1.76 | 5243618 |
| MsPacman | 123 | 394.91 | 300.00 | 293.97 | 391.98 | 388.70 | 0.47 | 4897622 |

### 1.2 Agregados por entorno (n=5 ejecuciones, IC 95% bootstrap sobre semillas)

| environment | metric | mean | median | std | iqr | ci95_low | ci95_high |
|---|---|---|---|---|---|---|---|
| CartPole | eval_mean_reward_all | 123.21 | 124.88 | 9.39 | 9.10 | 115.46 | 129.94 |
| CartPole | eval_median_reward_all | 34.40 | 35.00 | 1.34 | 2.00 | 33.40 | 35.40 |
| CartPole | eval_mean_reward_last100 | 404.58 | 406.64 | 50.63 | 71.75 | 365.46 | 443.71 |
| CartPole | eval_mean_reward_last200 | 396.37 | 389.96 | 27.93 | 40.12 | 375.02 | 417.71 |
| CartPole | eval_slope_reward_per_100ep | 23.59 | 24.28 | 2.05 | 2.61 | 21.85 | 25.10 |
| CartPole | eval_mean_average_uncertainty_last200 | 5.443e-06 | 5.301e-06 | 4.900e-07 | 5.396e-07 | 5.084e-06 | 5.858e-06 |
| MsPacman | eval_mean_reward_all | 392.90 | 396.87 | 44.45 | 8.01 | 353.38 | 426.80 |
| MsPacman | eval_median_reward_all | 306.00 | 300.00 | 37.82 | 30.00 | 276.00 | 332.05 |
| MsPacman | eval_mean_reward_last100 | 396.49 | 391.98 | 32.25 | 30.48 | 372.20 | 421.23 |
| MsPacman | eval_mean_reward_last200 | 400.25 | 396.94 | 31.22 | 40.71 | 377.03 | 423.36 |
| MsPacman | eval_slope_reward_per_100ep | 3.60 | 4.25 | 2.50 | 3.04 | 1.59 | 5.47 |
| MsPacman | eval_mean_average_uncertainty_last200 | 3.856e-03 | 3.893e-03 | 1.409e-04 | 2.043e-04 | 3.748e-03 | 3.964e-03 |

### 1.3 Rendimiento por agente (últimos 200 episodios; valores por semilla y agente)

| environment | agent_id | mean | median | std |
|---|---|---|---|---|
| CartPole | 0 | 392.04 | 421.01 | 64.70 |
| CartPole | 1 | 368.81 | 367.61 | 81.11 |
| CartPole | 2 | 355.59 | 365.95 | 119.01 |
| CartPole | 3 | 461.55 | 462.29 | 22.83 |
| CartPole | 4 | 403.84 | 413.69 | 72.08 |
| MsPacman | 0 | 402.86 | 461.45 | 95.79 |
| MsPacman | 1 | 469.20 | 462.45 | 139.50 |
| MsPacman | 2 | 389.82 | 351.80 | 164.04 |
| MsPacman | 3 | 388.84 | 390.65 | 110.58 |
| MsPacman | 4 | 350.54 | 341.05 | 79.24 |

## 2. Transferencia: métricas del algoritmo frente a métricas de evaluación

- **Métricas del algoritmo (producidas por EF-OnTL)**: `source_uncertainty`, `estimated_quality_rank` (rango ascendente de incertidumbre; la SS `avg_uncertainty` eligió siempre rango 1 en los 60 eventos aplicados), `algo_available_experiences`, `algo_requested_experiences`, `algo_selected_experiences`, `algo_learned_experiences` (inferidas según la regla original, `learn_from_samples` no devuelve valor), `algo_status`, `algo_source_agent_id`, `algo_selection_count`.
- **Métricas de evaluación (observacionales, NO usadas por la SS)**: `source_recent_reward` (media de los últimos `evaluation_range=5` episodios de cada agente), `source_rank` (rango descendente de recompensa reciente, 1=mejor), `observed_quality_rank`, `rank_gap_observed_minus_estimated` y todas las recompensas de `episodes.csv`.

### 2.1 Eventos y volúmenes

| environment | seed | algo_transfer_event_checks | algo_applied_event_checks | algo_skipped_event_checks | algo_transfer_applications | algo_available_experiences_per_application | algo_requested_experiences_per_application | algo_learned_experiences_total |
|---|---|---|---|---|---|---|---|---|
| CartPole | 7 | 8 | 6 | 2 | 24 | 10000.00 | 5000.00 | 120000.00 |
| CartPole | 21 | 8 | 6 | 2 | 24 | 10000.00 | 5000.00 | 120000.00 |
| CartPole | 42 | 8 | 6 | 2 | 24 | 10000.00 | 5000.00 | 120000.00 |
| CartPole | 84 | 8 | 6 | 2 | 24 | 10000.00 | 5000.00 | 120000.00 |
| CartPole | 123 | 8 | 6 | 2 | 24 | 10000.00 | 5000.00 | 120000.00 |
| MsPacman | 7 | 8 | 6 | 2 | 24 | 10000.00 | 5000.00 | 120000.00 |
| MsPacman | 21 | 8 | 6 | 2 | 24 | 10000.00 | 5000.00 | 120000.00 |
| MsPacman | 42 | 8 | 6 | 2 | 24 | 10000.00 | 5000.00 | 120000.00 |
| MsPacman | 84 | 8 | 6 | 2 | 24 | 10000.00 | 5000.00 | 120000.00 |
| MsPacman | 123 | 8 | 6 | 2 | 24 | 10000.00 | 5000.00 | 120000.00 |

Los 2 chequeos omitidos por entorno y semilla ocurren en eps 200 y 400 (`skipped_no_teacher`, antes de `ep_start_sharing=600`). En los 6 eventos aplicados (eps 600..1600) hay 4 aplicaciones por evento (una por agente destino salvo la fuente): 24 aplicaciones/semilla, 120/entorno, 120,000 experiencias aprendidas inferidas/entorno.

### 2.2 Calidad estimada por SS vs calidad observada

| environment | selecciones | rank_observado_medio | rank_observado_mediana | top1_recompensa_reciente | ultimo_rank_recompensa | brecha_media_observado_menos_estimado | spearman_incertidumbre_recompensa_medio |
|---|---|---|---|---|---|---|---|
| CartPole | 30 | 2.47 | 2.00 | 0.37 | 0.10 | 1.47 | -0.90 |
| MsPacman | 30 | 4.03 | 4.00 | 0.07 | 0.47 | 3.03 | 0.47 |

### 2.3 Frecuencia de selección de fuentes

| algo_source_agent_id | CartPole | MsPacman |
|---|---|---|
| 0 | 4 | 7 |
| 1 | 9 | 9 |
| 2 | 9 | 5 |
| 3 | 4 | 5 |
| 4 | 4 | 4 |

### 2.4 Diferencias descriptivas entre entornos

- CartPole: `source_uncertainty` y `source_recent_reward` presentan correlación de Spearman media de -0.90 (menor incertidumbre se asocia a mayor recompensa); el rango observado medio de la fuente elegida es 2.47 y la recompensa final alcanza el techo de 500 en muchos episodios (mediana 500 en últimos 100/200).
- MsPacman: la correlación de Spearman media es 0.47 (menor incertidumbre se asocia a menor recompensa reciente); el rango observado medio de la fuente elegida es 4.03, con rango 5 como el más frecuente; la recompensa final es más dispersa y sin techo artificial.
- No se agrupan los dos entornos en una sola distribución ni se realizan comparaciones inferenciales entre ellos.
- No se afirma efecto causal de la transferencia sobre el aprendizaje: no existe control sin transferencia.

## 3. Trazabilidad

Todos los CSV agregados conservan `run_id` o `run_ids` y derivan exclusivamente de `<run_id>/episodes.csv`, `<run_id>/source_selection.csv`, `<run_id>/transfer_events.csv` y `<run_id>/run_summary.csv`. Figuras en `figures/*.png` y `figures/*.pdf`; datos de cada figura en `data/fig0*_*.csv` y tablas base en `data/*.csv`.
