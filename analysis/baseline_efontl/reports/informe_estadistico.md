# Informe estadístico del baseline EF-OnTL

Unidad de análisis: **ejecución (semilla)**, n=5 por entorno. Los episodios y agentes dentro de una ejecución se agregan primero a un valor por ejecución o por par ejecución-agente antes de aplicar inferencia; nunca se tratan 9000 episodios como 9000 observaciones independientes.
Bootstrap: remuestreo de 5 unidades con reposición, B=10000, semilla `20261226`, IC percentil 95%. Tamaños del efecto: `dz = media(diferencia apareada)/DE(diferencia apareada)` y `gz = dz*(1-3/(4n-1))` (corrección de Hedges para n pequeño).

## 1. Estadísticos descriptivos por entorno

| environment | metric | n_runs | mean | median | std | iqr | ci95_low | ci95_high |
|---|---|---|---|---|---|---|---|---|
| CartPole | eval_mean_reward_all | 5 | 123.21 | 124.88 | 9.39 | 9.10 | 115.46 | 129.94 |
| CartPole | eval_median_reward_all | 5 | 34.40 | 35.00 | 1.34 | 2.00 | 33.40 | 35.40 |
| CartPole | eval_mean_reward_last100 | 5 | 404.58 | 406.64 | 50.63 | 71.75 | 365.46 | 443.71 |
| CartPole | eval_mean_reward_last200 | 5 | 396.37 | 389.96 | 27.93 | 40.12 | 375.02 | 417.71 |
| CartPole | eval_slope_reward_per_100ep | 5 | 23.59 | 24.28 | 2.05 | 2.61 | 21.85 | 25.10 |
| MsPacman | eval_mean_reward_all | 5 | 392.90 | 396.87 | 44.45 | 8.01 | 353.38 | 426.80 |
| MsPacman | eval_median_reward_all | 5 | 306.00 | 300.00 | 37.82 | 30.00 | 276.00 | 332.05 |
| MsPacman | eval_mean_reward_last100 | 5 | 396.49 | 391.98 | 32.25 | 30.48 | 372.20 | 421.23 |
| MsPacman | eval_mean_reward_last200 | 5 | 400.25 | 396.94 | 31.22 | 40.71 | 377.03 | 423.36 |
| MsPacman | eval_slope_reward_per_100ep | 5 | 3.60 | 4.25 | 2.50 | 3.04 | 1.59 | 5.47 |

## 2. Progresión de aprendizaje (últimos 200 vs primeros 200 episodios, apareado por semilla)

| environment | comparison | unit | n | mean_diff | std_diff | ci95_low | ci95_high | cohens_dz | hedges_gz | run_ids |
|---|---|---|---|---|---|---|---|---|---|---|
| CartPole | last200_mean_minus_first200_mean | run | 5 | 374.61 | 27.59 | 353.54 | 395.67 | 13.58 | 11.43 | CartPole-v1_EF-OnTL_seed7_cart-pole_params_json_20261224T015512Z;CartPole-v1_EF-OnTL_seed21_cart-pole_params_json_20261224T031139Z;CartPole-v1_EF-OnTL_seed42_cart-pole_params_json_20261224T033043Z;CartPole-v1_EF-OnTL_seed84_cart-pole_params_json_20261224T035042Z;CartPole-v1_EF-OnTL_seed123_cart-pole_params_json_20261224T040611Z |
| MsPacman | last200_mean_minus_first200_mean | run | 5 | 101.95 | 23.74 | 83.36 | 119.37 | 4.29 | 3.62 | ALE_MsPacman-v5_EF-OnTL_seed7_pacman_params_json_20261224T042956Z;ALE_MsPacman-v5_EF-OnTL_seed21_pacman_params_json_20261224T060153Z;ALE_MsPacman-v5_EF-OnTL_seed42_pacman_params_json_20261224T073627Z;ALE_MsPacman-v5_EF-OnTL_seed84_pacman_params_json_20261224T090917Z;ALE_MsPacman-v5_EF-OnTL_seed123_pacman_params_json_20261224T104401Z |

## 3. Diferencias entre agentes dentro de cada entorno

Cada valor es `media_recompensa_ultimos200_agente - media_recompensa_ultimos200_de_la_misma_ejecucion`, apareado por semilla (la suma de deltas de los 5 agentes en una ejecución es 0).

| environment | agent_id | comparison | unit | n | mean_diff | std_diff | ci95_low | ci95_high | cohens_dz | hedges_gz | run_ids |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CartPole | 0 | agent_last200_minus_run_mean_last200 | run | 5 | -4.33 | 41.17 | -36.23 | 27.57 | -0.11 | -0.09 | CartPole-v1_EF-OnTL_seed7_cart-pole_params_json_20261224T015512Z;CartPole-v1_EF-OnTL_seed21_cart-pole_params_json_20261224T031139Z;CartPole-v1_EF-OnTL_seed42_cart-pole_params_json_20261224T033043Z;CartPole-v1_EF-OnTL_seed84_cart-pole_params_json_20261224T035042Z;CartPole-v1_EF-OnTL_seed123_cart-pole_params_json_20261224T040611Z |
| CartPole | 1 | agent_last200_minus_run_mean_last200 | run | 5 | -27.55 | 68.07 | -82.67 | 24.06 | -0.40 | -0.34 | CartPole-v1_EF-OnTL_seed7_cart-pole_params_json_20261224T015512Z;CartPole-v1_EF-OnTL_seed21_cart-pole_params_json_20261224T031139Z;CartPole-v1_EF-OnTL_seed42_cart-pole_params_json_20261224T033043Z;CartPole-v1_EF-OnTL_seed84_cart-pole_params_json_20261224T035042Z;CartPole-v1_EF-OnTL_seed123_cart-pole_params_json_20261224T040611Z |
| CartPole | 2 | agent_last200_minus_run_mean_last200 | run | 5 | -40.78 | 108.69 | -123.69 | 44.40 | -0.38 | -0.32 | CartPole-v1_EF-OnTL_seed7_cart-pole_params_json_20261224T015512Z;CartPole-v1_EF-OnTL_seed21_cart-pole_params_json_20261224T031139Z;CartPole-v1_EF-OnTL_seed42_cart-pole_params_json_20261224T033043Z;CartPole-v1_EF-OnTL_seed84_cart-pole_params_json_20261224T035042Z;CartPole-v1_EF-OnTL_seed123_cart-pole_params_json_20261224T040611Z |
| CartPole | 3 | agent_last200_minus_run_mean_last200 | run | 5 | 65.19 | 43.16 | 28.75 | 95.95 | 1.51 | 1.27 | CartPole-v1_EF-OnTL_seed7_cart-pole_params_json_20261224T015512Z;CartPole-v1_EF-OnTL_seed21_cart-pole_params_json_20261224T031139Z;CartPole-v1_EF-OnTL_seed42_cart-pole_params_json_20261224T033043Z;CartPole-v1_EF-OnTL_seed84_cart-pole_params_json_20261224T035042Z;CartPole-v1_EF-OnTL_seed123_cart-pole_params_json_20261224T040611Z |
| CartPole | 4 | agent_last200_minus_run_mean_last200 | run | 5 | 7.48 | 82.08 | -60.09 | 64.31 | 0.09 | 0.08 | CartPole-v1_EF-OnTL_seed7_cart-pole_params_json_20261224T015512Z;CartPole-v1_EF-OnTL_seed21_cart-pole_params_json_20261224T031139Z;CartPole-v1_EF-OnTL_seed42_cart-pole_params_json_20261224T033043Z;CartPole-v1_EF-OnTL_seed84_cart-pole_params_json_20261224T035042Z;CartPole-v1_EF-OnTL_seed123_cart-pole_params_json_20261224T040611Z |
| MsPacman | 0 | agent_last200_minus_run_mean_last200 | run | 5 | 2.61 | 100.57 | -82.62 | 71.44 | 0.03 | 0.02 | ALE_MsPacman-v5_EF-OnTL_seed7_pacman_params_json_20261224T042956Z;ALE_MsPacman-v5_EF-OnTL_seed21_pacman_params_json_20261224T060153Z;ALE_MsPacman-v5_EF-OnTL_seed42_pacman_params_json_20261224T073627Z;ALE_MsPacman-v5_EF-OnTL_seed84_pacman_params_json_20261224T090917Z;ALE_MsPacman-v5_EF-OnTL_seed123_pacman_params_json_20261224T104401Z |
| MsPacman | 1 | agent_last200_minus_run_mean_last200 | run | 5 | 68.95 | 135.36 | -40.65 | 171.89 | 0.51 | 0.43 | ALE_MsPacman-v5_EF-OnTL_seed7_pacman_params_json_20261224T042956Z;ALE_MsPacman-v5_EF-OnTL_seed21_pacman_params_json_20261224T060153Z;ALE_MsPacman-v5_EF-OnTL_seed42_pacman_params_json_20261224T073627Z;ALE_MsPacman-v5_EF-OnTL_seed84_pacman_params_json_20261224T090917Z;ALE_MsPacman-v5_EF-OnTL_seed123_pacman_params_json_20261224T104401Z |
| MsPacman | 2 | agent_last200_minus_run_mean_last200 | run | 5 | -10.43 | 166.29 | -141.05 | 120.18 | -0.06 | -0.05 | ALE_MsPacman-v5_EF-OnTL_seed7_pacman_params_json_20261224T042956Z;ALE_MsPacman-v5_EF-OnTL_seed21_pacman_params_json_20261224T060153Z;ALE_MsPacman-v5_EF-OnTL_seed42_pacman_params_json_20261224T073627Z;ALE_MsPacman-v5_EF-OnTL_seed84_pacman_params_json_20261224T090917Z;ALE_MsPacman-v5_EF-OnTL_seed123_pacman_params_json_20261224T104401Z |
| MsPacman | 3 | agent_last200_minus_run_mean_last200 | run | 5 | -11.41 | 102.46 | -79.97 | 81.43 | -0.11 | -0.09 | ALE_MsPacman-v5_EF-OnTL_seed7_pacman_params_json_20261224T042956Z;ALE_MsPacman-v5_EF-OnTL_seed21_pacman_params_json_20261224T060153Z;ALE_MsPacman-v5_EF-OnTL_seed42_pacman_params_json_20261224T073627Z;ALE_MsPacman-v5_EF-OnTL_seed84_pacman_params_json_20261224T090917Z;ALE_MsPacman-v5_EF-OnTL_seed123_pacman_params_json_20261224T104401Z |
| MsPacman | 4 | agent_last200_minus_run_mean_last200 | run | 5 | -49.71 | 50.94 | -85.45 | -5.81 | -0.98 | -0.82 | ALE_MsPacman-v5_EF-OnTL_seed7_pacman_params_json_20261224T042956Z;ALE_MsPacman-v5_EF-OnTL_seed21_pacman_params_json_20261224T060153Z;ALE_MsPacman-v5_EF-OnTL_seed42_pacman_params_json_20261224T073627Z;ALE_MsPacman-v5_EF-OnTL_seed84_pacman_params_json_20261224T090917Z;ALE_MsPacman-v5_EF-OnTL_seed123_pacman_params_json_20261224T104401Z |

## 4. Limitaciones de potencia

- Con n=5 ejecuciones por entorno, el IC 95% bootstrap es amplio y sensible a una sola semilla; la potencia para detectar diferencias modestas es baja.
- `dz`/`gz` cuantifican magnitud, no significancia; no se realizan pruebas de hipótesis con supuestos de normalidad sobre 5 unidades ni se declaran diferencias estadísticamente concluyentes.
- CartPole y MsPacman se analizan por separado: escalas de recompensa, dinámica y techo (500 en CartPole) no son comparables en una distribución común.
- No hay control EF-OnTL sin transferencia; por tanto todo análisis de transferencia es descriptivo y no causal.
