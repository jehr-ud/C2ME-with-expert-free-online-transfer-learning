# Reproducibilidad del baseline EF-OnTL

## 1. Alcance y procedencia

- Repositorio: `/Users/jorge/Documents/work-in-cloud/UD/PhD/C2ME-with-expert-free-online-transfer-learning`
- Referencia original: `f0f93dd6c0a1326589e28ade50a3493f3b1b6da3`
- Commit de ejecución: `7c8658b22976421bef21c8494b114b00eb462bbf` (rama `feature/c2me`)
- Estado Git durante los experimentos: `git_dirty=True`, `git_diff_hash` variable por ejecución (9 valores distintos en 10 runs); valor actual `01a7a843306f6e36b965565f42f2a9da6a62e02afbae8056d7313a94d53882ef`.
- Configuraciones efectivas idénticas a la referencia tras ignorar `protocol=none`: True.
- Dispositivo de ejecución: `cpu` en los 10 runs (`cuda=False`; `mps=True` disponible pero no seleccionado por el código).
- Orden secuencial verificado por `start_time`/`end_time` sin traslapes entre los 10 `run_id`.

## 2. Los diez run_id

| run_id | environment | seed | status | start_time | end_time | wall_clock_seconds | config_name | config_sha256 | git_diff_hash_at_run_start |
|---|---|---|---|---|---|---|---|---|---|
| CartPole-v1_EF-OnTL_seed7_cart-pole_params_json_20261224T015512Z | CartPole-v1 | 7 | completed | 2026-12-24T01:55:12.895443+00:00 | 2026-12-24T02:14:08.193713+00:00 | 1135.432585 | cart-pole_params.json | 5789d71a5416babfea3c3a0900706c5c0344c5896209071642eeaff8cda55522 | 7ee45b1154b0183c2e959229e75fdbe2fbd7387ba8255444c5e064fac16a68bb |
| CartPole-v1_EF-OnTL_seed21_cart-pole_params_json_20261224T031139Z | CartPole-v1 | 21 | completed | 2026-12-24T03:11:39.466641+00:00 | 2026-12-24T03:30:41.332614+00:00 | 1142.01705 | cart-pole_params.json | 5789d71a5416babfea3c3a0900706c5c0344c5896209071642eeaff8cda55522 | 7ee45b1154b0183c2e959229e75fdbe2fbd7387ba8255444c5e064fac16a68bb |
| CartPole-v1_EF-OnTL_seed42_cart-pole_params_json_20261224T033043Z | CartPole-v1 | 42 | completed | 2026-12-24T03:30:44.064129+00:00 | 2026-12-24T03:50:40.595993+00:00 | 1196.695148 | cart-pole_params.json | 5789d71a5416babfea3c3a0900706c5c0344c5896209071642eeaff8cda55522 | fb380a14035c60e9a7041ce2bb04720691acfb497afe63b612d97a24abba4ede |
| CartPole-v1_EF-OnTL_seed84_cart-pole_params_json_20261224T035042Z | CartPole-v1 | 84 | completed | 2026-12-24T03:50:42.381846+00:00 | 2026-12-24T04:06:10.245999+00:00 | 928.0642 | cart-pole_params.json | 5789d71a5416babfea3c3a0900706c5c0344c5896209071642eeaff8cda55522 | 9f4254c2917726462bddd5ef203e20abb0e6f0938ba9068f467a455ec2d7456c |
| CartPole-v1_EF-OnTL_seed123_cart-pole_params_json_20261224T040611Z | CartPole-v1 | 123 | completed | 2026-12-24T04:06:11.975767+00:00 | 2026-12-24T04:23:37.319591+00:00 | 1045.530854 | cart-pole_params.json | 5789d71a5416babfea3c3a0900706c5c0344c5896209071642eeaff8cda55522 | aa181ac8bd0dfa25ccaca8d7366f02d59cf9b597fa2b8bf3c6520548a8245cdd |
| ALE_MsPacman-v5_EF-OnTL_seed7_pacman_params_json_20261224T042956Z | ALE/MsPacman-v5 | 7 | completed | 2026-12-24T04:29:56.277741+00:00 | 2026-12-24T06:00:30.235042+00:00 | 5434.155451 | pacman_params.json | 13f3be064f7e1848663de814a5fe824cc4215855cf35e2e119c0e390e1ebda6a | 28642165b6a2f827af97cc67ec87388a40d358e42c8df7cd8e7a8fd680008205 |
| ALE_MsPacman-v5_EF-OnTL_seed21_pacman_params_json_20261224T060153Z | ALE/MsPacman-v5 | 21 | completed | 2026-12-24T06:01:53.533068+00:00 | 2026-12-24T07:36:26.459063+00:00 | 5673.117867 | pacman_params.json | 13f3be064f7e1848663de814a5fe824cc4215855cf35e2e119c0e390e1ebda6a | bcd7bc4a3c0a6dece88134ac8740b73af5f2c10c57445a1560ad24418975509c |
| ALE_MsPacman-v5_EF-OnTL_seed42_pacman_params_json_20261224T073627Z | ALE/MsPacman-v5 | 42 | completed | 2026-12-24T07:36:28.104053+00:00 | 2026-12-24T09:09:15.915531+00:00 | 5568.007364 | pacman_params.json | 13f3be064f7e1848663de814a5fe824cc4215855cf35e2e119c0e390e1ebda6a | 6b56550e74661bb06948b128b6505208107aecdaa97459da27729f0b79e22178 |
| ALE_MsPacman-v5_EF-OnTL_seed84_pacman_params_json_20261224T090917Z | ALE/MsPacman-v5 | 84 | completed | 2026-12-24T09:09:17.601802+00:00 | 2026-12-24T10:43:59.818533+00:00 | 5682.421698 | pacman_params.json | 13f3be064f7e1848663de814a5fe824cc4215855cf35e2e119c0e390e1ebda6a | 86006ba740cb45277b4f208898fcbe208d61ae3f69ef1602528f29a84bb10f28 |
| ALE_MsPacman-v5_EF-OnTL_seed123_pacman_params_json_20261224T104401Z | ALE/MsPacman-v5 | 123 | completed | 2026-12-24T10:44:01.505718+00:00 | 2026-12-24T12:12:53.175457+00:00 | 5331.884157 | pacman_params.json | 13f3be064f7e1848663de814a5fe824cc4215855cf35e2e119c0e390e1ebda6a | 3ce9e810a4c7b634f48b88b9cfc8900e19712db8bb0fd8b1403d7d1ed3f4e50a |

## 3. Diferencias respecto a la referencia f0f93dd6

### 3.1 Commit vs referencia (código y configuraciones)

| status | category | count |
|---|---|---|
| A | docs | 1 |
| A | source_script | 11 |
| M | config | 3 |
| M | docs | 2 |
| M | source_script | 4 |
| R097 | source_script | 1 |
| R099 | source_script | 2 |
| R100 | docs | 2 |
| R100 | source_script | 1 |

Tabla completa: `data/source_diff_vs_reference.csv`.

Detalle funcional:

- `agents/dueling_network.py`, `src/transfer_methods/efontl/SARSrnd.py`, `transferBuffer.py`, `transferCoreEngine.py`, `src/utils.py`: cambios cosméticos de ruta de import (`utils` -> `src.utils`), sin alteración de la lógica EF-OnTL.
- `experiments/configs/cart-pole_params.json` y `pacman_params.json`: `0.00001` -> `1e-05` (mismo valor float), añadido `"protocol": "none"` (marcador que desactiva C2ME y se elimina al resolver la config efectiva) y salto de línea final.
- `experiments/configs/pacman_params_random.json`: mismo cambio cosmético de formato/`protocol`.
- `experiments/run_cartpole.py` y `experiments/run_pacman.py`: hook pasivo `EfotlObserver`, sin alteración de decisiones, orden ni estado del algoritmo.
- `src/c2me/*`, `src/transfer_methods/base.py`, `src/transfer_methods/efontl/method.py`: módulos añadidos para fases futuras, no importados por los entrypoints de ejecución.
- `experiments/metrics/*`, `experiments/baseline_runner.py`, `run_experiments_baseline.sh`: instrumentación y orquestación añadidas.
- Documentación y `.gitignore`: `README.md`, `docs/PROJECT_STRUCTURE.md`, renombrados de docs sin impacto en ejecución.

### 3.2 Árbol de trabajo (staged/unstaged)

| status | category | count |
|---|---|---|
| ?? | other | 1 |
| A | generated_results | 294 |
| A | other | 10 |
| A | source_script | 6 |
| D | source_script | 1 |
| M | config | 3 |
| M | docs | 2 |
| M | source_script | 2 |

Tabla completa: `data/git_status_classification.csv`.

## 4. Por qué git_dirty=True y por qué cambia git_diff_hash

- `get_git_dirty` (`experiments/metrics/writers.py:50`) ejecuta `git status --porcelain`; devuelve `True` si hay cualquier cambio rastreado o no rastreado.
- En este repositorio hay 319 entradas en `git status --porcelain`: la mayoría son artefactos generados por experimentos y pruebas (CSV, PNG, `.pth`, logs) añadidos al índice Git, más cambios menores en configs/docs/scripts.
- `get_git_diff_hash` (`experiments/metrics/writers.py:56`) calcula `sha256(git diff + "\n--staged--\n" + git diff --cached)` al inicio de cada ejecución.
- Durante la secuencia, cada run añade/archiva archivos bajo `experiments/results/efontl/` y modifica archivos rastreados (p. ej. `_index.csv` y consolidados), de modo que `git diff` y `git diff --cached` cambian entre inicios de run; por eso se registran 9 valores distintos en 10 runs (coinciden únicamente CartPole 7 y 21, cuando el árbol no cambió entre ambos inicios).
- Esto no implica cambios en el algoritmo: el código fuente EF-OnTL y las configs efectivas permanecen congelados; el hash captura todo el árbol rastreado, incluidos los resultados generados.

## 5. Trazabilidad de artefactos por ejecución

Cada `<run_id>/` contiene `config.resolved.json`, `manifest.json`, `run_summary.csv`, `episodes.csv`, `source_selection.csv`, `transfer_events.csv` y `logs/`. Los hashes SHA-256 de los CSV y logs están en `data/provenance_runs.csv`. Los modelos legacy (5 `.pth` por semilla) y CSV legacy se conservan en las rutas derivadas de `config.experiment` sin modificación; los respaldos de seed 7 de ambos entornos están en `<run_id>/legacy_backup/`.

## 6. Comandos de verificación

```bash
./run_experiments_baseline.sh status all --seeds 7,21,42,84,123
./run_experiments_baseline.sh validate all
./run_experiments_baseline.sh consolidate
.venv/bin/python analysis/baseline_efontl/scripts/audit_provenance.py
.venv/bin/python analysis/baseline_efontl/scripts/analyze_baseline.py
```
