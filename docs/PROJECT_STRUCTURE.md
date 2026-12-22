# Estructura del proyecto y flujo de reproducción

Este documento explica dónde está cada pieza del estudio. Se separa el **método de transferencia (EF-OnTL)** del **protocolo de comunicación (C2ME)** para poder comparar la evolución (baseline vs. C2ME) sin romper la reproducibilidad.

## 0. Separación conceptual

- **EF-OnTL (método, "qué compartir")**: selección de teacher por incertidumbre RND y filtrado delta-confidence. Propuesto originalmente en https://github.com/acastagn/EF-OnTL. Implementación núcleo: `src/transfer_methods/efontl/transferCoreEngine.py`, `SARSrnd.py`, `transferBuffer.py`. No existen shims de transferencia en la raíz; los scripts importan desde `src`.
- **C2ME (protocolo, "cuándo/cómo compartir")**: capa de comunicación agnóstica al método que coordina el intercambio y registra eventos. Implementación: `src/c2me/` (`protocol.py`, `coordinator.py`).
- **Comparación**: `transfer.protocol = "none"` reproduce el baseline EF-OnTL; `transfer.protocol = "c2me"` ejecuta EF-OnTL sobre C2ME (misma config/seed, cambia solo el protocolo).

## 1. Mapa rápido

| Pregunta | Lugar principal | Qué contiene |
|---|---|---|
| ¿Dónde está el entorno Python? | `.venv/`, `setup_experiments.sh` | Intérprete, dependencias y ROMs de Atari |
| ¿Dónde se definen los entornos Gym? | `experiments/configs/cart-pole_params.json`, `experiments/configs/pacman_params.json` | `CartPole-v1`, `ALE/MsPacman-v5`, episodios, agentes |
| ¿Dónde se crean los entornos? | `experiments/run_cartpole.py`, `experiments/run_pacman.py`, `experiments/eval_agents.py` | `gym.make(...)` para entrenamiento y evaluación |
| ¿Dónde están los experimentos? | `experiments/` | Entrenamiento, plots, evaluación, baselines |
| ¿Dónde está el método de transferencia? | `transferCoreEngine.py`, `SARSrnd.py`, `transferBuffer.py` | Selección de teacher, incertidumbre RND y transferencia |
| ¿Dónde está el agente RL? | `agents/dueling_network.py` | Dueling DDQN con replay priorizado e interfaz EF-OnTL |
| ¿Dónde están los resultados crudos? | `experiments/results/` | CSVs, logs, modelos y gráficas por corrida |
| ¿Dónde están los artefactos del paper? | `results_metrics/` | CSVs/log curados, métricas y figuras |

## 2. Entorno

### Entorno Python local

`setup_experiments.sh` crea y configura:

```text
.venv/
```

Instala `torch`, `numpy`, `pandas`, `gymnasium`, `ale-py`, ROMs de Atari, `matplotlib`, `scipy` y dependencias de análisis.

Para activarlo manualmente:

```bash
source .venv/bin/activate
```

### Entornos de entrenamiento/evaluación

Los nombres y parámetros de los entornos están en:

```text
experiments/configs/cart-pole_params.json   # CartPole-v1
experiments/configs/pacman_params.json      # ALE/MsPacman-v5
```

La creación real del entorno ocurre en:

- `experiments/run_cartpole.py`: `gym.make(ENV_NAME)`.
- `experiments/run_pacman.py`: `gym.make(ENV_NAME, obs_type="ram")`.
- `experiments/eval_agents.py`: reconstruye el entorno para evaluar modelos guardados.

## 3. Experimentos

Punto de entrada recomendado:

```bash
./setup_experiments.sh
./run_experiments.sh all
```

Scripts principales:

```text
experiments/run_cartpole.py              # EF-OnTL en CartPole, seed 42 fija
experiments/run_pacman.py                # EF-OnTL en MsPacman, seed 7 fija
experiments/plot_results.py              # curvas de aprendizaje
experiments/eval_agents.py               # evaluación de modelos .pth
experiments/summary_parameters.py        # resumen de configuración
experiments/testing/                     # baselines y diagnósticos
```

Salidas generadas por los entrenamientos:

```text
experiments/results/cartpole/seed42_efo_tl_results.csv
experiments/results/cartpole/models/seed42/sim_0/agent_*.pth
experiments/results/pacman/efo_tl_results_seed7.csv
experiments/results/pacman/models_seed7/sim_0/agent_*.pth
experiments/seed42_cart-pole.log
experiments/exploration_pacman.log
```

`run_experiments.sh` sincroniza una copia de los CSVs/logs principales en `results_metrics/` para que los scripts del paper lean siempre la última corrida.

## 4. Método de transferencia EF-OnTL/C2ME

Núcleo algorítmico:

```text
src/transfer_methods/efontl/transferCoreEngine.py  # selección de teacher y transferencia de muestras
src/transfer_methods/efontl/SARSrnd.py             # estimador de incertidumbre epistémica SARS-RND
src/transfer_methods/efontl/transferBuffer.py      # buffer con transiciones e incertidumbre
src/utils.py             # utilidades compartidas
agents/dueling_network.py # agente Dueling DDQN que recibe muestras transferidas
```

Flujo resumido:

1. Cada agente entrena de forma concurrente con su propio buffer y su estimador RND.
2. Cada transición se guarda con una incertidumbre en `TransferBuffer`.
3. En cada evento de transferencia, `select_teacher()` elige el teacher, normalmente por menor incertidumbre media.
4. `transfer_higher_delta_confidence()` selecciona las muestras donde el teacher es más seguro que el estudiante.
5. `agent.learn_from_samples()` entrena al estudiante con esas muestras.

Documentación específica:

```text
docs/transfer_methods/efontl/SARS_RND.md
docs/transfer_methods/efontl/TRANSFER_CORE_ENGINE.md
experiments/results/README.md
```

## 5. Resultados y análisis

```text
results_metrics/seed42_efo_tl_results.csv              # CartPole seed 42
results_metrics/efo_tl_results_pacman_seed42.csv       # MsPacman seed 42
results_metrics/efo_tl_results_pacman_seed7.csv        # MsPacman seed 7
results_metrics/random_baseline_pacman_results.csv     # baseline aleatorio
results_metrics/figures_paper/                         # figura 1 del paper
results_metrics/comparison_pacman_vs_cart-pole/        # ranking y correlaciones
```

Comandos de análisis:

```bash
./run_experiments.sh plots
./run_experiments.sh analysis
```

## 6. Decisiones de diseño

No se han movido físicamente los módulos del núcleo porque:

- Los scripts usan imports desde `src` con `sys.path` relativo a la raíz.
- Los CSVs, logs y figuras existentes dependen de rutas concretas.
- Mover archivos ahora podría romper la reproducibilidad del estudio.

Por eso esta mejora se limita a hacer explícita la estructura, separar responsabilidades en la documentación y corregir rutas del orquestador sin cambiar el algoritmo ni los artefactos.
