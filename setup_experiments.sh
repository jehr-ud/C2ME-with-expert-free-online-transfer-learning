#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$ROOT_DIR/.venv"
PYTHON_BIN="${PYTHON_BIN:-}"
TORCH_SPEC="${TORCH_SPEC:-torch>=2.0,<3}"
NUMPY_SPEC="${NUMPY_SPEC:-numpy==1.26.4}"

if [[ -z "$PYTHON_BIN" ]]; then
  for candidate in python3.11 python3.10 python3.12 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
      PYTHON_BIN="$(command -v "$candidate")"
      break
    fi
  done
fi

if [[ -z "$PYTHON_BIN" ]]; then
  echo "No compatible Python interpreter was found."
  echo "You can provide one with: PYTHON_BIN=/path/to/python3.11 ./setup_experiments.sh"
  exit 1
fi

"$PYTHON_BIN" - <<'PY'
import sys
major, minor = sys.version_info[:2]
if major != 3 or minor < 9 or minor > 12:
    raise SystemExit(f"Python {major}.{minor} is not supported; use Python 3.9-3.12")
PY

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

PYTHON="$VENV_DIR/bin/python"

"$PYTHON" -m pip install --upgrade pip setuptools wheel
"$PYTHON" -m pip install --upgrade "$NUMPY_SPEC"
"$PYTHON" -m pip install "$TORCH_SPEC" dill==0.3.7 pandas==2.0.3 scipy matplotlib seaborn
"$PYTHON" -m pip install --force-reinstall --no-deps "pandas==2.0.3"
"$PYTHON" -m pip install "gymnasium[atari]" ale-py autorom
if [[ -x "$VENV_DIR/bin/AutoROM" ]]; then
  "$VENV_DIR/bin/AutoROM" --accept-license
else
  "$PYTHON" -m AutoROM --accept-license
fi

mkdir -p "$ROOT_DIR/experiments/results/cartpole/models/seed42"
mkdir -p "$ROOT_DIR/experiments/results/cartpole/models/sim_0"
mkdir -p "$ROOT_DIR/experiments/results/cartpole/execution_logs"
mkdir -p "$ROOT_DIR/experiments/results/pacman/models_seed7"
mkdir -p "$ROOT_DIR/experiments/results/pacman/seed7/models_seed7/sim_0"
mkdir -p "$ROOT_DIR/experiments/results/pacman/models_seed42"
mkdir -p "$ROOT_DIR/experiments/results/pacman/seed42/models_seed42/sim_0"
mkdir -p "$ROOT_DIR/experiments/results/pacman/execution_logs"
mkdir -p "$ROOT_DIR/experiments/testing/random_baseline_pacman"
mkdir -p "$ROOT_DIR/experiments/testing/results/pacman"
mkdir -p "$ROOT_DIR/results_metrics/figures_paper"

"$PYTHON" - <<'PY'
import ale_py
import gymnasium as gym
import matplotlib
import numpy
import pandas
import scipy
import torch

gym.register_envs(ale_py)

cartpole = gym.make("CartPole-v1")
cartpole.reset(seed=42)
cartpole.close()

pacman = gym.make("ALE/MsPacman-v5", obs_type="ram")
pacman.reset(seed=7)
pacman.close()

print("Environment ready:")
print(f"  python       : {__import__('sys').version.split()[0]}")
print(f"  torch        : {torch.__version__}")
print(f"  numpy        : {numpy.__version__}")
print(f"  pandas       : {pandas.__version__}")
print(f"  gymnasium    : {gym.__version__}")
print(f"  matplotlib   : {matplotlib.__version__}")
print("  CartPole-v1  : OK")
print("  MsPacman-v5  : OK")
PY

echo "Installation completed. Virtual environment: $VENV_DIR"
echo "To activate it: source $VENV_DIR/bin/activate"
