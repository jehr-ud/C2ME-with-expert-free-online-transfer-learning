#!/usr/bin/env bash
set -euo pipefail

# EF-OnTL baseline experiment entrypoint (Etapa 3 automation).
# - Sequential execution only (no parallelism by default).
# - Uses ORIGINAL configs in experiments/configs/ (no hyperparameter changes).
# - Does NOT modify EF-OnTL algorithm; orchestrates existing entrypoints.
# - Never overwrites per-run results; retries create new run_id.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$ROOT_DIR/.venv"
PYTHON="$VENV_DIR/bin/python"
RUNNER="$ROOT_DIR/experiments/baseline_runner.py"
DEFAULT_SEEDS="7,21,42,84,123"

usage() {
  cat <<'USAGE'
Usage:
  ./run_experiments_baseline.sh <command> [options]

Commands (Etapa 3 - multi-seed automation):
  cartpole [--seeds 7,21,42,84,123]      Run EF-OnTL CartPole (original config) sequentially
  pacman   [--seeds 7,21,42,84,123]      Run EF-OnTL MsPacman (original config) sequentially
  all      [--seeds 7,21,42,84,123]      Run CartPole then MsPacman sequentially
  status   [cartpole|pacman|all] [--seeds ...]  Show per-seed run status (from _index.csv)
  retry-failed [cartpole|pacman|all] [--seeds ...]  Retry only failed/missing/interrupted (skips completed)
  consolidate                             Rebuild consolidated *_all.csv from per-run CSVs (idempotent)
  validate [cartpole|pacman|all]          Validate original configs exist / EF-OnTL shape
  report                                  Compact status report

Legacy commands (kept):
  train     Run cartpole+pacman once with original defaults (no explicit seed list)
  plots     Generate plots from existing CSVs
  analysis  Compute paper metrics from existing results
  baseline  Generate random Pacman baseline
  help      Show this help

Options:
  --seeds LIST        Comma-separated seeds (default: 7,21,42,84,123)
  --python PATH       Python executable (default: .venv/bin/python)
  --dry-run           Show plan only (no execution)
  --force             Run even if a completed run exists (creates NEW run_id; never overwrites)
  --keep-going        Continue remaining runs after a failure

Examples:
  ./run_experiments_baseline.sh cartpole --seeds 7,21,42,84,123
  ./run_experiments_baseline.sh pacman --seeds 7,21,42,84,123
  ./run_experiments_baseline.sh all --seeds 7,21,42,84,123
  ./run_experiments_baseline.sh status all --seeds 7,21,42,84,123
  ./run_experiments_baseline.sh retry-failed pacman --seeds 7,21,42,84,123
  ./run_experiments_baseline.sh consolidate
USAGE
}

if [[ $# -lt 1 ]]; then
  usage
  exit 1
fi

MODE="$1"; shift || true

if [[ "$MODE" == "help" || "$MODE" == "-h" || "$MODE" == "--help" ]]; then
  usage
  exit 0
fi

# Resolve python
if [[ ! -x "$PYTHON" ]]; then
  # fall back to system python but warn
  if command -v python3 >/dev/null 2>&1; then
    PYTHON="$(command -v python3)"
    echo "[WARN] .venv not found, using $PYTHON"
  else
    echo "Python not found. Run first: ./setup_experiments.sh"
    exit 1
  fi
fi

# legacy helpers (kept for compatibility)
copy_if_exists() { if [[ -f "$1" ]]; then cp "$1" "$2"; fi; }
sync_results() {
  echo "Syncing results into results_metrics/"
  mkdir -p "$ROOT_DIR/experiments/results/cartpole/execution_logs"
  mkdir -p "$ROOT_DIR/experiments/results/pacman/execution_logs"
  copy_if_exists "$ROOT_DIR/experiments/results/cartpole/seed42_efo_tl_results.csv" "$ROOT_DIR/results_metrics/seed42_efo_tl_results.csv"
  copy_if_exists "$ROOT_DIR/experiments/seed42_cart-pole.log" "$ROOT_DIR/results_metrics/seed42_cart-pole.log"
  copy_if_exists "$ROOT_DIR/experiments/seed42_cart-pole.log" "$ROOT_DIR/experiments/results/cartpole/execution_logs/seed42_cart-pole.log"
  copy_if_exists "$ROOT_DIR/experiments/results/pacman/efo_tl_results_seed7.csv" "$ROOT_DIR/results_metrics/efo_tl_results_pacman_seed7.csv"
  copy_if_exists "$ROOT_DIR/experiments/exploration_pacman.log" "$ROOT_DIR/results_metrics/seed7_pacman.log"
  copy_if_exists "$ROOT_DIR/experiments/exploration_pacman.log" "$ROOT_DIR/experiments/results/pacman/execution_logs/seed7_pacman.log"
}
run_cartpole_legacy() {
  echo "[legacy] Training CartPole (original default seed in entrypoint)"
  cd "$ROOT_DIR/experiments"
  "$PYTHON" run_cartpole.py
}
run_pacman_legacy() {
  echo "[legacy] Training Pacman (original default seed in entrypoint)"
  cd "$ROOT_DIR/experiments"
  "$PYTHON" run_pacman.py
}
generate_plots() {
  echo "Generating learning curves"
  cd "$ROOT_DIR/experiments"
  PACMAN_S7_CSV="results/pacman/efo_tl_results_seed7.csv"
  if [[ ! -f "$PACMAN_S7_CSV" ]]; then
    PACMAN_S7_CSV="results/pacman/seed7/efo_tl_results_pacman_seed7.csv"
  fi
  "$PYTHON" plot_results.py --config configs/cart-pole_params.json --csv results/cartpole/seed42_efo_tl_results.csv --out results/cartpole/learning_curve_cartpole.png --bin-size 50
  "$PYTHON" plot_results.py --config configs/pacman_params.json --csv "$PACMAN_S7_CSV" --out results/pacman/learning_curve_pacman_seed7.png --bin-size 50
  if [[ -f results/pacman/seed42/efo_tl_results_pacman_seed42.csv ]]; then
    "$PYTHON" plot_results.py --config configs/pacman_params.json --csv results/pacman/seed42/efo_tl_results_pacman_seed42.csv --out results/pacman/seed42/learning_curve_pacman_seed42.png --bin-size 50
  fi
  echo "Generating paper figure 1"
  cd "$ROOT_DIR/results_metrics/figures_paper"
  "$PYTHON" fig_1_learning_curves.py
}
run_analysis() {
  echo "Computing paper metrics"
  cd "$ROOT_DIR"
  "$PYTHON" results_metrics/comparison_pacman_vs_cart-pole/comparison_pacman_vs_cart-pole.py
  "$PYTHON" results_metrics/compute_time.py
  "$PYTHON" results_metrics/check_sanity/less_100_episodes.py
  "$PYTHON" results_metrics/performance_relative_random_play/p_relative_random.py
  cd "$ROOT_DIR/results_metrics"
  "$PYTHON" test.py
}
run_baseline_random() {
  echo "Generating the random Pacman baseline"
  cd "$ROOT_DIR/experiments/testing"
  "$PYTHON" random_baseline_pacman.py
  cp "$ROOT_DIR/experiments/testing/results/pacman/random_baseline_results.csv" "$ROOT_DIR/results_metrics/random_baseline_pacman_results.csv"
}

# Parse shared options for new commands
SEEDS="$DEFAULT_SEEDS"
DRY_RUN=0
FORCE=0
KEEP_GOING=0
TARGET=""
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --seeds)
      SEEDS="$2"; shift 2;;
    --seeds=*)
      SEEDS="${1#*=}"; shift;;
    --python)
      PYTHON="$2"; shift 2;;
    --dry-run)
      DRY_RUN=1; shift;;
    --force)
      FORCE=1; shift;;
    --keep-going)
      KEEP_GOING=1; shift;;
    cartpole|pacman|all)
      if [[ -z "$TARGET" ]]; then TARGET="$1"; else EXTRA_ARGS+=("$1"); fi; shift;;
    help|-h|--help)
      usage; exit 0;;
    *)
      EXTRA_ARGS+=("$1"); shift;;
  esac
done

runner() {
  # $1=subcommand $2=target
  local sub="$1"; local target="$2"; shift 2
  local cmd=("$PYTHON" "$RUNNER" "$sub" "$target" --python "$PYTHON")
  if [[ "$sub" == "run" || "$sub" == "status" || "$sub" == "retry-failed" ]]; then
    cmd+=(--seeds "$SEEDS")
  fi
  if [[ "$sub" == "run" ]]; then
    [[ $DRY_RUN -eq 1 ]] && cmd+=(--dry-run)
    [[ $FORCE -eq 1 ]] && cmd+=(--force)
    [[ $KEEP_GOING -eq 1 ]] && cmd+=(--keep-going)
  fi
  if [[ "$sub" == "retry-failed" ]]; then
    [[ $KEEP_GOING -eq 1 ]] && cmd+=(--keep-going)
  fi
  echo "[baseline] ${cmd[*]}"
  "${cmd[@]}"
}

case "$MODE" in
  cartpole|pacman|all)
    # New automation mode: run selected target with seeds (default 5 seeds)
    runner run "$MODE"
    ;;
  status)
    TARGET="${TARGET:-all}"
    runner status "$TARGET"
    ;;
  retry-failed)
    TARGET="${TARGET:-all}"
    runner retry-failed "$TARGET"
    ;;
  consolidate)
    echo "[baseline] $PYTHON $RUNNER consolidate"
    "$PYTHON" "$RUNNER" consolidate
    ;;
  validate)
    TARGET="${TARGET:-all}"
    echo "[baseline] $PYTHON $RUNNER validate $TARGET"
    "$PYTHON" "$RUNNER" validate "$TARGET"
    ;;
  report)
    echo "[baseline] $PYTHON $RUNNER report"
    "$PYTHON" "$RUNNER" report
    ;;
  # legacy
  train)
    run_cartpole_legacy
    run_pacman_legacy
    sync_results
    ;;
  plots)
    generate_plots
    ;;
  analysis)
    run_analysis
    ;;
  baseline)
    run_baseline_random
    ;;
  *)
    echo "Unknown mode: $MODE"
    usage
    exit 1
    ;;
esac

echo "Process completed (EF-OnTL baseline)."
