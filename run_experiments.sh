#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$ROOT_DIR/.venv"
PYTHON="$VENV_DIR/bin/python"
MODE="${1:-all}"

usage() {
  echo "Usage: ./run_experiments.sh [all|train|cartpole|pacman|plots|analysis|baseline|help]"
  echo
  echo "  all       Train CartPole and Pacman, sync outputs, and generate plots/analysis"
  echo "  train     Only train CartPole and Pacman"
  echo "  cartpole  Only CartPole"
  echo "  pacman    Only Pacman seed 7"
  echo "  plots     Only generate plots from existing CSVs"
  echo "  analysis  Only compute paper metrics/figure from existing results"
  echo "  baseline  Only generate the random Pacman baseline"
  echo "  help      Show this help"
}

if [[ "${1:-all}" == "help" || "${1:-all}" == "-h" || "${1:-all}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ ! -x "$PYTHON" ]]; then
  echo "Virtual environment not found. Run first: ./setup_experiments.sh"
  exit 1
fi

run_cartpole() {
  echo "[1/5] Training CartPole seed 42"
  cd "$ROOT_DIR/experiments"
  "$PYTHON" run_cartpole.py
}

run_pacman() {
  echo "[2/5] Training Pacman seed 7"
  cd "$ROOT_DIR/experiments"
  "$PYTHON" run_pacman.py
}

copy_if_exists() {
  if [[ -f "$1" ]]; then
    cp "$1" "$2"
  fi
}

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

generate_plots() {
  echo "[3/5] Generating learning curves"
  cd "$ROOT_DIR/experiments"

  PACMAN_S7_CSV="results/pacman/efo_tl_results_seed7.csv"
  if [[ ! -f "$PACMAN_S7_CSV" ]]; then
    PACMAN_S7_CSV="results/pacman/seed7/efo_tl_results_pacman_seed7.csv"
  fi

  "$PYTHON" plot_results.py \
    --config configs/cart-pole_params.json \
    --csv results/cartpole/seed42_efo_tl_results.csv \
    --out results/cartpole/learning_curve_cartpole.png \
    --bin-size 50

  "$PYTHON" plot_results.py \
    --config configs/pacman_params.json \
    --csv "$PACMAN_S7_CSV" \
    --out results/pacman/learning_curve_pacman_seed7.png \
    --bin-size 50

  if [[ -f results/pacman/seed42/efo_tl_results_pacman_seed42.csv ]]; then
    "$PYTHON" plot_results.py \
      --config configs/pacman_params.json \
      --csv results/pacman/seed42/efo_tl_results_pacman_seed42.csv \
      --out results/pacman/seed42/learning_curve_pacman_seed42.png \
      --bin-size 50
  fi

  echo "[4/5] Generating paper figure 1"
  cd "$ROOT_DIR/results_metrics/figures_paper"
  "$PYTHON" fig_1_learning_curves.py
}

run_analysis() {
  echo "[5/5] Computing paper metrics"
  cd "$ROOT_DIR"
  "$PYTHON" results_metrics/comparison_pacman_vs_cart-pole/comparison_pacman_vs_cart-pole.py
  "$PYTHON" results_metrics/compute_time.py
  "$PYTHON" results_metrics/check_sanity/less_100_episodes.py
  "$PYTHON" results_metrics/performance_relative_random_play/p_relative_random.py
  cd "$ROOT_DIR/results_metrics"
  "$PYTHON" test.py
}

run_baseline() {
  echo "Generating the random Pacman baseline"
  cd "$ROOT_DIR/experiments/testing"
  "$PYTHON" random_baseline_pacman.py
  cp "$ROOT_DIR/experiments/testing/results/pacman/random_baseline_results.csv" "$ROOT_DIR/results_metrics/random_baseline_pacman_results.csv"
}

case "$MODE" in
  all)
    run_cartpole
    run_pacman
    sync_results
    generate_plots
    run_analysis
    ;;
  train)
    run_cartpole
    run_pacman
    sync_results
    ;;
  cartpole)
    run_cartpole
    sync_results
    ;;
  pacman)
    run_pacman
    sync_results
    ;;
  plots)
    generate_plots
    ;;
  analysis)
    run_analysis
    ;;
  baseline)
    run_baseline
    ;;
  help|-h|--help)
    usage
    ;;
  *)
    echo "Unknown mode: $MODE"
    usage
    exit 1
    ;;
esac

echo "Process completed successfully."
