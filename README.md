# C2ME / EF-OnTL

This repository studies **Expert-Free Online Transfer Learning (EF-OnTL)** for concurrent multi-agent RL, and extends it with **C2ME**, a communication protocol that adapts to *any* transfer method.

- **EF-OnTL (transfer method, "what to share")**: dynamically selects a teacher among peer agents (e.g. lowest average RND uncertainty) and transfers only samples where the teacher is more confident than the student. Originally proposed in: https://github.com/acastagn/EF-OnTL
- **C2ME (communication protocol, "when/how to share")**: method-agnostic coordination layer that triggers exchanges and delivers the payload produced by a transfer method. EF-OnTL is the default method plugged into C2ME here, so C2ME can later be reused with other transfer methods.

## Quick start

From the repository root:

```bash
./setup_experiments.sh

# Baseline (EF-OnTL original, sin C2ME)
./run_experiments_baseline.sh all

# Evolución (EF-OnTL + protocolo C2ME)
./run_experiments_c2me.sh all
```

Modes (ambos scripts): `all|train|cartpole|pacman|plots|analysis|baseline|help`.

## Project structure

See [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md) for the full map. Main areas:

| Area | Path | Role |
|---|---|---|
| C2ME protocol (new) | `src/c2me/` | When/how to exchange (coordinator, protocol, transfer log) |
| Transfer methods | `src/transfer_methods/efontl/` | What to share (EF-OnTL) |
| RL agent | `agents/dueling_network.py` | Dueling DDQN used by all experiments |
| Shared utilities | `src/utils.py` | Helpers used by transfer method/agent |
| Experiment scripts | `experiments/run_cartpole.py`, `experiments/run_pacman.py` | Training loops (method+protocol wired in) |
| Configs | `experiments/configs/` | Env/hyperparams/transfer; `transfer.protocol`: `none` or `c2me` |
| Raw results | `experiments/results/` | CSVs, logs, models per run |
| Paper/report artifacts | `results_metrics/` | Curated CSVs/figures/metrics for comparison |

## Configuring method vs protocol

Transfer is configured per experiment in `experiments/configs/*.json`:

```json
"transfer": {
  "source_selection_mode": "avg_uncertainty",
  "transfer_frequency": 200,
  "ep_start_sharing": 600,
  "batch_transfer_size": 5000,
  "protocol": "none"   // "none" = EF-OnTL baseline, "c2me" = EF-OnTL over C2ME
}
```

- `protocol: "none"` reproduces the original EF-OnTL baseline (no C2ME coordination layer).
- `protocol: "c2me"` runs the same EF-OnTL method through the C2ME communication protocol and records transfer events to `experiment.transfer_log_csv` (when set).

This makes baseline vs. evolution comparable by changing only the protocol field (same env/seed/hyperparameters).

## Results

Training writes reward CSVs/logs/models under `experiments/results/<env>/<tag>/`. The runners sync outputs into `results_metrics/<tag>/` (baseline also updates legacy `results_metrics/` paths used by existing analysis scripts).

Fixed seeds: CartPole `42`, MsPacman `7`.

## Custom agents

To plug a custom agent into EF-OnTL/C2ME, implement:

- `get_loss(state, action, reward, state1, done)`
- `learn_from_samples(batch)`

## Citation

```bibtex
coming soon
```
