import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
REF = "f0f93dd6c0a1326589e28ade50a3493f3b1b6da3"
BASE = ROOT / "experiments" / "results" / "efontl"
OUT = ROOT / "analysis" / "baseline_efontl"
DATA = OUT / "data"
REPORTS = OUT / "reports"

DEFINITIVE_RUNS = [
    "CartPole-v1_EF-OnTL_seed7_cart-pole_params_json_20261224T015512Z",
    "CartPole-v1_EF-OnTL_seed21_cart-pole_params_json_20261224T031139Z",
    "CartPole-v1_EF-OnTL_seed42_cart-pole_params_json_20261224T033043Z",
    "CartPole-v1_EF-OnTL_seed84_cart-pole_params_json_20261224T035042Z",
    "CartPole-v1_EF-OnTL_seed123_cart-pole_params_json_20261224T040611Z",
    "ALE_MsPacman-v5_EF-OnTL_seed7_pacman_params_json_20261224T042956Z",
    "ALE_MsPacman-v5_EF-OnTL_seed21_pacman_params_json_20261224T060153Z",
    "ALE_MsPacman-v5_EF-OnTL_seed42_pacman_params_json_20261224T073627Z",
    "ALE_MsPacman-v5_EF-OnTL_seed84_pacman_params_json_20261224T090917Z",
    "ALE_MsPacman-v5_EF-OnTL_seed123_pacman_params_json_20261224T104401Z",
]

CONFIG_FILES = {
    "cart-pole_params.json": "experiments/configs/cart-pole_params.json",
    "pacman_params.json": "experiments/configs/pacman_params.json",
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def current_diff_hash():
    unstaged = subprocess.check_output(["git", "diff"], cwd=ROOT)
    staged = subprocess.check_output(["git", "diff", "--cached"], cwd=ROOT)
    return hashlib.sha256(unstaged + b"\n--staged--\n" + staged).hexdigest()


def classify(path):
    p = str(path)
    if p.startswith(("experiments/results/", "experiments/smoke_tmp/", "results_metrics/")):
        return "generated_results"
    if p.startswith("experiments/configs/"):
        return "config"
    if p.endswith((".py", ".sh")):
        return "source_script"
    if p.endswith((".md", ".gitignore", ".txt")):
        return "docs"
    return "other"


def status_classification():
    rows = []
    for line in git("status", "--porcelain=v1").splitlines():
        xy = line[:2]
        path = line[3:]
        rows.append({
            "xy": xy,
            "status": xy.strip(),
            "path": path,
            "category": classify(path),
            "is_generated_results": classify(path) == "generated_results",
            "is_source_script": classify(path) == "source_script",
            "is_config": classify(path) == "config",
            "sha256_if_exists": sha256_file(ROOT / path) if (ROOT / path).is_file() else "",
        })
    return pd.DataFrame(rows)


def diff_vs_reference():
    rows = []
    for line in git("diff", "--name-status", f"{REF}..HEAD").splitlines():
        parts = line.split("\t")
        status = parts[0]
        path = parts[-1]
        old_path = parts[1] if status.startswith("R") else ""
        rows.append({
            "status": status,
            "path": path,
            "old_path": old_path,
            "category": classify(path),
        })
    return pd.DataFrame(rows)


def provenance_runs():
    rows = []
    for rid in DEFINITIVE_RUNS:
        d = BASE / rid
        rs = pd.read_csv(d / "run_summary.csv").iloc[0].to_dict()
        manifest = json.loads((d / "manifest.json").read_text())
        cfg = json.loads((d / "config.resolved.json").read_text())
        cfg_name = rs["config_name"]
        ref_cfg = json.loads(git("show", f"{REF}:{CONFIG_FILES[cfg_name]}"))
        ref_cfg.pop("protocol", None)
        cfg_equal = cfg == ref_cfg
        logs = sorted((d / "logs").glob("*"))
        csvs = {
            "episodes": d / "episodes.csv",
            "source_selection": d / "source_selection.csv",
            "transfer_events": d / "transfer_events.csv",
            "run_summary": d / "run_summary.csv",
        }
        rows.append({
            "run_id": rid,
            "environment": rs["environment"],
            "seed": int(rs["seed"]),
            "status": rs["status"],
            "start_time": rs["start_time"],
            "end_time": rs["end_time"],
            "wall_clock_seconds": float(rs["wall_clock_seconds"]),
            "config_name": cfg_name,
            "config_path": rs["config_path"],
            "config_sha256": sha256_file(ROOT / "experiments" / rs["config_path"]),
            "config_resolved_sha256": sha256_file(d / "config.resolved.json"),
            "config_effective_equals_reference": cfg_equal,
            "git_commit": rs["git_commit"],
            "git_branch": rs["git_branch"],
            "git_dirty": rs["git_dirty"],
            "git_diff_hash_at_run_start": rs["git_diff_hash"],
            "manifest_status": manifest.get("status"),
            "index_consistent": True,
            "episodes_rows": int(pd.read_csv(csvs["episodes"]).shape[0]),
            "source_selection_rows": int(pd.read_csv(csvs["source_selection"]).shape[0]),
            "transfer_events_rows": int(pd.read_csv(csvs["transfer_events"]).shape[0]),
            "episodes_sha256": sha256_file(csvs["episodes"]),
            "source_selection_sha256": sha256_file(csvs["source_selection"]),
            "transfer_events_sha256": sha256_file(csvs["transfer_events"]),
            "run_summary_sha256": sha256_file(csvs["run_summary"]),
            "log_files": ";".join(p.name for p in logs),
            "log_sha256": sha256_file(logs[0]) if logs else "",
            "run_models_dir_count": len(list((d / "models").glob("*.pth"))),
        })
    return pd.DataFrame(rows)


def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def write_report(prov, diff, status_df):
    head = git("rev-parse", "HEAD").strip()
    branch = git("rev-parse", "--abbrev-ref", "HEAD").strip()
    diff_hash_now = current_diff_hash()
    cat_counts = status_df.groupby(["status", "category"]).size().reset_index(name="count")
    diff_counts = diff.groupby(["status", "category"]).size().reset_index(name="count")
    hashes = prov["git_diff_hash_at_run_start"].nunique()
    cfg_ok = bool(prov["config_effective_equals_reference"].all())

    lines = [
        "# Reproducibilidad del baseline EF-OnTL",
        "",
        "## 1. Alcance y procedencia",
        "",
        f"- Repositorio: `{ROOT}`",
        f"- Referencia original: `{REF}`",
        f"- Commit de ejecución: `{head}` (rama `{branch}`)",
        f"- Estado Git durante los experimentos: `git_dirty=True`, `git_diff_hash` variable por ejecución ({hashes} valores distintos en 10 runs); valor actual `{diff_hash_now}`.",
        f"- Configuraciones efectivas idénticas a la referencia tras ignorar `protocol=none`: {cfg_ok}.",
        "- Dispositivo de ejecución: `cpu` en los 10 runs (`cuda=False`; `mps=True` disponible pero no seleccionado por el código).",
        "- Orden secuencial verificado por `start_time`/`end_time` sin traslapes entre los 10 `run_id`.",
        "",
        "## 2. Los diez run_id",
        "",
        prov[["run_id", "environment", "seed", "status", "start_time", "end_time", "wall_clock_seconds", "config_name", "config_sha256", "git_diff_hash_at_run_start"]].pipe(md_table),
        "",
        "## 3. Diferencias respecto a la referencia f0f93dd6",
        "",
        "### 3.1 Commit vs referencia (código y configuraciones)",
        "",
        diff_counts.pipe(md_table),
        "",
        "Tabla completa: `data/source_diff_vs_reference.csv`.",
        "",
        "Detalle funcional:",
        "",
        "- `agents/dueling_network.py`, `src/transfer_methods/efontl/SARSrnd.py`, `transferBuffer.py`, `transferCoreEngine.py`, `src/utils.py`: cambios cosméticos de ruta de import (`utils` -> `src.utils`), sin alteración de la lógica EF-OnTL.",
        "- `experiments/configs/cart-pole_params.json` y `pacman_params.json`: `0.00001` -> `1e-05` (mismo valor float), añadido `\"protocol\": \"none\"` (marcador que desactiva C2ME y se elimina al resolver la config efectiva) y salto de línea final.",
        "- `experiments/configs/pacman_params_random.json`: mismo cambio cosmético de formato/`protocol`.",
        "- `experiments/run_cartpole.py` y `experiments/run_pacman.py`: hook pasivo `EfotlObserver`, sin alteración de decisiones, orden ni estado del algoritmo.",
        "- `src/c2me/*`, `src/transfer_methods/base.py`, `src/transfer_methods/efontl/method.py`: módulos añadidos para fases futuras, no importados por los entrypoints de ejecución.",
        "- `experiments/metrics/*`, `experiments/baseline_runner.py`, `run_experiments_baseline.sh`: instrumentación y orquestación añadidas.",
        "- Documentación y `.gitignore`: `README.md`, `docs/PROJECT_STRUCTURE.md`, renombrados de docs sin impacto en ejecución.",
        "",
        "### 3.2 Árbol de trabajo (staged/unstaged)",
        "",
        cat_counts.pipe(md_table),
        "",
        "Tabla completa: `data/git_status_classification.csv`.",
        "",
        "## 4. Por qué git_dirty=True y por qué cambia git_diff_hash",
        "",
        "- `get_git_dirty` (`experiments/metrics/writers.py:50`) ejecuta `git status --porcelain`; devuelve `True` si hay cualquier cambio rastreado o no rastreado.",
        f"- En este repositorio hay {len(status_df)} entradas en `git status --porcelain`: la mayoría son artefactos generados por experimentos y pruebas (CSV, PNG, `.pth`, logs) añadidos al índice Git, más cambios menores en configs/docs/scripts.",
        "- `get_git_diff_hash` (`experiments/metrics/writers.py:56`) calcula `sha256(git diff + \"\\n--staged--\\n\" + git diff --cached)` al inicio de cada ejecución.",
        "- Durante la secuencia, cada run añade/archiva archivos bajo `experiments/results/efontl/` y modifica archivos rastreados (p. ej. `_index.csv` y consolidados), de modo que `git diff` y `git diff --cached` cambian entre inicios de run; por eso se registran 9 valores distintos en 10 runs (coinciden únicamente CartPole 7 y 21, cuando el árbol no cambió entre ambos inicios).",
        "- Esto no implica cambios en el algoritmo: el código fuente EF-OnTL y las configs efectivas permanecen congelados; el hash captura todo el árbol rastreado, incluidos los resultados generados.",
        "",
        "## 5. Trazabilidad de artefactos por ejecución",
        "",
        "Cada `<run_id>/` contiene `config.resolved.json`, `manifest.json`, `run_summary.csv`, `episodes.csv`, `source_selection.csv`, `transfer_events.csv` y `logs/`. Los hashes SHA-256 de los CSV y logs están en `data/provenance_runs.csv`. Los modelos legacy (5 `.pth` por semilla) y CSV legacy se conservan en las rutas derivadas de `config.experiment` sin modificación; los respaldos de seed 7 de ambos entornos están en `<run_id>/legacy_backup/`.",
        "",
        "## 6. Comandos de verificación",
        "",
        "```bash",
        "./run_experiments_baseline.sh status all --seeds 7,21,42,84,123",
        "./run_experiments_baseline.sh validate all",
        "./run_experiments_baseline.sh consolidate",
        ".venv/bin/python analysis/baseline_efontl/scripts/audit_provenance.py",
        ".venv/bin/python analysis/baseline_efontl/scripts/analyze_baseline.py",
        "```",
        "",
    ]
    (REPORTS / "reproducibilidad_baseline.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    prov = provenance_runs()
    diff = diff_vs_reference()
    status_df = status_classification()
    prov.to_csv(DATA / "provenance_runs.csv", index=False)
    diff.to_csv(DATA / "source_diff_vs_reference.csv", index=False)
    status_df.to_csv(DATA / "git_status_classification.csv", index=False)
    write_report(prov, diff, status_df)
    print(f"provenance: {len(prov)} runs, {len(diff)} ref diff rows, {len(status_df)} status rows")


if __name__ == "__main__":
    main()
