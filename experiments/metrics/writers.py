"""CSV writers for EF-OnTL experiment runs.

Creates one isolated run directory and never overwrites an existing run.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Optional

from .schemas import (
    EPISODES_COLUMNS,
    INDEX_COLUMNS,
    RUN_SUMMARY_COLUMNS,
    SOURCE_SELECTION_COLUMNS,
    TRANSFER_EVENTS_COLUMNS,
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_run_id(env_name: str, method: str, seed: int, config_name: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_env = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in env_name)
    safe_cfg = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in config_name)
    return f"{safe_env}_{method}_seed{seed}_{safe_cfg}_{ts}"


def _git(repo_root: str, args: list[str]) -> str:
    try:
        out = subprocess.check_output(["git", *args], cwd=repo_root, stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except Exception:
        return ""


def get_git_commit(repo_root: str) -> str:
    return _git(repo_root, ["rev-parse", "HEAD"])


def get_git_branch(repo_root: str) -> str:
    return _git(repo_root, ["rev-parse", "--abbrev-ref", "HEAD"])


def get_git_dirty(repo_root: str) -> bool:
    # empty means clean; any output means dirty/untracked tracked changes
    status = _git(repo_root, ["status", "--porcelain"])
    return bool(status.strip())


def get_git_diff_hash(repo_root: str) -> str:
    """Hash of local tracked diff (staged+unstaged) for traceability when tree is dirty."""
    try:
        unstaged = subprocess.check_output(["git", "diff"], cwd=repo_root, stderr=subprocess.DEVNULL)
        staged = subprocess.check_output(["git", "diff", "--cached"], cwd=repo_root, stderr=subprocess.DEVNULL)
        import hashlib
        h = hashlib.sha256()
        h.update(unstaged)
        h.update(b"\n--staged--\n")
        h.update(staged)
        return h.hexdigest()
    except Exception:
        return ""


class RunWriter:
    def __init__(self, base_results_dir: str, run_id: str, overwrite: bool = False):
        self.base_results_dir = base_results_dir
        self.run_id = run_id
        self.run_dir = os.path.join(base_results_dir, run_id)
        if os.path.exists(self.run_dir) and not overwrite:
            raise FileExistsError(f"Run directory already exists (no overwrite): {self.run_dir}")
        os.makedirs(self.run_dir, exist_ok=False if not overwrite else True)
        self.logs_dir = os.path.join(self.run_dir, "logs")
        self.models_dir = os.path.join(self.run_dir, "models")
        os.makedirs(self.logs_dir, exist_ok=True)
        os.makedirs(self.models_dir, exist_ok=True)

        self._paths = {
            "episodes": os.path.join(self.run_dir, "episodes.csv"),
            "source_selection": os.path.join(self.run_dir, "source_selection.csv"),
            "transfer_events": os.path.join(self.run_dir, "transfer_events.csv"),
            "run_summary": os.path.join(self.run_dir, "run_summary.csv"),
            "config": os.path.join(self.run_dir, "config.resolved.json"),
            "manifest": os.path.join(self.run_dir, "manifest.json"),
        }
        self._init_csv(self._paths["episodes"], EPISODES_COLUMNS)
        self._init_csv(self._paths["source_selection"], SOURCE_SELECTION_COLUMNS)
        self._init_csv(self._paths["transfer_events"], TRANSFER_EVENTS_COLUMNS)
        self._init_csv(self._paths["run_summary"], RUN_SUMMARY_COLUMNS)

    @staticmethod
    def _init_csv(path: str, columns: Iterable[str]) -> None:
        if not os.path.exists(path):
            with open(path, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=list(columns)).writeheader()

    @staticmethod
    def _append_row(path: str, columns: Iterable[str], row: Dict[str, Any]) -> None:
        cols = list(columns)
        safe = {k: row.get(k, "") for k in cols}
        with open(path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=cols).writerow(safe)

    def append_episode(self, row: Dict[str, Any]) -> None:
        self._append_row(self._paths["episodes"], EPISODES_COLUMNS, row)

    def append_source_selection(self, row: Dict[str, Any]) -> None:
        self._append_row(self._paths["source_selection"], SOURCE_SELECTION_COLUMNS, row)

    def append_transfer_event(self, row: Dict[str, Any]) -> None:
        self._append_row(self._paths["transfer_events"], TRANSFER_EVENTS_COLUMNS, row)

    def write_run_summary(self, row: Dict[str, Any]) -> None:
        # single-row summary (overwrite file content, not another run)
        with open(self._paths["run_summary"], "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=RUN_SUMMARY_COLUMNS)
            w.writeheader()
            w.writerow({k: row.get(k, "") for k in RUN_SUMMARY_COLUMNS})

    def save_config(self, config: Dict[str, Any]) -> None:
        with open(self._paths["config"], "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)

    def save_manifest(self, manifest: Dict[str, Any]) -> None:
        with open(self._paths["manifest"], "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)

    def update_index(self, row: Dict[str, Any]) -> None:
        """Append-or-update the global index by run_id (no duplicate rows per run)."""
        index_path = os.path.join(self.base_results_dir, "_index.csv")
        os.makedirs(self.base_results_dir, exist_ok=True)
        rows: list[dict[str, Any]] = []
        if os.path.exists(index_path):
            with open(index_path, "r", newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
        run_id = row.get("run_id", "")
        updated = False
        for i, r in enumerate(rows):
            if r.get("run_id") == run_id:
                merged = {k: r.get(k, "") for k in INDEX_COLUMNS}
                merged.update({k: row.get(k, merged.get(k, "")) for k in INDEX_COLUMNS})
                rows[i] = merged
                updated = True
                break
        if not updated:
            rows.append({k: row.get(k, "") for k in INDEX_COLUMNS})
        with open(index_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=INDEX_COLUMNS)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in INDEX_COLUMNS})

    @property
    def paths(self) -> Dict[str, str]:
        return dict(self._paths)
