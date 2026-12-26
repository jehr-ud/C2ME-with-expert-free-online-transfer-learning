"""Passive observer for EF-OnTL runs.

IMPORTANT: This module must NOT modify algorithm decisions, ordering, or state.
It only records information already produced by the original EF-OnTL flow.
When disabled, all methods are no-ops.
"""
from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

import numpy as np

from .schemas import METHOD
from .writers import (
    RunWriter,
    get_git_branch,
    get_git_commit,
    get_git_diff_hash,
    get_git_dirty,
    make_run_id,
    utc_now_iso,
)


class EfotlObserver:
    def __init__(self, enabled: bool = False, base_results_dir: Optional[str] = None, repo_root: Optional[str] = None):
        self.enabled = enabled
        self.base_results_dir = base_results_dir
        self.repo_root = repo_root or os.getcwd()
        self.writer: Optional[RunWriter] = None
        self.run_id: str = ""
        self._run: Dict[str, Any] = {}
        self._transfer_event_seq = 0
        self._total_transfer_events = 0
        self._total_transferred_experiences = 0
        self._start_monotonic: Optional[float] = None

    # ---------- lifecycle ----------
    def start_run(
        self,
        *,
        seed: int,
        config_name: str,
        config_path: str,
        config: Dict[str, Any],
        num_episodes: int,
        num_agents: int,
        env_name: str = "",
        environment: str = "",
        method: str = METHOD,
        run_id: Optional[str] = None,
        extra_manifest: Optional[Dict[str, Any]] = None,
    ) -> str:
        if not self.enabled:
            return ""
        if self.writer is not None:
            return self.run_id  # idempotent
        env = environment or env_name
        self._start_monotonic = time.time()
        self.run_id = run_id or make_run_id(env, method, seed, config_name)
        base = self.base_results_dir or os.path.join(self.repo_root, "experiments", "results", "efontl")
        self.writer = RunWriter(base_results_dir=base, run_id=self.run_id, overwrite=False)
        git_commit = get_git_commit(self.repo_root)
        git_branch = get_git_branch(self.repo_root)
        git_dirty = get_git_dirty(self.repo_root)
        git_diff_hash = get_git_diff_hash(self.repo_root) if git_dirty else ""
        start_time = utc_now_iso()
        self._run = {
            "run_id": self.run_id,
            "environment": env,
            "method": method,
            "seed": seed,
            "config_name": config_name,
            "config_path": config_path,
            "git_commit": git_commit,
            "git_branch": git_branch,
            "git_dirty": git_dirty,
            "git_diff_hash": git_diff_hash,
            "start_time": start_time,
            "end_time": "",
            "status": "running",
            "error_message": "",
            "num_episodes": num_episodes,
            "num_agents": num_agents,
            "total_environment_steps": 0,
            "total_transfer_events": 0,
            "total_transferred_experiences": 0,
            "wall_clock_seconds": "",
        }
        # Persist config + manifest (exact config used)
        self.writer.save_config(config)
        manifest = {
            "run_id": self.run_id,
            "environment": env,
            "method": method,
            "seed": seed,
            "config_name": config_name,
            "config_path": config_path,
            "git_commit": git_commit,
            "git_branch": git_branch,
            "git_dirty": git_dirty,
            "git_diff_hash": git_diff_hash,
            "start_time": start_time,
            "status": "running",
            "results_dir": self.writer.run_dir,
        }
        if extra_manifest:
            manifest.update(extra_manifest)
        self.writer.save_manifest(manifest)
        self.writer.write_run_summary(self._run)
        self.writer.update_index(
            {
                "run_id": self.run_id,
                "environment": env,
                "method": method,
                "seed": seed,
                "config_name": config_name,
                "status": "running",
                "start_time": start_time,
                "end_time": "",
                "results_dir": self.writer.run_dir,
            }
        )
        return self.run_id

    def end_run(self, *, status: str = "completed", error_message: str = "", total_environment_steps: int = 0) -> None:
        if not self.enabled or self.writer is None:
            return
        end_time = utc_now_iso()
        wall = (time.time() - self._start_monotonic) if self._start_monotonic else ""
        self._run.update(
            {
                "end_time": end_time,
                "status": status,
                "error_message": error_message,
                "total_environment_steps": total_environment_steps,
                "total_transfer_events": self._total_transfer_events,
                "total_transferred_experiences": self._total_transferred_experiences,
                "wall_clock_seconds": round(wall, 6) if isinstance(wall, float) else "",
            }
        )
        self.writer.write_run_summary(self._run)
        # manifest final state
        manifest_path = self.writer.paths["manifest"]
        try:
            import json

            manifest = json.load(open(manifest_path, "r", encoding="utf-8"))
            manifest.update({"status": status, "end_time": end_time, "error_message": error_message})
            self.writer.save_manifest(manifest)
        except Exception:
            pass
        # update index row (no duplicates)
        self.writer.update_index(
            {
                "run_id": self.run_id,
                "environment": self._run.get("environment", ""),
                "method": self._run.get("method", METHOD),
                "seed": self._run.get("seed", ""),
                "config_name": self._run.get("config_name", ""),
                "status": status,
                "start_time": self._run.get("start_time", ""),
                "end_time": end_time,
                "results_dir": self.writer.run_dir,
            }
        )

    # ---------- episodes ----------
    def on_episode_end(
        self,
        *,
        env_name: str,
        seed: int,
        episode: int,
        agent_id: int,
        episode_reward: float,
        episode_length: int,
        environment_steps: int,
        average_uncertainty: Any = "",
        episode_duration_seconds: Any = "",
    ) -> None:
        if not self.enabled or self.writer is None:
            return
        # training_loss intentionally empty: DDQNAgent.train() does not expose it.
        self.writer.append_episode(
            {
                "run_id": self.run_id,
                "environment": env_name,
                "method": METHOD,
                "seed": seed,
                "episode": episode,
                "agent_id": agent_id,
                "episode_reward": episode_reward,
                "episode_length": episode_length,
                "environment_steps": environment_steps,
                "training_loss": "",
                "average_uncertainty": average_uncertainty,
                "episode_duration_seconds": episode_duration_seconds,
                "timestamp": utc_now_iso(),
            }
        )

    # ---------- transfer / source selection ----------
    def begin_transfer_event(self, episode: int) -> str:
        if not self.enabled:
            return ""
        self._transfer_event_seq += 1
        return f"{self.run_id}-T{self._transfer_event_seq:04d}-ep{episode}"

    def record_source_selection(
        self,
        *,
        seed: int,
        episode: int,
        transfer_event_id: str,
        agents: List[Any],
        transfer_buffers: List[Any],
        teacher_agent: Any,
        selection_method: str,
        evaluation_range: int,
        rewards_histories: Optional[List[List[float]]] = None,
    ) -> None:
        """Record ALL candidates using values computed from the existing mechanism state.

        - source_uncertainty: avg uncertainty (same signal used by avg_uncertainty SS).
        - source_recent_reward / source_rank: EVALUATION ONLY (not used by SS decision).
        This method does NOT call select_teacher and does NOT modify any decision.

        recent reward source (read-only, existing info): rewards_histories[i] when provided
        (the per-agent reward history maintained by the run script), else agent.avg_reward.
        NaN when no history is available at the time of the event.
        """
        if not self.enabled or self.writer is None:
            return

        n = len(agents)
        uncertainties = []
        recent_rewards = []
        for i, ag in enumerate(agents):
            try:
                u = float(transfer_buffers[i].get_avg_uncertainty())
            except Exception:
                u = float("nan")
            uncertainties.append(u)
            # recent reward is for evaluation/ranking only (NEVER used by SS)
            try:
                if rewards_histories is not None and i < len(rewards_histories):
                    hist = rewards_histories[i] or []
                else:
                    hist = getattr(ag, "avg_reward", []) or []
                window = hist[-evaluation_range:] if (evaluation_range and len(hist) > 0) else list(hist)
                rr = float(np.mean(window)) if len(window) > 0 else float("nan")
            except Exception:
                rr = float("nan")
            recent_rewards.append(rr)

        # rank by recent reward desc (evaluation only); NaN ranked last
        order = sorted(range(n), key=lambda i: (-recent_rewards[i] if np.isfinite(recent_rewards[i]) else float("inf")))
        ranks = {idx: pos + 1 for pos, idx in enumerate(order)}

        teacher_name = getattr(teacher_agent, "name", None) if teacher_agent is not None else None
        for i, ag in enumerate(agents):
            is_selected = (ag is teacher_agent) or (teacher_name is not None and getattr(ag, "name", None) == teacher_name)
            self.writer.append_source_selection(
                {
                    "run_id": self.run_id,
                    "seed": seed,
                    "episode": episode,
                    "transfer_event_id": transfer_event_id,
                    "candidate_agent_id": i,
                    "candidate_agent_name": getattr(ag, "name", i),
                    "is_selected_source": bool(is_selected),
                    "source_uncertainty": uncertainties[i],
                    "source_recent_reward": recent_rewards[i],
                    "source_rank": ranks[i],
                    "number_of_candidates": n,
                    "selection_method": selection_method,
                }
            )

    def record_transfer_applied(
        self,
        *,
        episode: int,
        transfer_event_id: str,
        source_agent: Any,
        source_agent_id: int,
        destination_agent: Any,
        destination_agent_id: int,
        transfer_frequency: int,
        tcs_method: str,
        available_experiences: int,
        requested_experiences: int,
        returned_candidates: int,
        transfer_duration_seconds: Any = "",
        transfer_status: str = "applied",
    ) -> None:
        """Record one transfer application.

        Original EF-OnTL semantics (preserved, NOT changed):
        - transfer_higher_delta_confidence returns len(sorted_by_deltaconfs) (candidates considered),
          and learns [:B] only when len(sorted_by_deltaconfs) >= B.
        Therefore:
          selected_experiences = requested_experiences when returned_candidates >= requested_experiences else 0
          learned_experiences  = same (inferred from original rule; train() has no return value)
        """
        if not self.enabled or self.writer is None:
            return

        selected = int(requested_experiences) if int(returned_candidates) >= int(requested_experiences) else 0
        learned = selected  # inferred from original rule (no direct return from learn_from_samples)
        learned_inferred = True

        self._total_transfer_events += 1
        self._total_transferred_experiences += int(learned)

        self.writer.append_transfer_event(
            {
                "transfer_event_id": transfer_event_id,
                "run_id": self.run_id,
                "episode": episode,
                "source_agent_id": source_agent_id,
                "source_agent_name": getattr(source_agent, "name", source_agent_id),
                "destination_agent_id": destination_agent_id,
                "destination_agent_name": getattr(destination_agent, "name", destination_agent_id),
                "transfer_frequency": transfer_frequency,
                "transfer_content_selection_method": tcs_method,
                "available_experiences": int(available_experiences),
                "requested_experiences": int(requested_experiences),
                "selected_experiences": int(selected),
                "learned_experiences": int(learned),
                "learned_experiences_inferred": learned_inferred,
                "returned_candidates_count": int(returned_candidates),
                "transfer_duration_seconds": transfer_duration_seconds,
                "transfer_status": transfer_status,
            }
        )

    def record_transfer_skipped(
        self,
        *,
        episode: int,
        transfer_event_id: str,
        source_agent: Any,
        source_agent_id: Any,
        destination_agent: Any,
        destination_agent_id: Any,
        transfer_frequency: int,
        tcs_method: str,
        available_experiences: int = 0,
        requested_experiences: int = 0,
        transfer_status: str = "skipped",
    ) -> None:
        if not self.enabled or self.writer is None:
            return
        self._total_transfer_events += 1
        self.writer.append_transfer_event(
            {
                "transfer_event_id": transfer_event_id,
                "run_id": self.run_id,
                "episode": episode,
                "source_agent_id": source_agent_id,
                "source_agent_name": getattr(source_agent, "name", source_agent_id),
                "destination_agent_id": destination_agent_id,
                "destination_agent_name": getattr(destination_agent, "name", destination_agent_id),
                "transfer_frequency": transfer_frequency,
                "transfer_content_selection_method": tcs_method,
                "available_experiences": int(available_experiences),
                "requested_experiences": int(requested_experiences),
                "selected_experiences": 0,
                "learned_experiences": 0,
                "learned_experiences_inferred": True,
                "returned_candidates_count": 0,
                "transfer_duration_seconds": "",
                "transfer_status": transfer_status,
            }
        )
