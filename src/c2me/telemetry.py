from __future__ import annotations

import csv
import json
import re
import threading
from pathlib import Path
from typing import Any

from src.c2me.config import TelemetryConfig
from src.c2me.data_model import Acknowledgement, ExperienceEnvelope, KnowledgeEnvelope


PUBLICATION_COLUMNS = [
    "timestamp",
    "envelope_id",
    "episode_id",
    "env_id",
    "seed",
    "episode",
    "agent_id",
    "experience_count",
    "status",
    "received_count",
    "duplicate_count",
    "attempt",
    "byte_size",
]

MEMORY_STATE_COLUMNS = [
    "timestamp",
    "env_id",
    "episode",
    "mof_records",
    "episodic_records",
    "active_prototypes",
    "archived_prototypes",
    "consolidation_updates",
    "estimated_bytes",
    "max_episodic_records",
]

RETRIEVAL_COLUMNS = [
    "timestamp",
    "query_id",
    "env_id",
    "agent_id",
    "episode",
    "encoder_id",
    "novelty_u",
    "u_c2me",
    "theta_u",
    "activated",
    "memory_available",
    "retrieval_executed",
    "recovered_candidates",
    "materialized_candidates",
    "recovery_empty",
    "k_returned",
    "mean_similarity",
    "mean_relevance",
    "origin_counts",
    "encode_ms",
    "retrieve_ms",
    "byte_size",
]

ERROR_COLUMNS = ["timestamp", "envelope_id", "reason", "attempt"]


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(name))


class C2METelemetry:
    def __init__(
        self,
        config: TelemetryConfig | None = None,
        experiment_id: str = "E1",
        env_id: str = "unknown",
        seed: int = 0,
        run_id: str = "run",
    ):
        self.config = config or TelemetryConfig()
        self.experiment_id = _safe(experiment_id)
        self.env_id = _safe(env_id)
        self.seed = int(seed)
        self.run_id = _safe(run_id)
        self._lock = threading.Lock()
        self.base_path = (
            Path(self.config.base_dir)
            / self.experiment_id
            / self.env_id
            / f"seed{self.seed}"
            / self.run_id
        )
        if self.config.enabled:
            self.base_path.mkdir(parents=True, exist_ok=True)
        self.consolidation_updates = 0

    def _append(self, filename: str, columns: list[str], row: dict[str, Any]) -> None:
        if not self.config.enabled:
            return
        path = self.base_path / filename
        with self._lock:
            write_header = not path.exists()
            with path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=columns)
                if write_header:
                    writer.writeheader()
                writer.writerow({k: row.get(k, "") for k in columns})

    def record_publication(self, envelope: ExperienceEnvelope, ack: Acknowledgement) -> None:
        self._append(
            "publications.csv",
            PUBLICATION_COLUMNS,
            {
                "timestamp": ack.timestamp,
                "envelope_id": envelope.envelope_id,
                "episode_id": envelope.episode_id,
                "env_id": envelope.env_id,
                "seed": envelope.seed,
                "episode": envelope.episode,
                "agent_id": envelope.agent_id,
                "experience_count": len(envelope.experiences),
                "status": ack.status,
                "received_count": ack.received_count,
                "duplicate_count": ack.duplicate_count,
                "attempt": envelope.attempt,
                "byte_size": envelope.byte_size,
            },
        )

    def record_memory_state(
        self,
        env_id: str,
        episode: int,
        mof_stats: dict[str, Any],
        episodic_stats: dict[str, Any],
        abstract_stats: dict[str, Any],
    ) -> None:
        self._append(
            "memory_state.csv",
            MEMORY_STATE_COLUMNS,
            {
                "env_id": env_id,
                "episode": episode,
                "mof_records": mof_stats.get("records", 0),
                "episodic_records": episodic_stats.get("records", 0),
                "active_prototypes": abstract_stats.get("active", 0),
                "archived_prototypes": abstract_stats.get("archived", 0),
                "consolidation_updates": self.consolidation_updates,
                "estimated_bytes": int(episodic_stats.get("estimated_bytes", 0))
                + int(abstract_stats.get("estimated_bytes", 0)),
                "max_episodic_records": episodic_stats.get("cap_configured", ""),
            },
        )

    def record_retrieval(self, envelope: KnowledgeEnvelope, encode_ms: float = 0.0) -> None:
        self._append(
            "retrieval.csv",
            RETRIEVAL_COLUMNS,
            {
                "query_id": envelope.query_id,
                "env_id": envelope.env_id,
                "agent_id": envelope.agent_id,
                "episode": envelope.episode,
                "encoder_id": envelope.encoder_id,
                "novelty_u": envelope.novelty_u,
                "u_c2me": envelope.stats.get("u_c2me", envelope.novelty_u),
                "theta_u": envelope.theta_u if envelope.theta_u is not None else "",
                "activated": envelope.stats.get("activated", ""),
                "memory_available": envelope.stats.get("memory_available", ""),
                "retrieval_executed": envelope.stats.get("retrieval_executed", ""),
                "recovered_candidates": envelope.stats.get("recovered_candidates", ""),
                "materialized_candidates": envelope.stats.get("materialized_candidates", ""),
                "recovery_empty": envelope.stats.get("recovery_empty", ""),
                "k_returned": len(envelope.candidates),
                "mean_similarity": envelope.stats.get("mean_similarity", 0.0),
                "mean_relevance": envelope.stats.get("mean_relevance", 0.0),
                "origin_counts": json.dumps(envelope.stats.get("origin_counts", {})),
                "encode_ms": round(encode_ms, 6),
                "retrieve_ms": envelope.latency_ms,
                "byte_size": len(repr(envelope).encode("utf-8")),
            },
        )

    def record_error(self, error: dict[str, Any]) -> None:
        self._append("errors.csv", ERROR_COLUMNS, error)

    def write_manifest(self, metadata: dict[str, Any]) -> Path | None:
        if not self.config.enabled:
            return None
        path = self.base_path / "c2me_manifest.json"
        with self._lock:
            path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
        return path
