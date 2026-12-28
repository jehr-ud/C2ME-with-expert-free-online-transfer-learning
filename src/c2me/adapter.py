from __future__ import annotations

from typing import Any

from src.c2me.config import C2MEConfig
from src.c2me.data_model import Experience, KnowledgeEnvelope


class C2MEAdapter:
    def __init__(self, config: C2MEConfig | None = None, enabled: bool = True):
        self.config = config or C2MEConfig()
        self.enabled = enabled
        self.last_recovered = 0
        self.last_discarded = 0
        self.last_materialized = 0

    def select(
        self,
        envelope: KnowledgeEnvelope,
        expected_env_id: str | None = None,
        max_candidates: int | None = None,
    ) -> list[Experience]:
        self.last_recovered = len(envelope.candidates)
        if not self.enabled:
            self.last_discarded = self.last_recovered
            return []
        if expected_env_id is not None and envelope.env_id != expected_env_id:
            self.last_discarded = self.last_recovered
            return []
        limit = self.config.retrieval.k if max_candidates is None else max_candidates
        selected: list[Experience] = []
        seen: set[str] = set()
        for candidate in envelope.candidates:
            exp = candidate.experience
            if exp is None or exp.env_id != envelope.env_id or exp.experience_id in seen:
                continue
            seen.add(exp.experience_id)
            selected.append(exp)
            if len(selected) >= limit:
                break
        self.last_discarded = self.last_recovered - len(selected)
        return selected

    def to_transitions(
        self,
        envelope: KnowledgeEnvelope,
        expected_env_id: str | None = None,
        max_candidates: int | None = None,
    ) -> list[list[Any]]:
        return [
            exp.to_transition()
            for exp in self.select(envelope, expected_env_id=expected_env_id, max_candidates=max_candidates)
        ]

    def materialize(
        self,
        buffer: Any,
        envelope: KnowledgeEnvelope,
        expected_env_id: str | None = None,
        max_candidates: int | None = None,
    ) -> int:
        transitions = self.to_transitions(
            envelope, expected_env_id=expected_env_id, max_candidates=max_candidates
        )
        for transition in transitions:
            buffer.push(*transition)
        self.last_materialized = len(transitions)
        return len(transitions)

    def materialization_stats(self) -> dict[str, int]:
        return {
            "recovered": self.last_recovered,
            "discarded": self.last_discarded,
            "materialized": self.last_materialized,
        }
