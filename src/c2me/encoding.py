from __future__ import annotations

from typing import Any, Protocol

from src.c2me.data_model import Experience, StructuralCode


class StructuralEncoder(Protocol):
    encoder_id: str
    encoder_version: str
    dim: int

    def encode_context(
        self,
        env_id: str,
        agent_id: int,
        episode: int,
        state: Any,
        action: Any,
        reward: float,
        next_state: Any,
        done: bool,
    ) -> StructuralCode:
        ...

    def encode_experience(self, experience: Experience) -> StructuralCode:
        ...

    def similarity(self, code_a: StructuralCode, code_b: StructuralCode) -> float:
        ...

    def update(self, signal: Any) -> None:
        ...

    def save(self, path: str) -> None:
        ...

    def load(self, path: str) -> None:
        ...
