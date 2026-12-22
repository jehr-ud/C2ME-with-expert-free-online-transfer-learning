from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol


@dataclass
class TransferContext:
    """Runtime context passed to methods/protocols (keeps them environment-agnostic)."""

    env_name: str
    episode: int
    seed: int
    transfer_frequency: int
    ep_start_sharing: int
    evaluation_range: int
    batch_transfer_size: int
    source_selection_mode: str
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TransferResult:
    """Outcome of one transfer attempt (logged for comparison)."""

    performed: bool
    teacher_index: Optional[int] = None
    teacher_name: Optional[str] = None
    num_transferred: int = 0
    num_candidates: int = 0
    message: str = ""


class TransferMethod(Protocol):
    """Interface for a transfer-learning method (e.g. EF-OnTL)."""

    name: str

    def select_source(self, agents: List[Any], transfer_buffers: List[Any], ctx: TransferContext) -> Optional[int]:
        ...

    def select_payload(
        self,
        source_index: int,
        target_index: int,
        agents: List[Any],
        transfer_buffers: List[Any],
        ctx: TransferContext,
    ) -> List[Any]:
        ...
