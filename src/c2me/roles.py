from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone


class MetaRole:
    EXPERT = "Expert"
    NOVICE = "Novice"
    MENTOR = "Mentor"

    ALL = (EXPERT, NOVICE, MENTOR)


@dataclass(frozen=True)
class RoleAttribution:
    meta_role: str
    env_id: str
    agent_id: int | None
    episode: int
    reason: str
    timestamp: str = ""

    def __post_init__(self) -> None:
        if self.meta_role not in MetaRole.ALL:
            raise ValueError(f"Invalid meta-role: {self.meta_role}")
        if self.agent_id is not None and self.agent_id < 0:
            raise ValueError("agent_id must be non-negative")
        if not self.timestamp:
            object.__setattr__(self, "timestamp", datetime.now(timezone.utc).isoformat())
