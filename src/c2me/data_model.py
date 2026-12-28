from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


SCHEMA_VERSION = "1.0"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Experience:
    experience_id: str
    envelope_id: str
    episode_id: str
    run_id: str
    experiment_id: str
    env_id: str
    seed: int
    episode: int
    agent_id: int
    state: Any
    action: Any
    reward: float
    next_state: Any
    done: bool
    ue_uncertainty: float
    episode_reward: float
    episode_length: int
    environment_steps: int
    timestamp: str = field(default_factory=utc_now)
    schema_version: str = SCHEMA_VERSION

    def to_transition(self) -> list[Any]:
        return [self.state, self.action, self.reward, self.next_state, self.done, self.ue_uncertainty]


@dataclass
class ExperienceEnvelope:
    envelope_id: str
    episode_id: str
    env_id: str
    seed: int
    episode: int
    agent_id: int
    episode_reward: float
    experiences: list[Experience]
    producer_id: str = "Expert"
    attempt: int = 1
    created_at: str = field(default_factory=utc_now)
    byte_size: int = 0
    schema_version: str = SCHEMA_VERSION

    @property
    def experience_ids(self) -> list[str]:
        return [exp.experience_id for exp in self.experiences]


@dataclass
class Acknowledgement:
    envelope_id: str
    experience_ids: list[str]
    status: str
    received_count: int
    duplicate_count: int = 0
    message: str = ""
    timestamp: str = field(default_factory=utc_now)


@dataclass(frozen=True)
class StructuralCode:
    encoder_id: str
    encoder_version: str
    vector: tuple[float, ...]
    dim: int
    norm: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class FamiliarityRecord:
    context_id: str
    env_id: str
    agent_id: int
    representation: tuple[float, ...]
    count_n: int = 0
    frequency: int = 0
    t_first: int = 0
    t_last: int = 0
    recency: float = 0.0
    familiarity_f: float = 0.0
    exposure_ids: list[str] = field(default_factory=list)


@dataclass
class EpisodicRecord:
    experience: Experience
    structural_code: StructuralCode
    stored_at: str = field(default_factory=utc_now)
    consolidated_proto_ids: list[str] = field(default_factory=list)


@dataclass
class AbstractPrototype:
    proto_id: str
    env_id: str
    encoder_id: str
    centroid: tuple[float, ...]
    support_n: int = 1
    quality_mean: float = 0.0
    quality_var: float = 0.0
    confidence: float = 0.0
    t_created: int = 0
    t_updated: int = 0
    archived: bool = False
    source_experience_ids: list[str] = field(default_factory=list)
    action_summary: dict[Any, int] = field(default_factory=dict)


@dataclass
class Candidate:
    experience_id: str
    origin: str
    env_id: str
    source_agent_id: int
    similarity: float
    quality: float
    recency: float
    relevance: float
    reason: str
    ue_uncertainty: float
    structural_code: StructuralCode | None = None
    prototype_id: str | None = None
    experience: Experience | None = None


@dataclass
class KnowledgeEnvelope:
    query_id: str
    env_id: str
    agent_id: int
    episode: int
    encoder_id: str
    novelty_u: float
    theta_u: float | None
    candidates: list[Candidate]
    familiarity_prior: FamiliarityRecord | None
    stats: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    created_at: str = field(default_factory=utc_now)


@dataclass
class ContextQuery:
    query_id: str
    env_id: str
    agent_id: int
    episode: int
    state: Any
    action: Any
    reward: float
    next_state: Any
    done: bool
    k: int = 10
    theta_sim: float = 0.70
    created_at: str = field(default_factory=utc_now)


@dataclass
class C2METrace:
    event_type: str
    env_id: str
    episode: int
    agent_id: int | None
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=utc_now)
