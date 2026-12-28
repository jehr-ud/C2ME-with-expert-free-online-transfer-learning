from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class MemoryConfig:
    alpha: float = 0.1
    lambda_decay: float = 1.0 / 500.0
    ttl_mof_episodes: int = 300
    ttl_episodic_episodes: int | None = None
    ttl_abs_episodes: int = 600
    archive_confidence_threshold: float = 0.2
    max_episodic_records: int | None = None
    max_familiarity_records: int | None = None
    max_prototypes: int | None = None
    similarity_match_threshold: float = 0.98


@dataclass
class ThresholdConfig:
    p_r: float = 0.75
    p_u: float = 0.75
    w_r: int = 20
    min_samples: int = 5
    min_agents: int = 5
    gamma_novelty: float = 0.5
    r_floor: dict[str, float] = field(
        default_factory=lambda: {
            "CartPole-v1": 200.0,
            "ALE/MsPacman-v5": 0.0,
        }
    )
    reward_scale: dict[str, float] = field(
        default_factory=lambda: {
            "CartPole-v1": 500.0,
            "ALE/MsPacman-v5": 1000.0,
        }
    )


@dataclass
class ConsolidationConfig:
    theta_f: float = 0.5
    n_min: int = 3
    theta_nov: float = 0.90
    eta_cons: float = 0.10
    enabled: bool = True


@dataclass
class RetrievalConfig:
    k: int = 10
    theta_sim: float = 0.70
    beta_e: float = 0.35
    beta_a: float = 0.25
    beta_q: float = 0.20
    beta_r: float = 0.10
    beta_f: float = 0.10
    familiarity_mode: str = "novelty_boost"
    max_novelty_samples: int = 64


@dataclass
class QueueConfig:
    maxsize: int = 4096
    max_retries: int = 3
    max_pending_retries: int = 256
    max_error_records: int = 1000


@dataclass
class TelemetryConfig:
    enabled: bool = False
    base_dir: str = "experiments/results/c2me"


@dataclass
class C2MEConfig:
    schema_version: str = "1.0"
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    thresholds: ThresholdConfig = field(default_factory=ThresholdConfig)
    consolidation: ConsolidationConfig = field(default_factory=ConsolidationConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    queue: QueueConfig = field(default_factory=QueueConfig)
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "C2MEConfig":
        sections = {
            "memory": MemoryConfig,
            "thresholds": ThresholdConfig,
            "consolidation": ConsolidationConfig,
            "retrieval": RetrievalConfig,
            "queue": QueueConfig,
            "telemetry": TelemetryConfig,
        }
        kwargs: dict[str, Any] = {}
        for name, section_cls in sections.items():
            values = data.get(name)
            if isinstance(values, dict):
                valid = {k: v for k, v in values.items() if k in section_cls.__dataclass_fields__}
                kwargs[name] = section_cls(**valid)
        if "schema_version" in data:
            kwargs["schema_version"] = str(data["schema_version"])
        return cls(**kwargs)
