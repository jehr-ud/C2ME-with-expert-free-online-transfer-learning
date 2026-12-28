from __future__ import annotations

import hashlib
import math
from typing import Any, Iterable

from src.c2me.config import ConsolidationConfig, MemoryConfig, ThresholdConfig
from src.c2me.data_model import AbstractPrototype, Experience, FamiliarityRecord, StructuralCode


def quantile(values: Iterable[float], p: float) -> float | None:
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return None
    if len(ordered) == 1:
        return ordered[0]
    pos = min(max(p, 0.0), 1.0) * (len(ordered) - 1)
    low = int(math.floor(pos))
    high = int(math.ceil(pos))
    if low == high:
        return ordered[low]
    weight = pos - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _normalize(vector: tuple[float, ...]) -> tuple[float, ...]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return vector
    return tuple(v / norm for v in vector)


def make_prototype_id(env_id: str, encoder_id: str, episode: int, experience_id: str) -> str:
    payload = f"{env_id}|{encoder_id}|{episode}|{experience_id}".encode("utf-8")
    return f"proto_{hashlib.sha256(payload).hexdigest()[:16]}"


class ConsolidationPolicy:
    def __init__(
        self,
        consolidation: ConsolidationConfig | None = None,
        thresholds: ThresholdConfig | None = None,
        memory: MemoryConfig | None = None,
    ):
        self.consolidation = consolidation or ConsolidationConfig()
        self.thresholds = thresholds or ThresholdConfig()
        self.memory = memory or MemoryConfig()

    def reward_threshold(
        self,
        env_id: str,
        episode: int,
        recent_rewards: list[float],
        distinct_agents: int | None = None,
    ) -> float | None:
        """Return theta_R, or None if the cohort does not yet meet activation criteria.

        Activation requires both:
          - len(recent_rewards) >= min_samples
          - distinct_agents >= min_agents (when distinct_agents is provided)

        Callers that do not track agent identity may omit distinct_agents; in that
        case only the sample-count gate applies.  MentorAgent always provides it.
        """
        if len(recent_rewards) < self.thresholds.min_samples:
            return None
        if (
            distinct_agents is not None
            and distinct_agents < self.thresholds.min_agents
        ):
            return None
        q = quantile(recent_rewards, self.thresholds.p_r)
        if q is None:
            return None
        return max(self.thresholds.r_floor.get(env_id, 0.0), q)

    def novelty_threshold(
        self,
        env_id: str,
        episode: int,
        novelties: list[float],
        distinct_agents: int | None = None,
    ) -> float | None:
        """Return theta_U, or None if the cohort does not yet meet activation criteria.

        Activation requires both:
          - len(novelties) >= min_samples
          - distinct_agents is provided and >= min_agents

        A missing/invalid distinct_agents value disables theta_U (fail-closed).
        """
        if distinct_agents is None or int(distinct_agents) < self.thresholds.min_agents:
            return None
        if len(novelties) < self.thresholds.min_samples:
            return None
        return quantile(novelties, self.thresholds.p_u)

    def quality(self, env_id: str, episode_reward: float) -> float:
        scale = self.thresholds.reward_scale.get(env_id, 1.0)
        if scale <= 0.0:
            return 0.0
        return min(1.0, max(0.0, float(episode_reward) / scale))

    def quality_threshold(self, env_id: str, theta_r: float) -> float:
        return self.quality(env_id, theta_r)

    def maybe_consolidate(
        self,
        env_id: str,
        episode: int,
        experience: Experience,
        code: StructuralCode,
        familiarity: FamiliarityRecord,
        episodic: Any,
        abstract: Any,
        encoder: Any,
        theta_r: float | None,
    ) -> AbstractPrototype | None:
        if not self.consolidation.enabled or theta_r is None:
            return None
        q = self.quality(env_id, experience.episode_reward)
        if (
            familiarity.familiarity_f < self.consolidation.theta_f
            or familiarity.count_n < self.consolidation.n_min
            or q < self.quality_threshold(env_id, theta_r)
        ):
            return None

        nearest: AbstractPrototype | None = None
        best_sim = -1.0
        for proto in abstract.active(env_id):
            centroid = StructuralCode(
                encoder_id=proto.encoder_id,
                encoder_version=code.encoder_version,
                vector=proto.centroid,
                dim=len(proto.centroid),
                norm=math.sqrt(sum(v * v for v in proto.centroid)),
            )
            sim = float(encoder.similarity(code, centroid))
            if sim > best_sim:
                best_sim = sim
                nearest = proto

        if nearest is None or best_sim < self.consolidation.theta_nov:
            proto = AbstractPrototype(
                proto_id=make_prototype_id(env_id, code.encoder_id, episode, experience.experience_id),
                env_id=env_id,
                encoder_id=code.encoder_id,
                centroid=_normalize(code.vector),
                support_n=1,
                quality_mean=q,
                quality_var=0.0,
                confidence=familiarity.familiarity_f,
                t_created=episode,
                t_updated=episode,
                source_experience_ids=[experience.experience_id],
                action_summary={experience.action: 1},
            )
            snapshot = abstract.snapshot_proto(env_id, proto.proto_id)
            record = episodic.get(env_id, experience.experience_id)
            record_links_before = list(record.consolidated_proto_ids) if record is not None else None
            try:
                abstract.upsert(proto)
                if record is not None:
                    record.consolidated_proto_ids.append(proto.proto_id)
            except Exception:
                abstract.restore_proto(env_id, proto.proto_id, snapshot)
                if record is not None and record_links_before is not None:
                    record.consolidated_proto_ids[:] = record_links_before
                raise
            return proto

        snapshot = abstract.snapshot_proto(env_id, nearest.proto_id)
        record = episodic.get(env_id, experience.experience_id)
        record_links_before = list(record.consolidated_proto_ids) if record is not None else None
        try:
            old_n = nearest.support_n
            new_n = old_n + 1
            delta = q - nearest.quality_mean
            nearest.quality_mean += delta / new_n
            nearest.quality_var = (
                old_n * nearest.quality_var + delta * (q - nearest.quality_mean)
            ) / new_n
            blended = tuple(
                (1.0 - self.consolidation.eta_cons) * a + self.consolidation.eta_cons * b
                for a, b in zip(nearest.centroid, code.vector)
            )
            nearest.centroid = _normalize(blended)
            nearest.support_n = new_n
            nearest.confidence = min(
                1.0,
                nearest.confidence + self.consolidation.eta_cons * familiarity.familiarity_f,
            )
            nearest.t_updated = episode
            nearest.source_experience_ids.append(experience.experience_id)
            nearest.action_summary[experience.action] = nearest.action_summary.get(experience.action, 0) + 1
            abstract.upsert(nearest)
            if record is not None:
                record.consolidated_proto_ids.append(nearest.proto_id)
        except Exception:
            abstract.restore_proto(env_id, nearest.proto_id, snapshot)
            if record is not None and record_links_before is not None:
                record.consolidated_proto_ids[:] = record_links_before
            raise
        return nearest
