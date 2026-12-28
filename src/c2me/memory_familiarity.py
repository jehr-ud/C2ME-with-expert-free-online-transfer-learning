from __future__ import annotations

import copy
import hashlib
import math
from typing import Any, Iterable

from src.c2me.config import MemoryConfig
from src.c2me.data_model import FamiliarityRecord, StructuralCode


def _cosine(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    norm_l = math.sqrt(sum(a * a for a in left))
    norm_r = math.sqrt(sum(b * b for b in right))
    if norm_l == 0.0 or norm_r == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_l * norm_r)))


def context_hash(code: StructuralCode) -> str:
    payload = (code.encoder_id + "|" + ",".join(f"{v:.8f}" for v in code.vector)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def build_context_id(env_id: str, agent_id: int, code: StructuralCode) -> str:
    return f"{env_id}:a{agent_id}:{context_hash(code)}"


class MemoryOfFamiliarity:
    def __init__(self, config: MemoryConfig | None = None, encoder: Any = None):
        self.config = config or MemoryConfig()
        self.encoder = encoder
        self._contexts: dict[str, dict[str, FamiliarityRecord]] = {}

    def register_context(self, env_id: str) -> None:
        self._contexts.setdefault(env_id, {})

    def has_context(self, env_id: str) -> bool:
        return env_id in self._contexts

    def context_belongs(self, env_id: str, context_id: str) -> bool:
        return env_id in self._contexts and context_id.startswith(f"{env_id}:")

    def _similarity(self, left: StructuralCode, right: FamiliarityRecord) -> float:
        if self.encoder is not None:
            right_code = StructuralCode(
                encoder_id=left.encoder_id,
                encoder_version=left.encoder_version,
                vector=right.representation,
                dim=len(right.representation),
                norm=math.sqrt(sum(v * v for v in right.representation)),
            )
            return max(0.0, min(1.0, float(self.encoder.similarity(left, right_code))))
        return _cosine(left.vector, right.representation)

    def _find_match(
        self,
        env_id: str,
        agent_id: int,
        code: StructuralCode,
    ) -> FamiliarityRecord | None:
        records = self._contexts.get(env_id, {})
        exact = build_context_id(env_id, agent_id, code)
        if exact in records:
            return records[exact]
        prefix = f"{env_id}:a{agent_id}:"
        threshold = self.config.similarity_match_threshold
        best: FamiliarityRecord | None = None
        best_sim = -1.0
        for key, rec in records.items():
            if not key.startswith(prefix):
                continue
            sim = self._similarity(code, rec)
            if sim >= threshold and sim > best_sim:
                best_sim = sim
                best = rec
        return best

    def update(
        self,
        env_id: str,
        agent_id: int,
        code: StructuralCode,
        episode: int,
        exposure_id: str | None = None,
        token: dict[str, Any] | None = None,
    ) -> FamiliarityRecord:
        records = self._contexts.setdefault(env_id, {})
        rec = self._find_match(env_id, agent_id, code)
        created = rec is None
        if created:
            context_id = build_context_id(env_id, agent_id, code)
            rec = FamiliarityRecord(
                context_id=context_id,
                env_id=env_id,
                agent_id=agent_id,
                representation=tuple(code.vector),
                t_first=episode,
                t_last=episode,
            )
            records[context_id] = rec
        if token is not None:
            token.clear()
            token.update(
                {
                    "env_id": env_id,
                    "context_id": rec.context_id,
                    "created": created,
                    "snapshot": copy.deepcopy(rec),
                }
            )
        rec.count_n += 1
        rec.t_last = episode
        span = max(1, episode - rec.t_first + 1)
        rec.frequency = rec.count_n / span
        rec.recency = 1.0
        rec.familiarity_f = 1.0 - math.exp(-self.config.alpha * rec.count_n)
        if exposure_id is not None and exposure_id not in rec.exposure_ids:
            rec.exposure_ids.append(exposure_id)
        return rec

    def rollback(
        self,
        token_or_env: dict[str, Any] | str,
        agent_id: int | None = None,
        code: StructuralCode | None = None,
        exposure_id: str | None = None,
    ) -> bool:
        if isinstance(token_or_env, dict):
            return self._rollback_token(token_or_env)
        if agent_id is None or code is None:
            return False
        records = self._contexts.get(token_or_env, {})
        key = build_context_id(token_or_env, agent_id, code)
        rec = records.get(key)
        if rec is None:
            return False
        rec.count_n = max(0, rec.count_n - 1)
        if exposure_id is not None and exposure_id in rec.exposure_ids:
            rec.exposure_ids.remove(exposure_id)
        span = max(1, rec.t_last - rec.t_first + 1)
        rec.frequency = rec.count_n / span
        rec.familiarity_f = 1.0 - math.exp(-self.config.alpha * rec.count_n)
        if rec.count_n == 0:
            del records[key]
        return True

    def _rollback_token(self, token: dict[str, Any]) -> bool:
        snapshot = token.get("snapshot")
        env_id = token.get("env_id")
        context_id = token.get("context_id")
        if snapshot is None or env_id is None or context_id is None:
            return False
        records = self._contexts.get(env_id, {})
        if token.get("created"):
            existing = records.get(context_id)
            if existing is None:
                return False
            if existing is not snapshot and existing.count_n > 1:
                return False
            del records[context_id]
            return True
        if context_id not in records:
            return False
        records[context_id] = copy.deepcopy(snapshot)
        return True

    def query(
        self,
        env_id: str,
        agent_id: int,
        code: StructuralCode,
        episode: int,
    ) -> FamiliarityRecord | None:
        rec = self._find_match(env_id, agent_id, code)
        if rec is None:
            return None
        elapsed = max(0, episode - rec.t_last)
        rec.recency = math.exp(-self.config.lambda_decay * elapsed)
        return rec

    def novelty(
        self,
        env_id: str,
        agent_id: int,
        code: StructuralCode,
        episode: int,
    ) -> float:
        rec = self.query(env_id, agent_id, code, episode)
        if rec is None:
            return 1.0
        return max(0.0, min(1.0, 1.0 - rec.familiarity_f * rec.recency))

    def evict(self, env_id: str, episode: int) -> int:
        records = self._contexts.get(env_id)
        if records is None:
            return 0
        removed = 0
        for key, rec in list(records.items()):
            rec.recency = math.exp(-self.config.lambda_decay * max(0, episode - rec.t_last))
            if episode - rec.t_last > self.config.ttl_mof_episodes:
                del records[key]
                removed += 1
        cap = self.config.max_familiarity_records
        if cap is not None and len(records) > cap:
            ranked = sorted(records.items(), key=lambda kv: kv[1].familiarity_f * kv[1].recency)
            for key, _ in ranked[: len(records) - cap]:
                del records[key]
                removed += 1
        return removed

    def stats(self, env_id: str) -> dict[str, object]:
        records = self._contexts.get(env_id, {})
        return {
            "env_id": env_id,
            "records": len(records),
            "total_exposures": sum(r.count_n for r in records.values()),
            "mean_familiarity": (
                sum(r.familiarity_f for r in records.values()) / len(records) if records else 0.0
            ),
            "cap_configured": self.config.max_familiarity_records,
        }

    def records_for(self, env_id: str) -> Iterable[FamiliarityRecord]:
        return tuple(self._contexts.get(env_id, {}).values())
