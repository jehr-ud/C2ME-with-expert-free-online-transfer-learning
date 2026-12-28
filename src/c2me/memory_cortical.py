from __future__ import annotations

import copy
import math
from collections import deque
from typing import Any, Iterable

from src.c2me.config import MemoryConfig
from src.c2me.data_model import AbstractPrototype, EpisodicRecord, StructuralCode


class EpisodicMemory:
    def __init__(self, config: MemoryConfig | None = None):
        self.config = config or MemoryConfig()
        self._records: dict[str, deque[EpisodicRecord]] = {}

    def register_context(self, env_id: str) -> None:
        cap = self.config.max_episodic_records
        self._records.setdefault(env_id, deque(maxlen=cap) if cap is not None else deque())

    def has_context(self, env_id: str) -> bool:
        return env_id in self._records

    def append(self, record: EpisodicRecord) -> EpisodicRecord:
        env_id = record.experience.env_id
        self.register_context(env_id)
        self._records[env_id].append(record)
        return record

    def records(self, env_id: str) -> Iterable[EpisodicRecord]:
        return tuple(self._records.get(env_id, ()))

    def get(self, env_id: str, experience_id: str) -> EpisodicRecord | None:
        for rec in self._records.get(env_id, ()):
            if rec.experience.experience_id == experience_id:
                return rec
        return None

    def remove(self, env_id: str, experience_id: str) -> bool:
        records = self._records.get(env_id)
        if records is None:
            return False
        for rec in list(records):
            if rec.experience.experience_id == experience_id:
                records.remove(rec)
                return True
        return False

    def search(
        self,
        env_id: str,
        query_code: StructuralCode,
        encoder: Any,
        k: int,
        quality_fn: Any,
        episode: int,
        theta_sim: float = 0.0,
    ) -> list[tuple[float, EpisodicRecord]]:
        results: list[tuple[float, EpisodicRecord]] = []
        for rec in self._records.get(env_id, ()):
            sim = float(encoder.similarity(query_code, rec.structural_code))
            if sim < theta_sim:
                continue
            quality = float(quality_fn(env_id, rec.experience.episode_reward))
            recency = math.exp(-self.config.lambda_decay * max(0, episode - rec.experience.episode))
            results.append((sim * quality * recency, rec))
        results.sort(key=lambda pair: pair[0], reverse=True)
        return results[:k]

    def evict(self, env_id: str, episode: int) -> int:
        records = self._records.get(env_id)
        if records is None:
            return 0
        ttl = self.config.ttl_episodic_episodes
        if ttl is None:
            return 0
        before = len(records)
        kept = deque(
            (rec for rec in records if episode - rec.experience.episode <= ttl),
            maxlen=records.maxlen,
        )
        self._records[env_id] = kept
        return before - len(kept)

    def stats(self, env_id: str) -> dict[str, object]:
        records = self._records.get(env_id, ())
        return {
            "env_id": env_id,
            "records": len(records),
            "cap_configured": self.config.max_episodic_records,
            "ttl_episodes": self.config.ttl_episodic_episodes,
            "estimated_bytes": sum(len(repr(rec)) for rec in records),
        }


class AbstractKnowledge:
    def __init__(self, config: MemoryConfig | None = None):
        self.config = config or MemoryConfig()
        self._prototypes: dict[str, dict[str, AbstractPrototype]] = {}

    def register_context(self, env_id: str) -> None:
        self._prototypes.setdefault(env_id, {})

    def has_context(self, env_id: str) -> bool:
        return env_id in self._prototypes

    def upsert(self, proto: AbstractPrototype) -> AbstractPrototype:
        protos = self._prototypes.setdefault(proto.env_id, {})
        protos[proto.proto_id] = proto
        return proto

    def snapshot_proto(self, env_id: str, proto_id: str) -> AbstractPrototype | None:
        proto = self._prototypes.get(env_id, {}).get(proto_id)
        if proto is None:
            return None
        return copy.deepcopy(proto)

    def restore_proto(self, env_id: str, proto_id: str, snapshot: AbstractPrototype | None) -> None:
        protos = self._prototypes.setdefault(env_id, {})
        if snapshot is None:
            protos.pop(proto_id, None)
            return
        protos[proto_id] = copy.deepcopy(snapshot)

    def get(self, env_id: str, proto_id: str) -> AbstractPrototype | None:
        return self._prototypes.get(env_id, {}).get(proto_id)

    def active(self, env_id: str) -> Iterable[AbstractPrototype]:
        return tuple(p for p in self._prototypes.get(env_id, {}).values() if not p.archived)

    def search(
        self,
        env_id: str,
        query_code: StructuralCode,
        encoder: Any,
        k: int,
        theta_sim: float = 0.0,
    ) -> list[tuple[float, AbstractPrototype]]:
        results: list[tuple[float, AbstractPrototype]] = []
        for proto in self.active(env_id):
            centroid = StructuralCode(
                encoder_id=proto.encoder_id,
                encoder_version=query_code.encoder_version,
                vector=proto.centroid,
                dim=len(proto.centroid),
                norm=math.sqrt(sum(v * v for v in proto.centroid)),
            )
            sim = float(encoder.similarity(query_code, centroid))
            if sim >= theta_sim:
                results.append((sim * proto.confidence, proto))
        results.sort(key=lambda pair: pair[0], reverse=True)
        return results[:k]

    def link(self, env_id: str, proto_id: str, experience_id: str) -> bool:
        proto = self.get(env_id, proto_id)
        if proto is None:
            return False
        if experience_id not in proto.source_experience_ids:
            proto.source_experience_ids.append(experience_id)
        return True

    def decay(self, env_id: str, episode: int) -> int:
        protos = self._prototypes.get(env_id, {})
        archived = 0
        for proto in protos.values():
            if proto.archived or episode <= proto.t_updated:
                continue
            proto.confidence *= math.exp(-self.config.lambda_decay * (episode - proto.t_updated))
            if (
                episode - proto.t_updated > self.config.ttl_abs_episodes
                or proto.confidence < self.config.archive_confidence_threshold
            ):
                proto.archived = True
                archived += 1
        return archived

    def evict(self, env_id: str) -> int:
        protos = self._prototypes.get(env_id, {})
        cap = self.config.max_prototypes
        if cap is None or len(protos) <= cap:
            return 0
        removed = len(protos) - cap
        ranked = sorted(
            protos.items(),
            key=lambda kv: kv[1].confidence * math.log1p(kv[1].support_n),
        )
        for key, _ in ranked[:removed]:
            del protos[key]
        return removed

    def stats(self, env_id: str) -> dict[str, object]:
        protos = self._prototypes.get(env_id, {})
        active = [p for p in protos.values() if not p.archived]
        return {
            "env_id": env_id,
            "prototypes": len(protos),
            "active": len(active),
            "archived": len(protos) - len(active),
            "cap_configured": self.config.max_prototypes,
            "traceability_coverage": (
                sum(1 for p in protos.values() if p.source_experience_ids) / len(protos)
                if protos
                else 0.0
            ),
            "estimated_bytes": sum(len(repr(p)) for p in protos.values()),
        }
