from __future__ import annotations

import math
import time
from collections import Counter
from typing import Any

from src.c2me.config import RetrievalConfig
from src.c2me.consolidation import ConsolidationPolicy
from src.c2me.data_model import Candidate, ContextQuery, KnowledgeEnvelope, StructuralCode


class RetrievalService:
    def __init__(
        self,
        config: RetrievalConfig | None = None,
        policy: ConsolidationPolicy | None = None,
    ):
        self.config = config or RetrievalConfig()
        self.policy = policy or ConsolidationPolicy()

    def retrieve(
        self,
        query: ContextQuery,
        query_code: StructuralCode,
        encoder: Any,
        familiarity: Any,
        episodic: Any,
        abstract: Any,
        familiarity_prior: Any,
        novelty_u: float,
        theta_u: float | None,
    ) -> KnowledgeEnvelope:
        started = time.perf_counter()
        env_id = query.env_id
        if not familiarity.has_context(env_id) or not episodic.has_context(env_id):
            return KnowledgeEnvelope(
                query_id=query.query_id,
                env_id=env_id,
                agent_id=query.agent_id,
                episode=query.episode,
                encoder_id=query_code.encoder_id,
                novelty_u=novelty_u,
                theta_u=theta_u,
                candidates=[],
                familiarity_prior=None,
                stats={
                    "rejected": "incompatible_context",
                    "memory_exists": False,
                    "contextual_candidates": 0,
                    "materializable_candidates": 0,
                    "recovered_candidates": 0,
                    "effective_recovery": False,
                },
                latency_ms=round((time.perf_counter() - started) * 1000.0, 6),
            )

        pool_size = max(self.config.k * 4, self.config.k)
        epi_hits = episodic.search(
            env_id,
            query_code,
            encoder,
            pool_size,
            self.policy.quality,
            query.episode,
            theta_sim=0.0,
        )
        abs_hits = abstract.search(env_id, query_code, encoder, pool_size, theta_sim=0.0)

        prior_f = familiarity_prior.familiarity_f if familiarity_prior is not None else 0.0
        if self.config.familiarity_mode == "novelty_boost":
            bonus = 1.0 - prior_f
        else:
            bonus = prior_f

        scored: dict[str, Candidate] = {}
        untraceable_contextual: list[Candidate] = []
        discarded = 0
        for _weighted, record in epi_hits:
            sim = float(encoder.similarity(query_code, record.structural_code))
            exp = record.experience
            recency = math.exp(-familiarity.config.lambda_decay * max(0, query.episode - exp.episode))
            quality = self.policy.quality(env_id, exp.episode_reward)
            relevance = (
                self.config.beta_e * sim
                + self.config.beta_q * quality
                + self.config.beta_r * recency
                + self.config.beta_f * bonus
            )
            scored[exp.experience_id] = Candidate(
                experience_id=exp.experience_id,
                origin="episodic",
                env_id=env_id,
                source_agent_id=exp.agent_id,
                similarity=sim,
                quality=quality,
                recency=recency,
                relevance=relevance,
                reason="structural_similarity_episodic",
                ue_uncertainty=float(exp.ue_uncertainty),
                structural_code=record.structural_code,
                experience=exp,
            )

        for _weighted, proto in abs_hits:
            centroid_code = StructuralCode(
                encoder_id=proto.encoder_id,
                encoder_version=query_code.encoder_version,
                vector=proto.centroid,
                dim=len(proto.centroid),
                norm=math.sqrt(sum(v * v for v in proto.centroid)),
            )
            sim = float(encoder.similarity(query_code, centroid_code))
            for exp_id in proto.source_experience_ids:
                record = episodic.get(env_id, exp_id)
                if record is None:
                    discarded += 1
                    proxy_relevance = (
                        self.config.beta_a * sim
                        + self.config.beta_q * float(proto.confidence)
                        + self.config.beta_f * bonus
                    )
                    if proxy_relevance >= self.config.theta_sim:
                        untraceable_contextual.append(
                            Candidate(
                                experience_id=exp_id,
                                origin="abstract",
                                env_id=env_id,
                                source_agent_id=-1,
                                similarity=sim,
                                quality=float(proto.confidence),
                                recency=0.0,
                                relevance=proxy_relevance,
                                reason="consolidated_prototype_untraceable",
                                ue_uncertainty=0.0,
                                structural_code=centroid_code,
                                prototype_id=proto.proto_id,
                                experience=None,
                            )
                        )
                    continue
                exp = record.experience
                quality = self.policy.quality(env_id, exp.episode_reward)
                recency = math.exp(-familiarity.config.lambda_decay * max(0, query.episode - exp.episode))
                relevance = (
                    self.config.beta_a * sim
                    + self.config.beta_q * quality
                    + self.config.beta_r * recency
                    + self.config.beta_f * bonus
                )
                existing = scored.get(exp_id)
                if existing is None or relevance > existing.relevance:
                    scored[exp_id] = Candidate(
                        experience_id=exp_id,
                        origin="abstract",
                        env_id=env_id,
                        source_agent_id=exp.agent_id,
                        similarity=sim,
                        quality=quality,
                        recency=recency,
                        relevance=relevance,
                        reason="consolidated_prototype",
                        ue_uncertainty=float(exp.ue_uncertainty),
                        structural_code=record.structural_code,
                        prototype_id=proto.proto_id,
                        experience=exp,
                    )

        contextual_materializable = [
            c for c in scored.values()
            if c.experience is not None and c.relevance >= self.config.theta_sim
        ]
        discarded += len(scored) - len(contextual_materializable)
        selected = sorted(contextual_materializable, key=lambda c: c.relevance, reverse=True)
        candidates = selected[: self.config.k]
        discarded += len(selected) - len(candidates)
        contextual_count = len(contextual_materializable) + len(untraceable_contextual)
        origins = Counter(c.origin for c in candidates)
        stats = {
            "memory_exists": True,
            "contextual_candidates": contextual_count,
            "episodic_pool": len(epi_hits),
            "abstract_pool": len(abs_hits),
            "recovered_candidates": len(candidates),
            "discarded_candidates": discarded,
            "materializable_candidates": len(contextual_materializable),
            "effective_recovery": len(candidates) > 0 and len(contextual_materializable) > 0,
            "mean_similarity": (
                sum(c.similarity for c in candidates) / len(candidates) if candidates else 0.0
            ),
            "mean_relevance": (
                sum(c.relevance for c in candidates) / len(candidates) if candidates else 0.0
            ),
            "origin_counts": dict(origins),
            "novelty_u": novelty_u,
            "theta_u": theta_u,
            "theta_sim": self.config.theta_sim,
        }
        return KnowledgeEnvelope(
            query_id=query.query_id,
            env_id=env_id,
            agent_id=query.agent_id,
            episode=query.episode,
            encoder_id=query_code.encoder_id,
            novelty_u=novelty_u,
            theta_u=theta_u,
            candidates=candidates,
            familiarity_prior=familiarity_prior,
            stats=stats,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 6),
        )
