from __future__ import annotations

import copy
import hashlib
import math
import time
from collections import defaultdict, deque
from typing import Any

from src.c2me.adapter import C2MEAdapter
from src.c2me.comms import PublicationChannel
from src.c2me.config import C2MEConfig
from src.c2me.consolidation import ConsolidationPolicy
from src.c2me.data_model import (
    Acknowledgement,
    ContextQuery,
    EpisodicRecord,
    ExperienceEnvelope,
    KnowledgeEnvelope,
    StructuralCode,
)
from src.c2me.memory_cortical import AbstractKnowledge, EpisodicMemory
from src.c2me.memory_familiarity import MemoryOfFamiliarity
from src.c2me.retrieval import RetrievalService
from src.c2me.roles import MetaRole
from src.c2me.telemetry import C2METelemetry


def make_query_id(env_id: str, agent_id: int, episode: int, state: Any, action: Any) -> str:
    payload = f"{env_id}|{agent_id}|{episode}|{state!r}|{action!r}".encode("utf-8")
    return f"q_{hashlib.sha256(payload).hexdigest()[:16]}"


class MentorAgent:
    def __init__(
        self,
        config: C2MEConfig | None = None,
        encoder: Any = None,
        telemetry: C2METelemetry | None = None,
        finalized_snapshot_retention: int = 4096,
    ):
        self.config = config or C2MEConfig()
        self.encoder = encoder
        self.telemetry = telemetry
        self.familiarity = MemoryOfFamiliarity(self.config.memory, encoder=encoder)
        self.episodic = EpisodicMemory(self.config.memory)
        self.abstract = AbstractKnowledge(self.config.memory)
        self.policy = ConsolidationPolicy(
            self.config.consolidation,
            self.config.thresholds,
            self.config.memory,
        )
        self.retrieval = RetrievalService(self.config.retrieval, self.policy)
        self.channel = PublicationChannel(self.config.queue)
        self.adapter = C2MEAdapter(self.config)
        self._seen_experience_ids: set[str] = set()
        self._episode_rewards: dict[str, dict[int, dict[int, float]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        # Shared per-environment reward history: all agents in the same environment
        # contribute to a single window of up to w_r episode rewards. Each (agent_id,
        # episode) pair contributes at most one reward, preventing multi-transition
        # episodes from inflating the window. theta_R is then computed over this
        # shared cohort, so a consolidation threshold represents the population of
        # agents in the environment, not any individual agent.
        self._reward_history: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=self.config.thresholds.w_r)
        )
        # Parallel deque that records the agent_id for each entry in _reward_history.
        # Maintained at the same maxlen so that when old entries roll off the reward
        # window the corresponding agent tags roll off too.  The number of distinct
        # values in this deque is the number of distinct agents currently represented
        # in the window — the cohort size used as an activation gate for theta_R.
        self._reward_agents: dict[str, deque[int]] = defaultdict(
            lambda: deque(maxlen=self.config.thresholds.w_r)
        )
        # Pending per-episode theta_R snapshots for episodes that started but have not
        # yet been finalized by a done=True transition. Keyed by (env_id, agent_id, episode).
        # This preserves temporal consistency across envelopes without using envelope
        # boundaries as implicit episode completion.
        self._pending_episode_theta: dict[tuple[str, int, int], float | None] = {}
        # Finalized per-episode theta_R snapshots. Keyed by (env_id, agent_id, episode).
        # Stores the exact snapshot used by the episode (including None). This prevents
        # late/out-of-order experiences from recalculating theta_R against an updated pool.
        # Retention is bounded and deterministic per env (FIFO by finalization order).
        self._finalized_episode_theta: dict[tuple[str, int, int], float | None] = {}
        self._finalized_episode_order: dict[str, deque[tuple[int, int]]] = defaultdict(deque)
        self._finalized_snapshot_retention = max(1, int(finalized_snapshot_retention))
        self._finalization_seq = 0
        # Shared per-environment novelty history for theta_U: each entry records
        # (agent_id, query_id, novelty_u) in temporal order. Window is bounded by w_r.
        # theta_U is computed only when the window contains >= min_samples and >=
        # min_agents distinct agents from the same environment.
        self._novelty_history: dict[str, deque[dict[str, Any]]] = defaultdict(
            lambda: deque(maxlen=self.config.thresholds.w_r)
        )
        self.role_attributions: list[dict[str, Any]] = []

    def reward_history(self, env_id: str) -> list[float]:
        """Return the shared reward history for the environment cohort."""
        return list(self._reward_history[env_id])

    def reward_agents(self, env_id: str) -> list[int]:
        """Return the agent_id tags currently in the reward window for env_id."""
        return list(self._reward_agents[env_id])

    def register_env(self, env_id: str) -> None:
        self.familiarity.register_context(env_id)
        self.episodic.register_context(env_id)
        self.abstract.register_context(env_id)

    def publish(self, envelope: ExperienceEnvelope) -> bool:
        return self.channel.publish(envelope)

    def start_worker(self, poll_interval: float = 0.001) -> None:
        self.channel.start_worker(self.receive_envelope, poll_interval=poll_interval)

    def stop_worker(self, timeout: float = 1.0) -> None:
        self.channel.stop_worker(timeout=timeout)

    def flush_publications(self, max_items: int | None = None) -> list[Acknowledgement]:
        acks = self.channel.flush(self.receive_envelope, max_items=max_items)
        for error in self.channel.errors:
            if self.telemetry is not None:
                self.telemetry.record_error(error)
        return acks

    def poll_acks(self, max_items: int | None = None) -> list[Acknowledgement]:
        return self.channel.poll_acks(max_items=max_items)

    def _is_episode_completed(self, env_id: str, agent_id: int, episode: int) -> bool:
        return episode in self._episode_rewards[env_id].get(agent_id, {})

    def _remember_finalized_episode(
        self, ep_key: tuple[str, int, int], theta_r: float | None
    ) -> tuple[str, tuple[int, int] | None, float | None, float | None]:
        env_id, agent_id, episode = ep_key
        key = (agent_id, episode)
        order = self._finalized_episode_order[env_id]
        existed = ep_key in self._finalized_episode_theta
        previous = self._finalized_episode_theta.get(ep_key)
        if not existed:
            order.append(key)
            self._finalized_episode_theta[ep_key] = theta_r
            if len(order) > self._finalized_snapshot_retention:
                evicted = order.popleft()
                evicted_key = (env_id, evicted[0], evicted[1])
                evicted_value = None
                if evicted_key != ep_key:
                    evicted_value = self._finalized_episode_theta.pop(evicted_key, None)
                return ("added", evicted, evicted_value, previous)
            return ("added", None, None, previous)
        return ("noop", None, None, previous)

    def _rollback_finalized_episode(
        self,
        ep_key: tuple[str, int, int],
        token: tuple[str, tuple[int, int] | None, float | None, float | None],
    ) -> None:
        env_id, _, _ = ep_key
        action, evicted, evicted_value, previous = token
        if action == "added":
            self._finalized_episode_theta.pop(ep_key, None)
            order = self._finalized_episode_order[env_id]
            if order and order[-1] == (ep_key[1], ep_key[2]):
                order.pop()
            if evicted is not None:
                self._finalized_episode_theta[(env_id, evicted[0], evicted[1])] = evicted_value
                order.appendleft(evicted)
        elif action == "noop":
            if previous is None and ep_key not in self._finalized_episode_theta:
                return
            self._finalized_episode_theta[ep_key] = previous

    def receive_envelope(self, envelope: ExperienceEnvelope) -> Acknowledgement:
        if self.encoder is None:
            raise RuntimeError("MentorAgent requires an encoder implementing StructuralEncoder")
        env_id = envelope.env_id
        if not envelope.experiences or any(exp.env_id != env_id for exp in envelope.experiences):
            raise ValueError("ExperienceEnvelope env_id does not match its experiences")
        episodic_env_had_before = env_id in self.episodic._records
        abstract_env_had_before = env_id in self.abstract._prototypes
        familiarity_env_had_before = self.familiarity.has_context(env_id)
        reward_history_env_had_before = env_id in self._reward_history
        reward_agents_env_had_before = env_id in self._reward_agents
        episode_rewards_env_had_before = env_id in self._episode_rewards
        self.register_env(env_id)
        accepted = 0
        duplicates = 0

        # C11: theta_R is captured once per (env, agent, episode) from the shared
        # per-environment pool state at the moment that episode is first seen.
        # A pending snapshot is reused across envelopes so distributed episodes keep
        # a single threshold. The reward enters the pool only when a done=True
        # transition for a new episode is successfully processed, so later episodes
        # can see earlier finalized rewards but never their own.
        for experience in envelope.experiences:
            if experience.experience_id in self._seen_experience_ids:
                duplicates += 1
                continue
            ep_key = (env_id, experience.agent_id, experience.episode)
            snapshot_status = "computed"
            if ep_key in self._pending_episode_theta:
                theta_r = self._pending_episode_theta[ep_key]
                snapshot_status = "pending"
            elif self._is_episode_completed(env_id, experience.agent_id, experience.episode):
                if ep_key in self._finalized_episode_theta:
                    theta_r = self._finalized_episode_theta[ep_key]
                    snapshot_status = "finalized"
                else:
                    # Snapshot evicted by bounded retention; explicit conservative fallback.
                    # Never silently recompute an "original" threshold from a mutated pool.
                    theta_r = None
                    snapshot_status = "finalized_snapshot_evicted"
            else:
                theta_r = self.policy.reward_threshold(
                    env_id,
                    experience.episode,
                    self.reward_history(env_id),
                    distinct_agents=len(set(self._reward_agents[env_id])),
                )
                self._pending_episode_theta[ep_key] = theta_r
                snapshot_status = "new_pending"
            code = self.encoder.encode_experience(experience)
            familiarity = None
            stored = False
            familiarity_token: dict[str, Any] = {}
            is_closing = bool(experience.done) and not self._is_episode_completed(
                env_id, experience.agent_id, experience.episode
            )
            reward_before = deque(self._reward_history[env_id], maxlen=self.config.thresholds.w_r)
            agents_before = deque(self._reward_agents[env_id], maxlen=self.config.thresholds.w_r)
            episode_rewards_env_before = copy.deepcopy(self._episode_rewards.get(env_id))
            finalized_token = None
            abstract_env_had = abstract_env_had_before or accepted > 0
            abstract_before = copy.deepcopy(self.abstract._prototypes.get(env_id))
            episodic_env_had = episodic_env_had_before or accepted > 0
            episodic_before = copy.deepcopy(list(self.episodic._records.get(env_id, deque())))
            episodic_maxlen = (
                self.episodic._records.get(env_id).maxlen
                if env_id in self.episodic._records
                else self.config.memory.max_episodic_records
            )
            try:
                familiarity = self.familiarity.update(
                    env_id,
                    experience.agent_id,
                    code,
                    experience.episode,
                    exposure_id=experience.experience_id,
                    token=familiarity_token,
                )
                self.episodic.append(EpisodicRecord(experience=experience, structural_code=code))
                stored = True
                if theta_r is not None:
                    proto = self.policy.maybe_consolidate(
                        env_id=env_id,
                        episode=experience.episode,
                        experience=experience,
                        code=code,
                        familiarity=familiarity,
                        episodic=self.episodic,
                        abstract=self.abstract,
                        encoder=self.encoder,
                        theta_r=theta_r,
                    )
                    if proto is not None and self.telemetry is not None:
                        self.telemetry.consolidation_updates += 1
                # Register the episode reward in the shared cohort pool only on a
                # successfully processed done=True transition for a new episode.
                # This keeps the pool stable across all transitions of the episode
                # (including distributed envelopes) and prevents a mid-final
                # transition failure from inserting a partial reward.
                if is_closing:
                    by_agent = self._episode_rewards[env_id][experience.agent_id]
                    by_agent[experience.episode] = float(experience.episode_reward)
                    self._reward_history[env_id].append(float(experience.episode_reward))
                    self._reward_agents[env_id].append(experience.agent_id)
                    finalized_token = self._remember_finalized_episode(ep_key, theta_r)
                    self._pending_episode_theta.pop(ep_key, None)
            except Exception:
                if stored:
                    # Restore full episodic state (including any record evicted by maxlen append).
                    if episodic_env_had:
                        self.episodic._records[env_id] = deque(episodic_before, maxlen=episodic_maxlen)
                    else:
                        self.episodic._records.pop(env_id, None)
                if familiarity_token:
                    self.familiarity.rollback(familiarity_token)
                if not (familiarity_env_had_before or accepted > 0):
                    if not self.familiarity._contexts.get(env_id):
                        self.familiarity._contexts.pop(env_id, None)
                # Roll back abstract memory changes for this env (consolidation/links).
                if abstract_env_had:
                    self.abstract._prototypes[env_id] = copy.deepcopy(abstract_before)
                else:
                    self.abstract._prototypes.pop(env_id, None)
                # Restore reward cohort structures, including key existence altered by defaultdict access.
                if episode_rewards_env_had_before or accepted > 0:
                    self._episode_rewards[env_id] = copy.deepcopy(episode_rewards_env_before)
                else:
                    self._episode_rewards.pop(env_id, None)
                if reward_history_env_had_before or accepted > 0:
                    self._reward_history[env_id] = deque(reward_before, maxlen=self.config.thresholds.w_r)
                else:
                    self._reward_history.pop(env_id, None)
                if reward_agents_env_had_before or accepted > 0:
                    self._reward_agents[env_id] = deque(agents_before, maxlen=self.config.thresholds.w_r)
                else:
                    self._reward_agents.pop(env_id, None)
                # Undo close-state changes atomically.
                if is_closing:
                    if finalized_token is not None:
                        self._rollback_finalized_episode(ep_key, finalized_token)
                    self._pending_episode_theta[ep_key] = theta_r
                raise
            self._seen_experience_ids.add(experience.experience_id)
            self.role_attributions.append(
                {
                    "meta_role": MetaRole.EXPERT,
                    "env_id": env_id,
                    "agent_id": experience.agent_id,
                    "episode": experience.episode,
                    "experience_id": experience.experience_id,
                    "theta_r": theta_r,
                    "theta_r_snapshot_status": snapshot_status,
                    "episode_reward": experience.episode_reward,
                    "structural_code": code.encoder_id,
                }
            )
            accepted += 1

        self.familiarity.evict(env_id, envelope.episode)
        self.episodic.evict(env_id, envelope.episode)
        self.abstract.decay(env_id, envelope.episode)
        self.abstract.evict(env_id)

        status = "accepted" if accepted > 0 else "duplicate"
        ack = Acknowledgement(
            envelope_id=envelope.envelope_id,
            experience_ids=envelope.experience_ids,
            status=status,
            received_count=accepted,
            duplicate_count=duplicates,
        )
        if self.telemetry is not None:
            self.telemetry.record_publication(envelope, ack)
        return ack

    def novelty_of(
        self,
        env_id: str,
        agent_id: int,
        code: StructuralCode,
        episode: int,
    ) -> float:
        fam_novelty = self.familiarity.novelty(env_id, agent_id, code, episode)
        max_sim = 0.0
        limit = self.config.retrieval.max_novelty_samples
        episodic_records = list(self.episodic.records(env_id))
        sample_step = max(1, len(episodic_records) // max(1, limit))
        for rec in episodic_records[::sample_step][:limit]:
            max_sim = max(max_sim, float(self.encoder.similarity(code, rec.structural_code)))
        for proto in self.abstract.active(env_id):
            centroid = StructuralCode(
                encoder_id=proto.encoder_id,
                encoder_version=code.encoder_version,
                vector=proto.centroid,
                dim=len(proto.centroid),
                norm=math.sqrt(sum(v * v for v in proto.centroid)),
            )
            max_sim = max(max_sim, float(self.encoder.similarity(code, centroid)))
        gamma = self.config.thresholds.gamma_novelty
        return max(0.0, min(1.0, gamma * fam_novelty + (1.0 - gamma) * (1.0 - max_sim)))

    def build_query(
        self,
        env_id: str,
        agent_id: int,
        episode: int,
        state: Any,
        action: Any,
        reward: float,
        next_state: Any,
        done: bool,
    ) -> ContextQuery:
        return ContextQuery(
            query_id=make_query_id(env_id, agent_id, episode, state, action),
            env_id=env_id,
            agent_id=agent_id,
            episode=episode,
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            done=done,
            k=self.config.retrieval.k,
            theta_sim=self.config.retrieval.theta_sim,
        )

    def handle_query(self, query: ContextQuery) -> KnowledgeEnvelope:
        if self.encoder is None:
            raise RuntimeError("MentorAgent requires an encoder implementing StructuralEncoder")
        started = time.perf_counter()
        code = self.encoder.encode_context(
            query.env_id,
            query.agent_id,
            query.episode,
            query.state,
            query.action,
            query.reward,
            query.next_state,
            query.done,
        )
        encode_ms = round((time.perf_counter() - started) * 1000.0, 6)
        prior = self.familiarity.query(query.env_id, query.agent_id, code, query.episode)
        novelty_u = self.novelty_of(query.env_id, query.agent_id, code, query.episode)
        history = list(self._novelty_history[query.env_id])
        novelty_values = [float(item["novelty_u"]) for item in history]
        distinct_agents = len({int(item["agent_id"]) for item in history})
        theta_u = self.policy.novelty_threshold(
            query.env_id,
            query.episode,
            novelty_values,
            distinct_agents=distinct_agents,
        )
        # Record the current query after threshold computation so future info never leaks.
        self._novelty_history[query.env_id].append(
            {
                "agent_id": int(query.agent_id),
                "query_id": query.query_id,
                "episode": int(query.episode),
                "novelty_u": float(novelty_u),
            }
        )
        activated = theta_u is not None and novelty_u >= theta_u
        memory_exists = (
            (self.familiarity.has_context(query.env_id) and any(True for _ in self.familiarity.records_for(query.env_id)))
            or (self.episodic.has_context(query.env_id) and any(True for _ in self.episodic.records(query.env_id)))
            or (self.abstract.has_context(query.env_id) and any(True for _ in self.abstract.active(query.env_id)))
        )
        retrieval_executed = activated and memory_exists
        if retrieval_executed:
            knowledge = self.retrieval.retrieve(
                query=query,
                query_code=code,
                encoder=self.encoder,
                familiarity=self.familiarity,
                episodic=self.episodic,
                abstract=self.abstract,
                familiarity_prior=prior,
                novelty_u=novelty_u,
                theta_u=theta_u,
            )
        else:
            knowledge = KnowledgeEnvelope(
                query_id=query.query_id,
                env_id=query.env_id,
                agent_id=query.agent_id,
                episode=query.episode,
                encoder_id=code.encoder_id,
                novelty_u=novelty_u,
                theta_u=theta_u,
                candidates=[],
                familiarity_prior=prior,
                stats={
                    "mean_similarity": 0.0,
                    "mean_relevance": 0.0,
                    "origin_counts": {},
                    "memory_exists": memory_exists,
                    "contextual_candidates": 0,
                    "recovered_candidates": 0,
                    "materializable_candidates": 0,
                    "effective_recovery": False,
                },
                latency_ms=round((time.perf_counter() - started) * 1000.0, 6),
            )
        contextual_candidates = int(knowledge.stats.get("contextual_candidates", 0))
        materialized = int(knowledge.stats.get("materializable_candidates", 0))
        recovered = len(knowledge.candidates)
        memory_available = memory_exists
        effective_recovery = activated and memory_available and materialized > 0 and recovered > 0
        knowledge.stats["encode_ms"] = encode_ms
        knowledge.stats["activated"] = activated
        knowledge.stats["uncertainty_above_threshold"] = activated
        knowledge.stats["u_c2me"] = novelty_u
        knowledge.stats["theta_u"] = theta_u
        knowledge.stats["memory_exists"] = memory_exists
        knowledge.stats["memory_available"] = memory_available
        knowledge.stats["retrieval_executed"] = retrieval_executed
        knowledge.stats["contextual_candidates"] = contextual_candidates
        knowledge.stats["recovered_candidates"] = recovered
        knowledge.stats["materialized_candidates"] = materialized
        knowledge.stats["effective_recovery"] = effective_recovery
        knowledge.stats["recovery_empty"] = not effective_recovery
        if not effective_recovery:
            if not activated:
                knowledge.stats["rejected"] = "novice_not_activated"
            elif not memory_exists:
                knowledge.stats["rejected"] = "no_compatible_memory"
            elif contextual_candidates == 0:
                knowledge.stats["rejected"] = "no_contextual_candidates"
            elif materialized == 0:
                knowledge.stats["rejected"] = "no_materializable_candidates"
            else:
                knowledge.stats["rejected"] = "no_recovered_candidates"
        else:
            knowledge.stats.pop("rejected", None)
        self.role_attributions.append(
            {
                "meta_role": MetaRole.NOVICE,
                "env_id": query.env_id,
                "agent_id": query.agent_id,
                "episode": query.episode,
                "query_id": query.query_id,
                "novelty_u": novelty_u,
                "u_c2me": novelty_u,
                "theta_u": theta_u,
                "activated": activated,
                "memory_exists": memory_exists,
                "memory_available": memory_available,
                "retrieval_executed": retrieval_executed,
                "contextual_candidates": contextual_candidates,
                "recovered_candidates": recovered,
                "materialized_candidates": materialized,
                "effective_recovery": effective_recovery,
                "recovery_empty": not effective_recovery,
            }
        )
        if self.telemetry is not None:
            self.telemetry.record_retrieval(knowledge, encode_ms)
        return knowledge

    def memory_stats(self, env_id: str, episode: int) -> dict[str, Any]:
        stats = {
            "familiarity": self.familiarity.stats(env_id),
            "episodic": self.episodic.stats(env_id),
            "abstract": self.abstract.stats(env_id),
        }
        if self.telemetry is not None:
            self.telemetry.record_memory_state(
                env_id,
                episode,
                stats["familiarity"],
                stats["episodic"],
                stats["abstract"],
            )
        return stats
