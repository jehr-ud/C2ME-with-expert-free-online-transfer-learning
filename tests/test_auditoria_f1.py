import copy
import csv
import math
import tempfile
import threading
import time
import unittest
from pathlib import Path

from src.c2me.adapter import C2MEAdapter
from src.c2me.comms import PublicationChannel
from src.c2me.config import (
    C2MEConfig,
    ConsolidationConfig,
    MemoryConfig,
    QueueConfig,
    RetrievalConfig,
    TelemetryConfig,
    ThresholdConfig,
)
from src.c2me.consolidation import ConsolidationPolicy
from src.c2me.data_model import AbstractPrototype, Acknowledgement, KnowledgeEnvelope, StructuralCode
from src.c2me.mentor import MentorAgent
from src.c2me.memory_familiarity import MemoryOfFamiliarity
from src.c2me.retrieval import RetrievalService
from src.c2me.telemetry import C2METelemetry
from tests.helpers import DummyEncoder, make_envelope, make_experience


class _LinearEncoder:
    encoder_id = "linear_test_encoder"
    encoder_version = "0.1"
    dim = 2

    def _code(self, angle: float) -> StructuralCode:
        vector = (math.cos(angle), math.sin(angle))
        return StructuralCode(
            encoder_id=self.encoder_id,
            encoder_version=self.encoder_version,
            vector=vector,
            dim=2,
            norm=1.0,
        )

    def encode_context(self, env_id, agent_id, episode, state, action, reward, next_state, done):
        return self._code(float(state))

    def encode_experience(self, experience):
        return self._code(float(experience.state))

    def similarity(self, left, right):
        return max(0.0, min(1.0, sum(a * b for a, b in zip(left.vector, right.vector))))

    def update(self, *args, **kwargs):
        return None

    def save(self, path):
        return None

    def load(self, path):
        return None


class _FlakyEncoder(DummyEncoder):
    def __init__(self):
        self.fail = False

    def encode_experience(self, experience):
        if self.fail:
            raise RuntimeError("encode_failed")
        return super().encode_experience(experience)


class TestC1NoviceActivation(unittest.TestCase):
    def test_activation_and_non_activation_and_telemetry(self):
        cfg = C2MEConfig(
            memory=MemoryConfig(alpha=0.2),
            thresholds=ThresholdConfig(min_samples=5, gamma_novelty=0.5),
        )
        with tempfile.TemporaryDirectory() as tmp:
            telemetry = C2METelemetry(
                TelemetryConfig(enabled=True, base_dir=tmp),
                experiment_id="E1",
                env_id="CartPole-v1",
                seed=7,
                run_id="c1",
            )
            mentor = MentorAgent(config=cfg, encoder=DummyEncoder(), telemetry=telemetry)
            for ep in range(6):
                exp = make_experience(
                    episode=ep, agent_id=1, state="known", next_state="known_next", episode_reward=450.0
                )
                mentor.publish(make_envelope([exp]))
                mentor.flush_publications()
            # Build valid theta_U cohort (>=5 distinct agents, >=min_samples) without future leakage.
            for agent_id in range(5):
                mentor.handle_query(
                    mentor.build_query("CartPole-v1", agent_id, 6, "known", 0, 1.0, "known_next", False)
                )
            for ep in range(6, 12):
                mentor.publish(make_envelope([make_experience(
                    episode=ep, agent_id=1, state="known", next_state="known_next", episode_reward=450.0
                )]))
                mentor.flush_publications()
            familiar = mentor.handle_query(
                mentor.build_query("CartPole-v1", 1, 6, "known", 0, 1.0, "known_next", False)
            )
            self.assertFalse(familiar.stats["activated"])
            self.assertEqual(familiar.candidates, [])
            novel = mentor.handle_query(
                mentor.build_query("CartPole-v1", 1, 6, "unseen", 0, 0.0, "unseen_next", False)
            )
            self.assertTrue(novel.stats["activated"])
            self.assertIsNotNone(novel.stats["theta_u"])
            self.assertGreaterEqual(novel.stats["u_c2me"], novel.stats["theta_u"])
            self.assertEqual(novel.stats["u_c2me"], novel.novelty_u)
            retrieval_csv = list(Path(tmp).rglob("retrieval.csv"))[0]
            with retrieval_csv.open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertIn("u_c2me", rows[0])
            self.assertIn("theta_u", rows[0])
            self.assertIn("activated", rows[0])
            self.assertEqual(rows[-1]["activated"], "True")

    def test_insufficient_cohort_and_no_memory(self):
        mentor = MentorAgent(config=C2MEConfig(), encoder=DummyEncoder())
        first = mentor.handle_query(
            mentor.build_query("CartPole-v1", 1, 0, "x", 0, 0.0, "y", False)
        )
        self.assertIsNone(first.stats["theta_u"])
        self.assertFalse(first.stats["activated"])
        self.assertEqual(first.candidates, [])
        self.assertEqual(first.novelty_u, 1.0)


class TestC2EpisodeRewardWindow(unittest.TestCase):
    def test_long_episode_does_not_outweigh_short_episode(self):
        mentor = MentorAgent(config=C2MEConfig(), encoder=DummyEncoder())
        long_episode = [
            make_experience(episode=0, agent_id=0, index=i, episode_reward=100.0)
            for i in range(50)
        ]
        short_episode = [make_experience(episode=1, agent_id=0, episode_reward=500.0)]
        mentor.publish(make_envelope(long_episode))
        mentor.flush_publications()
        mentor.publish(make_envelope(short_episode))
        mentor.flush_publications()
        # Shared env history: 50-transition episode contributes one reward, then
        # the single-transition episode contributes one more. Total = 2.
        self.assertEqual(mentor.reward_history("CartPole-v1"), [100.0, 500.0])
        self.assertEqual(len(mentor._episode_rewards["CartPole-v1"][0]), 2)

    def test_theta_r_only_published_history_and_not_publication_gate(self):
        cfg = C2MEConfig(thresholds=ThresholdConfig(w_r=20, min_samples=5, p_r=0.75))
        mentor = MentorAgent(config=cfg, encoder=DummyEncoder())
        for ep in range(20):
            reward = 300.0 if ep < 15 else 490.0
            exp = make_experience(episode=ep, agent_id=0, episode_reward=reward)
            ack = mentor.receive_envelope(make_envelope([exp]))
            self.assertEqual(ack.status, "accepted")
        self.assertEqual(len(mentor.reward_history("CartPole-v1")), 20)
        self.assertAlmostEqual(mentor.policy.reward_threshold(
            "CartPole-v1", 20, mentor.reward_history("CartPole-v1")
        ), 347.5)
        low = make_experience(episode=20, agent_id=0, episode_reward=1.0)
        self.assertEqual(mentor.receive_envelope(make_envelope([low])).status, "accepted")


class TestC3AsyncCommunication(unittest.TestCase):
    def test_nonblocking_publish_with_worker_and_ack(self):
        gate = threading.Event()
        started = threading.Event()

        def consumer(envelope):
            started.set()
            gate.wait(1.0)
            return Acknowledgement(
                envelope_id=envelope.envelope_id,
                experience_ids=envelope.experience_ids,
                status="accepted",
                received_count=len(envelope.experiences),
            )

        channel = PublicationChannel(QueueConfig(maxsize=1))
        channel.start_worker(consumer, poll_interval=0.001)
        self.assertTrue(channel.worker_running)
        started_at = time.monotonic()
        published = channel.publish(make_envelope([make_experience()]))
        elapsed = time.monotonic() - started_at
        self.assertTrue(published)
        self.assertLess(elapsed, 0.2)
        self.assertTrue(started.wait(1.0))
        gate.set()
        deadline = time.monotonic() + 1.0
        acks = []
        while not acks and time.monotonic() < deadline:
            acks = channel.poll_acks()
            if not acks:
                time.sleep(0.005)
        self.assertEqual(acks[0].status, "accepted")
        channel.stop_worker()
        self.assertFalse(channel.worker_running)

    def test_nack_retries_and_dead_letter(self):
        channel = PublicationChannel(QueueConfig(maxsize=4, max_retries=3))
        recovered = [0]

        def flaky(envelope):
            recovered[0] += 1
            status = "nack" if recovered[0] < 3 else "accepted"
            return Acknowledgement(
                envelope_id=envelope.envelope_id,
                experience_ids=envelope.experience_ids,
                status=status,
                received_count=0,
            )

        channel.publish(make_envelope([make_experience()]))
        acks = channel.flush(flaky)
        self.assertEqual(acks[-1].status, "accepted")
        self.assertEqual(recovered[0], 3)
        self.assertEqual(len(channel.dead_letter_queue), 0)

        channel2 = PublicationChannel(QueueConfig(maxsize=4, max_retries=3))
        always_nack = lambda e: Acknowledgement(
            envelope_id=e.envelope_id,
            experience_ids=e.experience_ids,
            status="nack",
            received_count=0,
        )
        channel2.publish(make_envelope([make_experience()]))
        acks = channel2.flush(always_nack)
        self.assertEqual(acks[-1].status, "nack")
        self.assertEqual(len(channel2.dead_letter_queue), 1)
        self.assertTrue(any(err["reason"] == "max_retries_exceeded" for err in channel2.errors))

    def test_duplicate_and_deterministic_drain(self):
        channel = PublicationChannel(QueueConfig(maxsize=1, max_retries=1, max_pending_retries=2))
        e1 = make_envelope([make_experience(index=0)])
        e2 = make_envelope([make_experience(index=1)])
        e3 = make_envelope([make_experience(index=2)])
        channel.publish(e1)
        channel.publish(e2)
        channel.publish(e3)
        self.assertTrue(channel.publish(e1))
        self.assertEqual(channel.poll_acks()[0].status, "duplicate")
        self.assertEqual([e.envelope_id for e in channel.drain()], [e2.envelope_id, e3.envelope_id, e1.envelope_id])
        accept = lambda e: Acknowledgement(
            envelope_id=e.envelope_id,
            experience_ids=e.experience_ids,
            status="accepted",
            received_count=1,
        )
        second = PublicationChannel()
        e4 = make_envelope([make_experience(index=9)])
        second.publish(e4)
        self.assertEqual(second.flush(accept)[0].status, "accepted")
        second.poll_acks()
        second.publish(e4)
        self.assertEqual(second.poll_acks()[0].status, "duplicate")


class TestC4IdempotencyAndFailures(unittest.TestCase):
    def test_failed_encoding_is_retryable_without_duplicates(self):
        encoder = _FlakyEncoder()
        encoder.fail = True
        mentor = MentorAgent(config=C2MEConfig(), encoder=encoder)
        envelope = make_envelope([make_experience()])
        with self.assertRaises(RuntimeError):
            mentor.receive_envelope(envelope)
        self.assertEqual(len(mentor._seen_experience_ids), 0)
        self.assertEqual(mentor.episodic.stats("CartPole-v1")["records"], 0)
        self.assertEqual(mentor.familiarity.stats("CartPole-v1")["records"], 0)
        encoder.fail = False
        self.assertEqual(mentor.receive_envelope(envelope).status, "accepted")
        self.assertEqual(mentor.receive_envelope(envelope).status, "duplicate")
        self.assertEqual(mentor.episodic.stats("CartPole-v1")["records"], 1)

    def test_consolidation_failure_rolls_back(self):
        cfg = C2MEConfig(
            memory=MemoryConfig(alpha=0.5),
            consolidation=ConsolidationConfig(theta_f=0.5, n_min=3),
            # min_agents=1: this test exercises transactional rollback, not cohort
            # size; a single-agent setup is sufficient to reach consolidation.
            thresholds=ThresholdConfig(min_samples=5, min_agents=1),
        )
        mentor = MentorAgent(config=cfg, encoder=DummyEncoder())
        mentor._reward_history["CartPole-v1"].extend([480.0] * 5)
        mentor._reward_agents["CartPole-v1"].extend([0] * 5)
        for ep in range(2):
            mentor.receive_envelope(make_envelope([make_experience(
                episode=ep, state="s0", next_state="s1", episode_reward=480.0
            )]))
        original_upsert = mentor.abstract.upsert
        mentor.abstract.upsert = lambda proto: (_ for _ in ()).throw(RuntimeError("upsert_failed"))
        failing = make_envelope([make_experience(
            episode=2, state="s0", next_state="s1", episode_reward=480.0
        )])
        with self.assertRaises(RuntimeError):
            mentor.receive_envelope(failing)
        self.assertEqual(len(mentor._seen_experience_ids), 2)
        self.assertEqual(mentor.episodic.stats("CartPole-v1")["records"], 2)
        self.assertEqual(mentor.familiarity.records_for("CartPole-v1")[0].count_n, 2)
        mentor.abstract.upsert = original_upsert
        self.assertEqual(mentor.receive_envelope(failing).status, "accepted")
        self.assertEqual(mentor.episodic.stats("CartPole-v1")["records"], 3)


class TestC5ContextualFamiliarity(unittest.TestCase):
    def test_identical_similar_different_and_cross_env(self):
        cfg = MemoryConfig(alpha=0.2, similarity_match_threshold=0.98)
        encoder = _LinearEncoder()
        mof = MemoryOfFamiliarity(cfg, encoder=encoder)
        first = mof.update("CartPole-v1", 0, encoder._code(0.0), 0, exposure_id="e0")
        similar = mof.update("CartPole-v1", 0, encoder._code(0.01), 1, exposure_id="e1")
        self.assertEqual(first.context_id, similar.context_id)
        self.assertEqual(similar.count_n, 2)
        queried = mof.query("CartPole-v1", 0, encoder._code(0.02), 2)
        self.assertEqual(queried.context_id, first.context_id)
        different = mof.update("CartPole-v1", 0, encoder._code(2.0), 2, exposure_id="e2")
        self.assertNotEqual(different.context_id, first.context_id)
        other_env = mof.update("ALE/MsPacman-v5", 0, encoder._code(0.0), 2, exposure_id="e3")
        self.assertEqual(mof.stats("CartPole-v1")["records"], 2)
        self.assertEqual(mof.stats("ALE/MsPacman-v5")["records"], 1)
        self.assertEqual(other_env.count_n, 1)
        self.assertEqual(similar.count_n, 2)

    def test_empty_memory_behavior(self):
        cfg = MemoryConfig()
        encoder = _LinearEncoder()
        mof = MemoryOfFamiliarity(cfg, encoder=encoder)
        self.assertIsNone(mof.query("CartPole-v1", 0, encoder._code(0.0), 0))
        self.assertEqual(mof.novelty("CartPole-v1", 0, encoder._code(0.0), 0), 1.0)
        self.assertEqual(mof.stats("CartPole-v1")["records"], 0)


class TestC6Traceability(unittest.TestCase):
    def test_untraceable_candidates_are_discarded(self):
        cfg = C2MEConfig(retrieval=RetrievalConfig(k=5, theta_sim=0.0))
        encoder = DummyEncoder()
        mentor = MentorAgent(config=cfg, encoder=encoder)
        exp = make_experience(episode=3, agent_id=2, state="s0", next_state="s1", episode_reward=450.0)
        mentor.receive_envelope(make_envelope([exp]))
        code = encoder.encode_experience(exp)
        mentor.abstract.upsert(AbstractPrototype(
            proto_id="proto_missing",
            env_id=exp.env_id,
            encoder_id=encoder.encoder_id,
            centroid=code.vector,
            support_n=2,
            quality_mean=0.9,
            confidence=0.9,
            t_created=3,
            t_updated=3,
            source_experience_ids=["exp_missing", exp.experience_id],
        ))
        query = mentor.build_query(exp.env_id, 1, 4, "s0", 1, 1.0, "s1", False)
        knowledge = mentor.handle_query(query)
        if not knowledge.stats["activated"]:
            knowledge = RetrievalService(cfg.retrieval, mentor.policy).retrieve(
                query=query,
                query_code=code,
                encoder=encoder,
                familiarity=mentor.familiarity,
                episodic=mentor.episodic,
                abstract=mentor.abstract,
                familiarity_prior=None,
                novelty_u=1.0,
                theta_u=1.0,
            )
        self.assertEqual(len(knowledge.candidates), 1)
        candidate = knowledge.candidates[0]
        self.assertEqual(candidate.experience_id, exp.experience_id)
        self.assertEqual(candidate.source_agent_id, 2)
        self.assertEqual(candidate.experience.episode, 3)
        self.assertEqual(candidate.env_id, exp.env_id)
        self.assertGreaterEqual(knowledge.stats["discarded_candidates"], 1)
        self.assertEqual(knowledge.stats["materializable_candidates"], 1)
        adapter = C2MEAdapter(cfg)
        buffer = []
        pushed = adapter.materialize(
            type("Buf", (), {"push": lambda self, *args: buffer.append(list(args))})(),
            knowledge,
        )
        self.assertEqual(pushed, 1)
        self.assertEqual(adapter.materialization_stats()["recovered"], 1)
        self.assertEqual(adapter.materialization_stats()["discarded"], 0)
        self.assertEqual(adapter.materialization_stats()["materialized"], 1)
        self.assertEqual(buffer[0], exp.to_transition())


class TestC7SharedCohortRewardHistory(unittest.TestCase):
    """C7 — shared cohort reward history per environment.

    _reward_history[env_id] is a single deque of up to w_r episode rewards
    contributed by all agents in that environment. Each (agent_id, episode)
    pair contributes exactly one reward regardless of how many transitions
    the episode contains. theta_R = max(r_floor, Q0.75) is computed over
    this shared window and is the same for every agent in the environment.
    """

    def _make_cfg(self, min_samples: int = 5, w_r: int = 20) -> C2MEConfig:
        return C2MEConfig(
            memory=MemoryConfig(alpha=0.5),
            thresholds=ThresholdConfig(w_r=w_r, min_samples=min_samples, p_r=0.75),
            consolidation=ConsolidationConfig(theta_f=0.0, n_min=1),
        )

    def test_five_agents_populate_shared_history(self):
        """Rewards from five agents in CartPole join the same pool."""
        mentor = MentorAgent(config=self._make_cfg(), encoder=DummyEncoder())
        for agent_id in range(5):
            mentor.receive_envelope(make_envelope([make_experience(
                episode=0, agent_id=agent_id, episode_reward=float(100 * (agent_id + 1)),
            )]))
        history = mentor.reward_history("CartPole-v1")
        self.assertEqual(len(history), 5)
        self.assertIn(100.0, history)
        self.assertIn(500.0, history)

    def test_shared_theta_r_uses_all_agents(self):
        """theta_R is computed over the combined cohort, not per agent."""
        mentor = MentorAgent(config=self._make_cfg(), encoder=DummyEncoder())
        # 4 agents contribute 300.0 rewards, 1 agent contributes 400.0.
        # Shared pool = [300, 300, 300, 300, 400].
        # Q0.75 of sorted [300,300,300,300,400] at position 3 = 300.0.
        # r_floor[CartPole-v1] = 200.0 → theta_R = max(200.0, 300.0) = 300.0.
        for agent_id in range(4):
            mentor.receive_envelope(make_envelope([make_experience(
                episode=0, agent_id=agent_id, episode_reward=300.0,
            )]))
        mentor.receive_envelope(make_envelope([make_experience(
            episode=0, agent_id=4, episode_reward=400.0,
        )]))
        history = mentor.reward_history("CartPole-v1")
        self.assertEqual(sorted(history), [300.0, 300.0, 300.0, 300.0, 400.0])
        theta = mentor.policy.reward_threshold("CartPole-v1", 1, history)
        self.assertIsNotNone(theta)
        self.assertAlmostEqual(theta, 300.0)

    def test_env_histories_are_isolated(self):
        """CartPole and MsPacman rewards never mix."""
        mentor = MentorAgent(config=self._make_cfg(), encoder=DummyEncoder())
        for agent_id in range(5):
            mentor.receive_envelope(make_envelope([make_experience(
                env_id="CartPole-v1", episode=0, agent_id=agent_id,
                episode_reward=500.0,
            )]))
            mentor.receive_envelope(make_envelope([make_experience(
                env_id="ALE/MsPacman-v5", episode=0, agent_id=agent_id,
                episode_reward=50.0,
            )]))
        self.assertEqual(mentor.reward_history("CartPole-v1"), [500.0] * 5)
        self.assertEqual(mentor.reward_history("ALE/MsPacman-v5"), [50.0] * 5)

    def test_same_episode_contributes_one_reward_per_agent(self):
        """Multi-transition episodes don't inflate the pool."""
        mentor = MentorAgent(config=self._make_cfg(), encoder=DummyEncoder())
        # 10 transitions for agent 0, episode 0 → one reward
        transitions = [
            make_experience(episode=0, agent_id=0, index=i, episode_reward=300.0)
            for i in range(10)
        ]
        mentor.receive_envelope(make_envelope(transitions))
        self.assertEqual(mentor.reward_history("CartPole-v1"), [300.0])

    def test_window_cap_at_w_r(self):
        """History is capped at w_r observations across the cohort."""
        cfg = self._make_cfg(w_r=5)
        mentor = MentorAgent(config=cfg, encoder=DummyEncoder())
        # 3 agents × 3 episodes = 9 rewards; only last 5 kept
        rewards = []
        for ep in range(3):
            for agent_id in range(3):
                r = float(ep * 10 + agent_id)
                mentor.receive_envelope(make_envelope([make_experience(
                    episode=ep, agent_id=agent_id, episode_reward=r,
                )]))
                rewards.append(r)
        self.assertEqual(len(mentor.reward_history("CartPole-v1")), 5)
        self.assertEqual(mentor.reward_history("CartPole-v1"), rewards[-5:])

    def test_quantile_calculation_on_shared_window(self):
        """Q0.75 is computed correctly on the shared 20-reward window."""
        cfg = self._make_cfg(w_r=20, min_samples=5)
        mentor = MentorAgent(config=cfg, encoder=DummyEncoder())
        # 5 agents × 4 episodes = 20 rewards: 15 × 300.0 + 5 × 490.0
        for ep in range(4):
            for agent_id in range(5):
                r = 490.0 if ep == 3 and agent_id >= 0 else 300.0
                mentor.receive_envelope(make_envelope([make_experience(
                    episode=ep, agent_id=agent_id, episode_reward=r,
                )]))
        history = mentor.reward_history("CartPole-v1")
        self.assertEqual(len(history), 20)
        expected = mentor.policy.reward_threshold("CartPole-v1", 4, history)
        self.assertIsNotNone(expected)
        # 15 × 300 + 5 × 490; sorted Q0.75 position = 14.25 → interpolation
        from src.c2me.consolidation import quantile as _q
        q75 = _q(history, 0.75)
        self.assertAlmostEqual(expected, max(200.0, q75))  # r_floor CartPole = 200.0

    def test_threshold_inactive_below_min_samples(self):
        """theta_R is None when the cohort has fewer than min_samples rewards."""
        cfg = self._make_cfg(min_samples=5)
        mentor = MentorAgent(config=cfg, encoder=DummyEncoder())
        for agent_id in range(4):   # only 4 rewards, need 5
            mentor.receive_envelope(make_envelope([make_experience(
                episode=0, agent_id=agent_id, episode_reward=400.0,
            )]))
        theta = mentor.policy.reward_threshold(
            "CartPole-v1", 1, mentor.reward_history("CartPole-v1")
        )
        self.assertIsNone(theta)

    def test_no_future_leakage(self):
        """Rewards are added after successful storage, so theta_R for episode e
        reflects at most rewards from episodes 0..e-1."""
        cfg = self._make_cfg(min_samples=5)
        mentor = MentorAgent(config=cfg, encoder=DummyEncoder())
        seen_thetas: list[float | None] = []
        for ep in range(7):
            # Read theta before this episode's reward enters the history
            theta_before = mentor.policy.reward_threshold(
                "CartPole-v1", ep, mentor.reward_history("CartPole-v1")
            )
            seen_thetas.append(theta_before)
            mentor.receive_envelope(make_envelope([make_experience(
                episode=ep, agent_id=0, episode_reward=float(ep * 10),
            )]))
        # Episodes 0-3 produce None (< 5 samples), episode 4+ can be non-None
        for i in range(5):
            self.assertIsNone(seen_thetas[i])
        # After 5 rewards have been added, theta becomes available
        self.assertIsNotNone(seen_thetas[6])

    # --- New cohort-gate tests (required by the final C7 correction) ---
    # These 6 tests verify that theta_R requires both min_samples observations
    # AND min_agents distinct agents in the current window.

    def test_single_agent_many_episodes_does_not_activate_theta_r(self):
        """Five episodes from one agent must NOT activate theta_R (cohort=1 < 5)."""
        mentor = MentorAgent(config=self._make_cfg(), encoder=DummyEncoder())
        for ep in range(5):
            mentor.receive_envelope(make_envelope([make_experience(
                episode=ep, agent_id=0, episode_reward=400.0,
            )]))
        self.assertEqual(len(mentor.reward_history("CartPole-v1")), 5)
        # distinct_agents in window = 1; min_agents = 5 → theta_R must be None
        distinct = len(set(mentor.reward_agents("CartPole-v1")))
        self.assertEqual(distinct, 1)
        theta = mentor.policy.reward_threshold(
            "CartPole-v1", 5,
            mentor.reward_history("CartPole-v1"),
            distinct_agents=distinct,
        )
        self.assertIsNone(theta)

    def test_five_distinct_agents_activate_theta_r(self):
        """One episode each from five different agents activates theta_R."""
        mentor = MentorAgent(config=self._make_cfg(), encoder=DummyEncoder())
        for agent_id in range(5):
            mentor.receive_envelope(make_envelope([make_experience(
                episode=0, agent_id=agent_id, episode_reward=300.0,
            )]))
        distinct = len(set(mentor.reward_agents("CartPole-v1")))
        self.assertEqual(distinct, 5)
        theta = mentor.policy.reward_threshold(
            "CartPole-v1", 1,
            mentor.reward_history("CartPole-v1"),
            distinct_agents=distinct,
        )
        self.assertIsNotNone(theta)

    def test_two_agents_many_episodes_do_not_substitute_five(self):
        """Multiple episodes from two agents do not replace five distinct agents."""
        mentor = MentorAgent(config=self._make_cfg(), encoder=DummyEncoder())
        # 3 episodes each from agents 0 and 1 → 6 rewards but only 2 distinct agents
        for ep in range(3):
            for agent_id in range(2):
                mentor.receive_envelope(make_envelope([make_experience(
                    episode=ep, agent_id=agent_id, episode_reward=350.0,
                )]))
        self.assertEqual(len(mentor.reward_history("CartPole-v1")), 6)
        distinct = len(set(mentor.reward_agents("CartPole-v1")))
        self.assertEqual(distinct, 2)
        theta = mentor.policy.reward_threshold(
            "CartPole-v1", 3,
            mentor.reward_history("CartPole-v1"),
            distinct_agents=distinct,
        )
        self.assertIsNone(theta)

    def test_env_agent_tags_are_isolated(self):
        """Agent tags for CartPole and MsPacman never mix."""
        mentor = MentorAgent(config=self._make_cfg(), encoder=DummyEncoder())
        for agent_id in range(5):
            mentor.receive_envelope(make_envelope([make_experience(
                env_id="CartPole-v1", episode=0, agent_id=agent_id,
                episode_reward=400.0,
            )]))
        # Only agent 0 in MsPacman
        mentor.receive_envelope(make_envelope([make_experience(
            env_id="ALE/MsPacman-v5", episode=0, agent_id=0,
            episode_reward=20.0,
        )]))
        self.assertEqual(set(mentor.reward_agents("CartPole-v1")), {0, 1, 2, 3, 4})
        self.assertEqual(set(mentor.reward_agents("ALE/MsPacman-v5")), {0})

    def test_window_eviction_reevaluates_distinct_agents(self):
        """When old entries roll off the w_r window, the distinct-agent count
        is recalculated from the remaining tags.

        Setup (w_r=5, min_agents=5): agents 0-4 each contribute one reward
        (5 distinct). Then agent 5 contributes a 6th, pushing agent 0's entry
        off the deque. The window now contains agents [1,2,3,4,5] — still 5
        distinct, so theta_R remains active.
        Then another three entries from agents 6, 7, 8 push agents 1, 2, 3
        off; the window holds [4,5,6,7,8] — still 5 distinct, still active.
        Finally, two more entries from agents 9, 10 push agents 4, 5 off;
        the window holds [6,7,8,9,10] — still 5 distinct agents.
        """
        cfg = C2MEConfig(
            memory=MemoryConfig(alpha=0.5),
            thresholds=ThresholdConfig(w_r=5, min_samples=5, min_agents=5, p_r=0.75),
            consolidation=ConsolidationConfig(theta_f=0.0, n_min=1),
        )
        mentor = MentorAgent(config=cfg, encoder=DummyEncoder())
        # Fill the window with 5 distinct agents (episodes 0-4, one per agent)
        for agent_id in range(5):
            mentor.receive_envelope(make_envelope([make_experience(
                episode=agent_id, agent_id=agent_id, episode_reward=300.0,
            )]))
        # Window: agents [0,1,2,3,4], 5 distinct → theta_R active
        d0 = len(set(mentor.reward_agents("CartPole-v1")))
        self.assertEqual(d0, 5)
        t0 = mentor.policy.reward_threshold(
            "CartPole-v1", 5, mentor.reward_history("CartPole-v1"),
            distinct_agents=d0,
        )
        self.assertIsNotNone(t0)

        # Agent 5 enters, pushes agent 0 off; window: [1,2,3,4,5]
        mentor.receive_envelope(make_envelope([make_experience(
            episode=5, agent_id=5, episode_reward=300.0,
        )]))
        d1 = len(set(mentor.reward_agents("CartPole-v1")))
        self.assertEqual(d1, 5)
        t1 = mentor.policy.reward_threshold(
            "CartPole-v1", 6, mentor.reward_history("CartPole-v1"),
            distinct_agents=d1,
        )
        self.assertIsNotNone(t1)

        # Agents 6,7,8 each push one entry off; window: [4,5,6,7,8]
        for a in range(6, 9):
            mentor.receive_envelope(make_envelope([make_experience(
                episode=a, agent_id=a, episode_reward=300.0,
            )]))
        d2 = len(set(mentor.reward_agents("CartPole-v1")))
        self.assertEqual(d2, 5)
        self.assertIsNotNone(mentor.policy.reward_threshold(
            "CartPole-v1", 9, mentor.reward_history("CartPole-v1"),
            distinct_agents=d2,
        ))

    def test_mentor_blocks_consolidation_until_cohort_met(self):
        """MentorAgent itself does not consolidate until 5 distinct agents have
        contributed to the shared reward window.

        Five episodes from agent 0 alone must leave abstract memory empty.
        A sixth episode from a sixth agent arrives when agents 0-4 are already
        in the window (5 distinct); theta_R is now active and consolidation fires
        for that sixth episode (provided all familiarity/quality criteria are met).
        """
        cfg = C2MEConfig(
            memory=MemoryConfig(alpha=0.9),          # high alpha → fast familiarity
            thresholds=ThresholdConfig(
                w_r=20, min_samples=5, min_agents=5, p_r=0.75,
            ),
            consolidation=ConsolidationConfig(theta_f=0.0, n_min=1),
        )
        mentor = MentorAgent(config=cfg, encoder=DummyEncoder())

        # Phase 1: 5 episodes from agent 0 only → no consolidation (1 distinct agent)
        for ep in range(5):
            mentor.receive_envelope(make_envelope([make_experience(
                episode=ep, agent_id=0, state="s0", next_state="s1",
                episode_reward=400.0,
            )]))
        self.assertEqual(mentor.abstract.stats("CartPole-v1")["active"], 0,
                         "Should not consolidate with only 1 distinct agent")

        # Phase 2: one episode each from agents 1-4 → pool now has agents [0,0,0,0,0,1,2,3,4]
        for agent_id in range(1, 5):
            mentor.receive_envelope(make_envelope([make_experience(
                episode=5, agent_id=agent_id, state="s0", next_state="s1",
                episode_reward=400.0,
            )]))
        # Still no consolidation: when each of agents 1-4 arrives, the pool had
        # < 5 distinct agents at the moment theta_R was computed (before appending).
        self.assertEqual(mentor.abstract.stats("CartPole-v1")["active"], 0,
                         "Consolidation requires the pool to already have 5 distinct agents "
                         "before the arriving episode's reward is added")

        # Phase 3: a 6th episode (agent 5) arrives; the pool now has agents
        # [0,0,0,0,0,1,2,3,4] with 5 distinct agents present BEFORE this arrival.
        # theta_R is active → consolidation fires.
        mentor.receive_envelope(make_envelope([make_experience(
            episode=6, agent_id=5, state="s0", next_state="s1",
            episode_reward=400.0,
        )]))
        self.assertGreaterEqual(mentor.abstract.stats("CartPole-v1")["active"], 1,
                                "Should consolidate once 5 distinct agents are already in the window")


class TestC8TransactionalFamiliarityRollback(unittest.TestCase):
    def test_rollback_restores_exact_record_matched_by_similarity(self):
        encoder = _LinearEncoder()
        mof = MemoryOfFamiliarity(MemoryConfig(alpha=0.2, similarity_match_threshold=0.98), encoder=encoder)
        code_a = encoder._code(0.0)
        code_b = encoder._code(0.01)
        create_token: dict = {}
        mof.update("CartPole-v1", 0, code_a, 0, exposure_id="e0", token=create_token)
        before = mof.records_for("CartPole-v1")[0]
        prior = (
            before.context_id,
            before.count_n,
            before.t_first,
            before.t_last,
            before.frequency,
            before.recency,
            before.familiarity_f,
            tuple(before.exposure_ids),
        )
        update_token: dict = {}
        mof.update("CartPole-v1", 0, code_b, 5, exposure_id="e1", token=update_token)
        self.assertFalse(update_token["created"])
        self.assertEqual(update_token["context_id"], create_token["context_id"])
        self.assertEqual(mof.records_for("CartPole-v1")[0].count_n, 2)
        self.assertTrue(mof.rollback(update_token))
        restored = mof.records_for("CartPole-v1")[0]
        self.assertEqual(
            (
                restored.context_id,
                restored.count_n,
                restored.t_first,
                restored.t_last,
                restored.frequency,
                restored.recency,
                restored.familiarity_f,
                tuple(restored.exposure_ids),
            ),
            prior,
        )
        self.assertTrue(mof.rollback(create_token))
        self.assertEqual(list(mof.records_for("CartPole-v1")), [])


class TestC9WorkerLifecycleVerification(unittest.TestCase):
    def test_stop_failure_is_explicit_and_flush_resumes_without_loss(self):
        gate = threading.Event()
        started = threading.Event()

        def blocking_consumer(envelope):
            started.set()
            gate.wait(2.0)
            return Acknowledgement(
                envelope_id=envelope.envelope_id,
                experience_ids=envelope.experience_ids,
                status="accepted",
                received_count=len(envelope.experiences),
                duplicate_count=0,
            )

        channel = PublicationChannel(QueueConfig(maxsize=10, max_retries=1))
        first = make_envelope([make_experience(episode=0, index=0)])
        second = make_envelope([make_experience(episode=1, index=0)])
        self.assertTrue(channel.publish(first))
        channel.start_worker(blocking_consumer, poll_interval=0.001)
        self.assertTrue(started.wait(1.0))
        self.assertTrue(channel.publish(second))
        with self.assertRaises(RuntimeError):
            channel.stop_worker(timeout=0.05)
        self.assertTrue(channel.worker_running)
        with self.assertRaises(RuntimeError):
            channel.flush(blocking_consumer)
        gate.set()
        self.assertTrue(channel.stop_worker(timeout=1.0))
        self.assertFalse(channel.worker_running)
        acks = channel.flush(blocking_consumer)
        self.assertEqual(len(acks), 1)
        self.assertEqual(acks[0].status, "accepted")
        acks.extend(channel.poll_acks())
        self.assertEqual({a.envelope_id for a in acks}, {first.envelope_id, second.envelope_id})
        self.assertEqual(len(channel.dead_letter_queue), 0)


class TestC10EffectiveRecoveryTelemetry(unittest.TestCase):
    """C10 — three distinct recovery states, verified with controlled similarities.

    Uses _LinearEncoder where vector = (cos(angle), sin(angle)) and
    similarity = max(0, dot).  All similarity values are analytically known.
    theta_sim = 0.5 throughout; novelty histories are injected directly to
    make theta_u deterministic without warmup loops.

    States under test:
      A  memory_exists=True, contextual>=1, materializable>=1  → effective
      B  memory_exists=True, contextual=0                      → no_contextual_candidates
      C  memory_exists=True, contextual>=1, materializable=0   → no_materializable_candidates
      D  memory_exists=False (env never registered)            → no_compatible_memory
      E  memory_exists=False (mem only in other env)           → no_compatible_memory
      F  activated=False (u_c2me < theta_u)                    → novice_not_activated
      G  activated=True, memory_exists=True, materializable>=1 → effective recovery
    """

    ENV = "CartPole-v1"
    OTHER_ENV = "ALE/MsPacman-v5"
    THETA_SIM = 0.5

    def _cfg(self) -> C2MEConfig:
        return C2MEConfig(retrieval=RetrievalConfig(theta_sim=self.THETA_SIM, k=10))

    def _mentor_with_low_theta_u(self, cfg: C2MEConfig | None = None) -> MentorAgent:
        """Return a mentor whose novelty history is pre-seeded with 20 values from 5 agents,
        so theta_u is active (Q0.75([0.1]*20)=0.1). Any novelty > 0.1 activates."""
        enc = _LinearEncoder()
        m = MentorAgent(config=cfg or self._cfg(), encoder=enc)
        for agent_id in range(5):
            for i in range(4):
                m._novelty_history[self.ENV].append(
                    {"agent_id": agent_id, "query_id": f"seed-{agent_id}-{i}", "episode": 0, "novelty_u": 0.1}
                )
        return m

    def _mentor_with_high_theta_u(self, cfg: C2MEConfig | None = None) -> MentorAgent:
        """Return a mentor whose novelty history is pre-seeded with 20 values from 5 agents,
        so theta_u = 0.9. A familiar context (novelty ~0.45) won't activate."""
        enc = _LinearEncoder()
        m = MentorAgent(config=cfg or self._cfg(), encoder=enc)
        for agent_id in range(5):
            for i in range(4):
                m._novelty_history[self.ENV].append(
                    {"agent_id": agent_id, "query_id": f"seed-{agent_id}-{i}", "episode": 0, "novelty_u": 0.9}
                )
        return m

    def _store_at(self, mentor: MentorAgent, angle: float, episode: int = 0) -> None:
        """Store one episodic experience whose structural code is angle."""
        enc: _LinearEncoder = mentor.encoder  # type: ignore[assignment]
        mentor.receive_envelope(make_envelope([make_experience(
            env_id=self.ENV, episode=episode, agent_id=0, state=angle,
        )]))

    def _query(self, mentor: MentorAgent, angle: float) -> KnowledgeEnvelope:
        return mentor.handle_query(
            mentor.build_query(self.ENV, 0, 99, angle, 0, 1.0, angle, False)
        )

    # --- State A: memory + contextual + materializable → effective recovery ---

    def test_a_memory_contextual_and_materializable(self):
        # Store at angle=0.0, query at angle=0.0 → sim=1.0 >= 0.5 → episodic hit
        mentor = self._mentor_with_low_theta_u()
        self._store_at(mentor, 0.0)
        k = self._query(mentor, 0.0)
        self.assertTrue(k.stats["activated"])
        self.assertTrue(k.stats["memory_exists"])
        self.assertTrue(k.stats["memory_available"])
        self.assertTrue(k.stats["retrieval_executed"])
        self.assertGreater(k.stats["contextual_candidates"], 0)
        self.assertGreater(k.stats["materializable_candidates"], 0)
        self.assertGreater(k.stats["recovered_candidates"], 0)
        self.assertFalse(k.stats["recovery_empty"])
        self.assertNotIn("rejected", k.stats)

    # --- State B: memory exists, but no contextual candidate passes theta_sim ---

    def test_b_no_contextual_candidate(self):
        # Store at angle=0.0 (sim to angle=1.5 is 0.071 < 0.5)
        mentor = self._mentor_with_low_theta_u()
        self._store_at(mentor, 0.0)
        k = self._query(mentor, 1.5)      # angle=1.5 → sim = cos(1.5) ≈ 0.071
        self.assertTrue(k.stats["activated"])
        self.assertTrue(k.stats["memory_exists"])
        self.assertTrue(k.stats["memory_available"])
        self.assertTrue(k.stats["retrieval_executed"])
        self.assertEqual(k.stats["contextual_candidates"], 0)
        self.assertEqual(k.stats["materializable_candidates"], 0)
        self.assertEqual(k.stats["recovered_candidates"], 0)
        self.assertTrue(k.stats["recovery_empty"])
        self.assertEqual(k.stats["rejected"], "no_contextual_candidates")

    # --- State C: contextual candidates exist but none has an episodic origin ---

    def test_c_contextual_but_no_materializable(self):
        # Abstract proto centroid at angle=0.0 (sim=1.0 to query), but its
        # source_experience_ids reference an ID that is NOT in episodic memory.
        mentor = self._mentor_with_low_theta_u()
        enc: _LinearEncoder = mentor.encoder  # type: ignore[assignment]
        mentor.register_env(self.ENV)
        proto = AbstractPrototype(
            proto_id="proto_c10c",
            env_id=self.ENV,
            encoder_id=enc.encoder_id,
            centroid=(1.0, 0.0),   # angle=0
            support_n=3,
            quality_mean=0.9,
            confidence=0.9,
            t_created=0,
            t_updated=0,
            source_experience_ids=["missing_exp_id_xyz"],
        )
        mentor.abstract.upsert(proto)
        # No episodic records; abstract pool has 1 proto with untraceable exp.
        k = self._query(mentor, 0.0)
        self.assertTrue(k.stats["activated"])
        self.assertTrue(k.stats["memory_exists"])
        self.assertTrue(k.stats["memory_available"])
        self.assertTrue(k.stats["retrieval_executed"])
        self.assertGreater(k.stats["contextual_candidates"], 0)
        self.assertEqual(k.stats["materializable_candidates"], 0)
        self.assertEqual(k.stats["recovered_candidates"], 0)
        self.assertTrue(k.stats["recovery_empty"])
        self.assertEqual(k.stats["rejected"], "no_materializable_candidates")

    # --- State D: env has never been registered or received data ---

    def test_d_no_memory_in_env(self):
        mentor = self._mentor_with_low_theta_u()
        # No receive_envelope, no register_env for CartPole-v1
        k = self._query(mentor, 0.0)
        self.assertTrue(k.stats["activated"])
        self.assertFalse(k.stats["memory_exists"])
        self.assertFalse(k.stats["memory_available"])
        self.assertFalse(k.stats["retrieval_executed"])
        self.assertEqual(k.stats["recovered_candidates"], 0)
        self.assertTrue(k.stats["recovery_empty"])
        self.assertEqual(k.stats["rejected"], "no_compatible_memory")

    # --- State E: memory exists only in a different environment ---

    def test_e_memory_in_other_env_only(self):
        mentor = self._mentor_with_low_theta_u()
        # Store experience in MsPacman, not in CartPole
        mentor.receive_envelope(make_envelope([make_experience(
            env_id=self.OTHER_ENV, episode=0, agent_id=0, state=0.0,
        )]))
        k = self._query(mentor, 0.0)   # query CartPole-v1
        self.assertTrue(k.stats["activated"])
        self.assertFalse(k.stats["memory_exists"])
        self.assertFalse(k.stats["memory_available"])
        self.assertFalse(k.stats["retrieval_executed"])
        self.assertEqual(k.stats["recovered_candidates"], 0)
        self.assertTrue(k.stats["recovery_empty"])
        self.assertEqual(k.stats["rejected"], "no_compatible_memory")
        # Confirm the other env has its data intact
        self.assertTrue(mentor.episodic.has_context(self.OTHER_ENV))

    # --- State F: uncertainty below threshold → novice not activated ---

    def test_f_low_uncertainty_not_activated(self):
        # theta_u = 0.9; a familiar context yields u_c2me ≈ 0.45 < 0.9
        mentor = self._mentor_with_high_theta_u()
        self._store_at(mentor, 0.0)
        k = self._query(mentor, 0.0)   # familiar → low novelty
        self.assertFalse(k.stats["activated"])
        self.assertTrue(k.stats["memory_exists"])
        self.assertTrue(k.stats["memory_available"])
        self.assertFalse(k.stats["retrieval_executed"])
        self.assertEqual(k.stats["recovered_candidates"], 0)
        self.assertTrue(k.stats["recovery_empty"])
        self.assertEqual(k.stats["rejected"], "novice_not_activated")

    # --- State G: uncertainty above threshold + compatible memory → effective ---

    def test_g_high_uncertainty_with_compatible_memory(self):
        # theta_u = 0.1; query at angle=0.0 (stored) → u_c2me ≈ 0.45 > 0.1
        # sim(0.0, 0.0) = 1.0 >= 0.5 → episodic hit → effective recovery
        mentor = self._mentor_with_low_theta_u()
        self._store_at(mentor, 0.0)
        k = self._query(mentor, 0.0)
        self.assertTrue(k.stats["activated"])
        self.assertGreater(k.stats["u_c2me"], k.stats["theta_u"])
        self.assertTrue(k.stats["memory_exists"])
        self.assertTrue(k.stats["memory_available"])
        self.assertTrue(k.stats["retrieval_executed"])
        self.assertGreater(k.stats["contextual_candidates"], 0)
        self.assertGreater(k.stats["materializable_candidates"], 0)
        self.assertGreater(k.stats["recovered_candidates"], 0)
        self.assertFalse(k.stats["recovery_empty"])


class TestC11ThetaRSnapshot(unittest.TestCase):
    """C11 — temporal consistency of the consolidation threshold.

    All transitions of the same (env_id, agent_id, episode) must use the
    same theta_R value, computed from the pool state *before* the envelope
    is processed.  The episode reward enters the pool only after the closing
    transition of the episode is successfully stored.

    Helper: five pre-loaded episodes from five distinct agents make
    theta_R active (pool satisfies both min_samples=5 and min_agents=5).
    """

    ENV = "CartPole-v1"

    def _make_cfg(self) -> C2MEConfig:
        return C2MEConfig(
            memory=MemoryConfig(alpha=0.9),
            thresholds=ThresholdConfig(w_r=20, min_samples=5, min_agents=5),
            consolidation=ConsolidationConfig(theta_f=0.0, n_min=1),
        )

    def _mentor_with_active_pool(self) -> MentorAgent:
        """Return a mentor whose pool already has 5 distinct agents (pool size 5).
        theta_R is active.  Pool rewards: 4 × 300.0 + 1 × 500.0;
        Q0.75([300,300,300,300,500]) = 300.0;
        theta_R = max(200.0, 300.0) = 300.0.
        Adding another 500.0 (ep1 reward) moves Q0.75 to 450.0, making the
        'theta changes after ep1' assertion work in test_2.
        """
        mentor = MentorAgent(config=self._make_cfg(), encoder=DummyEncoder())
        for agent_id in range(4):
            mentor.receive_envelope(make_envelope([make_experience(
                episode=0, agent_id=agent_id, episode_reward=300.0, done=True,
            )]))
        mentor.receive_envelope(make_envelope([make_experience(
            episode=0, agent_id=4, episode_reward=500.0, done=True,
        )]))
        return mentor

    def test_1_all_transitions_of_same_episode_use_same_theta_r(self):
        """Ten transitions of the same episode must all carry the identical theta_R."""
        mentor = self._mentor_with_active_pool()
        txs = [
            make_experience(episode=1, agent_id=0, index=i,
                            episode_reward=999.0, done=(i == 9))
            for i in range(10)
        ]
        mentor.receive_envelope(make_envelope(txs))
        ep1_attrs = [
            r for r in mentor.role_attributions
            if r["episode"] == 1 and r["agent_id"] == 0
        ]
        self.assertEqual(len(ep1_attrs), 10)
        theta_values = {r["theta_r"] for r in ep1_attrs}
        self.assertEqual(len(theta_values), 1,
                         f"Expected one theta_R value, got: {theta_values}")

    def test_2_episode_reward_does_not_influence_its_own_threshold(self):
        """theta_R applied to ep1 must equal the pre-envelope value, not include
        ep1's own reward (999.0 >> 300.0)."""
        mentor = self._mentor_with_active_pool()
        theta_before = mentor.policy.reward_threshold(
            self.ENV, 1,
            mentor.reward_history(self.ENV),
            distinct_agents=len(set(mentor.reward_agents(self.ENV))),
        )
        self.assertIsNotNone(theta_before)

        mentor.receive_envelope(make_envelope([make_experience(
            episode=1, agent_id=0, episode_reward=999.0, done=True,
        )]))
        ep1_theta = next(
            r["theta_r"] for r in mentor.role_attributions
            if r["episode"] == 1 and r["agent_id"] == 0
        )
        self.assertAlmostEqual(ep1_theta, theta_before,
                               msg="theta_R for ep1 must not include ep1's reward")
        # After ep1, the pool contains 999.0 and theta_R changes.
        theta_after = mentor.policy.reward_threshold(
            self.ENV, 2,
            mentor.reward_history(self.ENV),
            distinct_agents=len(set(mentor.reward_agents(self.ENV))),
        )
        self.assertNotAlmostEqual(theta_after, theta_before,
                                  msg="After ep1, theta_R should reflect the new pool")

    def test_3_second_episode_can_use_first_episodes_reward(self):
        """Episode 2's theta_R is computed after ep1's reward is in the pool."""
        mentor = self._mentor_with_active_pool()
        # ep1 reward = 999.0 → pool will include it after ep1 is processed
        mentor.receive_envelope(make_envelope([make_experience(
            episode=1, agent_id=0, episode_reward=999.0, done=True,
        )]))
        pool_after_ep1 = mentor.reward_history(self.ENV)
        self.assertIn(999.0, pool_after_ep1)

        # ep2 snapshot is taken with the pool that includes 999.0
        mentor.receive_envelope(make_envelope([make_experience(
            episode=2, agent_id=0, episode_reward=300.0, done=True,
        )]))
        ep2_theta = next(
            r["theta_r"] for r in mentor.role_attributions
            if r["episode"] == 2 and r["agent_id"] == 0
        )
        # Pool for ep2 snapshot: [300]*4+[999] (oldest 300 rolled off w_r=20 not reached)
        expected_snapshot = mentor.policy.reward_threshold(
            self.ENV, 2, pool_after_ep1,
            distinct_agents=len(set(mentor.reward_agents(self.ENV))),
        )
        self.assertAlmostEqual(ep2_theta, expected_snapshot)

    def test_4_distributed_episode_reward_enters_pool_only_on_done(self):
        """Episode distributed across envelopes: reward enters pool only on done=True."""
        mentor = self._mentor_with_active_pool()
        theta_pre = mentor.policy.reward_threshold(
            self.ENV, 1,
            mentor.reward_history(self.ENV),
            distinct_agents=len(set(mentor.reward_agents(self.ENV))),
        )
        pool_before = mentor.reward_history(self.ENV)

        env1 = make_envelope([make_experience(episode=1, agent_id=0, index=i,
                                              episode_reward=500.0, done=False) for i in range(2)])
        env2 = make_envelope([make_experience(episode=1, agent_id=0, index=i + 2,
                                              episode_reward=500.0, done=False) for i in range(2)])
        env3 = make_envelope([make_experience(episode=1, agent_id=0, index=4,
                                              episode_reward=500.0, done=True)])
        mentor.receive_envelope(env1)
        self.assertEqual(mentor.reward_history(self.ENV), pool_before)
        self.assertNotIn(1, mentor._episode_rewards[self.ENV].get(0, {}))

        mentor.receive_envelope(env2)
        self.assertEqual(mentor.reward_history(self.ENV), pool_before)
        self.assertNotIn(1, mentor._episode_rewards[self.ENV].get(0, {}))

        mentor.receive_envelope(env3)
        self.assertEqual(mentor.reward_history(self.ENV), pool_before + [500.0])
        self.assertEqual(mentor._episode_rewards[self.ENV][0][1], 500.0)

        ep1_thetas = [
            r["theta_r"] for r in mentor.role_attributions
            if r["episode"] == 1 and r["agent_id"] == 0
        ]
        self.assertEqual(len(ep1_thetas), 5)
        self.assertTrue(all(t == theta_pre for t in ep1_thetas))

    def test_5_retries_do_not_duplicate_reward(self):
        """Re-sending an already-processed episode must not modify the pool."""
        mentor = self._mentor_with_active_pool()
        exp = make_experience(episode=1, agent_id=0,
                              episode_reward=400.0, done=True)
        env = make_envelope([exp])
        ack1 = mentor.receive_envelope(env)
        pool_after_first = list(mentor.reward_history(self.ENV))
        seen_after_first = set(mentor._seen_experience_ids)

        ack2 = mentor.receive_envelope(env)   # retry / duplicate
        pool_after_retry = list(mentor.reward_history(self.ENV))

        self.assertEqual(ack1.status, "accepted")
        self.assertEqual(ack2.status, "duplicate")
        self.assertEqual(pool_after_first, pool_after_retry,
                         "Pool must not change on a duplicate envelope")
        self.assertEqual(mentor._seen_experience_ids, seen_after_first)
        # Only one entry for ep1 in _episode_rewards[agent_id=0]
        self.assertIn(1, mentor._episode_rewards[self.ENV][0])

    def test_6_failure_before_pool_update_leaves_pool_unchanged(self):
        """If processing fails before the pool update, the pool must remain
        exactly as it was before the envelope arrived."""
        mentor = self._mentor_with_active_pool()
        pool_before = list(mentor.reward_history(self.ENV))

        # Make encode_experience raise so the exception is thrown before the
        # pool update (which happens inside the try block after storing).
        class FailEncoder(DummyEncoder):
            def encode_experience(self, exp):
                raise RuntimeError("encode_fail")

        mentor.encoder = FailEncoder()
        exp_fail = make_experience(episode=1, agent_id=0,
                                   episode_reward=999.0, done=True)
        with self.assertRaises(RuntimeError):
            mentor.receive_envelope(make_envelope([exp_fail]))

        self.assertEqual(mentor.reward_history(self.ENV), pool_before)
        self.assertNotIn(999.0, mentor.reward_history(self.ENV))
        self.assertNotIn(exp_fail.experience_id, mentor._seen_experience_ids)
        self.assertNotIn(1, mentor._episode_rewards[self.ENV].get(0, {}))

    def test_7_isolation_between_agents_and_envs(self):
        """Snapshots and pool updates use the correct (env_id, agent_id, episode).
        CartPole agent 0 and MsPacman agent 0 have fully independent pools.
        """
        cfg = C2MEConfig(
            memory=MemoryConfig(alpha=0.9),
            thresholds=ThresholdConfig(w_r=20, min_samples=5, min_agents=5),
            consolidation=ConsolidationConfig(theta_f=0.0, n_min=1),
        )
        mentor = MentorAgent(config=cfg, encoder=DummyEncoder())

        # CartPole: 5 agents × ep0 with reward=300
        for agent_id in range(5):
            mentor.receive_envelope(make_envelope([make_experience(
                env_id="CartPole-v1", episode=0, agent_id=agent_id,
                episode_reward=300.0, done=True,
            )]))
        # MsPacman: 1 agent × ep0 with reward=50 (pool too small → theta_R None)
        mentor.receive_envelope(make_envelope([make_experience(
            env_id="ALE/MsPacman-v5", episode=0, agent_id=0,
            episode_reward=50.0, done=True,
        )]))

        cart_pool = mentor.reward_history("CartPole-v1")
        pac_pool = mentor.reward_history("ALE/MsPacman-v5")
        self.assertEqual(cart_pool, [300.0] * 5)
        self.assertEqual(pac_pool, [50.0])

        # Snapshot for CartPole ep1 uses CartPole pool only.
        snap_cart = mentor.policy.reward_threshold(
            "CartPole-v1", 1, cart_pool,
            distinct_agents=len(set(mentor.reward_agents("CartPole-v1"))),
        )
        snap_pac = mentor.policy.reward_threshold(
            "ALE/MsPacman-v5", 1, pac_pool,
            distinct_agents=len(set(mentor.reward_agents("ALE/MsPacman-v5"))),
        )
        self.assertIsNotNone(snap_cart)
        self.assertIsNone(snap_pac,
                          "MsPacman pool has only 1 agent (< min_agents=5)")

        # Send ep1 to CartPole; its theta_R attribution must equal snap_cart.
        mentor.receive_envelope(make_envelope([make_experience(
            env_id="CartPole-v1", episode=1, agent_id=0,
            episode_reward=400.0, done=True,
        )]))
        ep1_theta = next(
            r["theta_r"] for r in mentor.role_attributions
            if r["env_id"] == "CartPole-v1" and r["episode"] == 1
        )
        self.assertAlmostEqual(ep1_theta, snap_cart)
        # MsPacman pool unchanged.
        self.assertEqual(mentor.reward_history("ALE/MsPacman-v5"), [50.0])



class TestC11EpisodeFinalization(unittest.TestCase):
    ENV = "CartPole-v1"

    def _cfg(self, **kw):
        defaults = dict(
            memory=MemoryConfig(alpha=0.9),
            thresholds=ThresholdConfig(w_r=20, min_samples=5, min_agents=5),
            consolidation=ConsolidationConfig(theta_f=0.0, n_min=1),
        )
        defaults.update(kw)
        return C2MEConfig(**defaults)

    def _mentor_active_pool(self):
        mentor = MentorAgent(config=self._cfg(), encoder=DummyEncoder())
        for agent_id in range(4):
            mentor.receive_envelope(make_envelope([make_experience(
                episode=0, agent_id=agent_id, episode_reward=300.0, done=True)]))
        mentor.receive_envelope(make_envelope([make_experience(
            episode=0, agent_id=4, episode_reward=500.0, done=True)]))
        return mentor

    def test_distributed_three_envelopes_constant_snapshot_and_single_reward(self):
        mentor = self._mentor_active_pool()
        theta_pre = mentor.policy.reward_threshold(
            self.ENV, 1, mentor.reward_history(self.ENV),
            distinct_agents=len(set(mentor.reward_agents(self.ENV))))
        pool_pre = mentor.reward_history(self.ENV)

        e1 = [make_experience(episode=1, agent_id=0, index=i, episode_reward=777.0, done=False) for i in range(2)]
        e2 = [make_experience(episode=1, agent_id=0, index=2 + i, episode_reward=777.0, done=False) for i in range(2)]
        e3 = [make_experience(episode=1, agent_id=0, index=4, episode_reward=777.0, done=True)]
        for env in (make_envelope(e1), make_envelope(e2), make_envelope(e3)):
            mentor.receive_envelope(env)

        self.assertEqual(mentor.reward_history(self.ENV), pool_pre + [777.0])
        self.assertEqual(mentor._episode_rewards[self.ENV][0][1], 777.0)
        thetas = [r["theta_r"] for r in mentor.role_attributions if r["episode"] == 1 and r["agent_id"] == 0]
        self.assertEqual(thetas, [theta_pre] * 5)

    def test_two_consecutive_episodes_in_same_envelope(self):
        mentor = self._mentor_active_pool()
        pool_pre = mentor.reward_history(self.ENV)
        theta_pre = mentor.policy.reward_threshold(
            self.ENV, 1, pool_pre, distinct_agents=len(set(mentor.reward_agents(self.ENV))))

        ep1 = [make_experience(episode=1, agent_id=0, index=i, episode_reward=100.0, done=(i == 1)) for i in range(2)]
        ep2 = [make_experience(episode=2, agent_id=0, index=10 + i, episode_reward=900.0, done=(i == 1)) for i in range(2)]
        mentor.receive_envelope(make_envelope(ep1 + ep2))

        self.assertEqual(mentor.reward_history(self.ENV), pool_pre + [100.0, 900.0])
        ep1_thetas = [r["theta_r"] for r in mentor.role_attributions if r["episode"] == 1 and r["agent_id"] == 0]
        ep2_thetas = [r["theta_r"] for r in mentor.role_attributions if r["episode"] == 2 and r["agent_id"] == 0]
        self.assertEqual(ep1_thetas, [theta_pre, theta_pre])
        expected_ep2 = mentor.policy.reward_threshold(
            self.ENV, 2, pool_pre + [100.0], distinct_agents=len(set(mentor.reward_agents(self.ENV))))
        # ep2 sees pool after ep1 finalized (includes 100.0, same agent set)
        self.assertEqual(ep2_thetas, [expected_ep2, expected_ep2])
        # In this setup theta_R stays at the floor+quantile value, but the pool did grow.
        self.assertEqual(mentor.reward_history(self.ENV), pool_pre + [100.0, 900.0])

    def test_previous_unfinished_episode_does_not_affect_next_threshold(self):
        mentor = self._mentor_active_pool()
        pool_pre = mentor.reward_history(self.ENV)
        theta_pre = mentor.policy.reward_threshold(
            self.ENV, 1, pool_pre, distinct_agents=len(set(mentor.reward_agents(self.ENV))))

        ep1_open = [make_experience(episode=1, agent_id=0, index=i, episode_reward=999.0, done=False) for i in range(2)]
        ep2_done = [make_experience(episode=2, agent_id=0, index=10 + i, episode_reward=100.0, done=(i == 1)) for i in range(2)]
        mentor.receive_envelope(make_envelope(ep1_open + ep2_done))

        # ep1 never finalized -> no 999.0 in pool; ep2 finalized and used pre-pool snapshot
        self.assertEqual(mentor.reward_history(self.ENV), pool_pre + [100.0])
        self.assertNotIn(1, mentor._episode_rewards[self.ENV].get(0, {}))
        self.assertIn(2, mentor._episode_rewards[self.ENV].get(0, {}))
        ep2_thetas = [r["theta_r"] for r in mentor.role_attributions if r["episode"] == 2 and r["agent_id"] == 0]
        self.assertEqual(ep2_thetas, [theta_pre, theta_pre])

    def test_resending_final_transition_does_not_duplicate_reward(self):
        mentor = self._mentor_active_pool()
        pool_pre = mentor.reward_history(self.ENV)
        final = make_experience(episode=1, agent_id=0, index=0, episode_reward=400.0, done=True)
        env = make_envelope([final])
        ack1 = mentor.receive_envelope(env)
        ack2 = mentor.receive_envelope(env)
        self.assertEqual(ack1.status, "accepted")
        self.assertEqual(ack2.status, "duplicate")
        self.assertEqual(mentor.reward_history(self.ENV), pool_pre + [400.0])
        self.assertEqual(mentor._episode_rewards[self.ENV][0][1], 400.0)
        self.assertEqual(len([k for k in mentor._episode_rewards[self.ENV][0].keys() if k == 1]), 1)

    def test_failure_on_final_transition_keeps_pool_unchanged(self):
        mentor = self._mentor_active_pool()
        pool_pre = mentor.reward_history(self.ENV)

        class FailOnFinalEncoder(DummyEncoder):
            def encode_experience(self, exp):
                if exp.done and exp.episode == 1:
                    raise RuntimeError("final_fail")
                return super().encode_experience(exp)

        mentor.encoder = FailOnFinalEncoder()
        partial = make_experience(episode=1, agent_id=0, index=0, episode_reward=555.0, done=False)
        final = make_experience(episode=1, agent_id=0, index=1, episode_reward=555.0, done=True)
        mentor.receive_envelope(make_envelope([partial]))
        self.assertEqual(mentor.reward_history(self.ENV), pool_pre)
        with self.assertRaises(RuntimeError):
            mentor.receive_envelope(make_envelope([final]))
        self.assertEqual(mentor.reward_history(self.ENV), pool_pre)
        self.assertNotIn(1, mentor._episode_rewards[self.ENV].get(0, {}))
        self.assertNotIn(final.experience_id, mentor._seen_experience_ids)
        # pending snapshot still exists so a retry can use the same theta_R
        self.assertIn((self.ENV, 0, 1), mentor._pending_episode_theta)

    def test_isolation_between_agents_and_envs_with_exact_histories(self):
        mentor = MentorAgent(config=self._cfg(), encoder=DummyEncoder())
        # Build active pool for CartPole only
        for agent_id in range(5):
            mentor.receive_envelope(make_envelope([make_experience(
                env_id="CartPole-v1", episode=0, agent_id=agent_id, episode_reward=300.0, done=True)]))
        cart_before = mentor.reward_history("CartPole-v1")
        pac_before = mentor.reward_history("ALE/MsPacman-v5")
        self.assertEqual(cart_before, [300.0] * 5)
        self.assertEqual(pac_before, [])

        mentor.receive_envelope(make_envelope([make_experience(
            env_id="ALE/MsPacman-v5", episode=0, agent_id=0, episode_reward=900.0, done=True)]))
        self.assertEqual(mentor.reward_history("CartPole-v1"), [300.0] * 5)
        self.assertEqual(mentor.reward_history("ALE/MsPacman-v5"), [900.0])
        self.assertEqual(mentor.reward_agents("CartPole-v1"), [0, 1, 2, 3, 4])
        self.assertEqual(mentor.reward_agents("ALE/MsPacman-v5"), [0])

    def test_window_eviction_keeps_last_20_rewards(self):
        cfg = self._cfg(thresholds=ThresholdConfig(w_r=20, min_samples=5, min_agents=1))
        mentor = MentorAgent(config=cfg, encoder=DummyEncoder())
        for ep in range(25):
            mentor.receive_envelope(make_envelope([make_experience(
                episode=ep, agent_id=0, episode_reward=float(ep), done=True)]))
        self.assertEqual(mentor.reward_history(self.ENV), [float(i) for i in range(5, 25)])
        self.assertEqual(len(mentor.reward_agents(self.ENV)), 20)


class TestC12ThetaUCohort(unittest.TestCase):
    ENV = "CartPole-v1"
    OTHER = "ALE/MsPacman-v5"

    def _mentor(self):
        return MentorAgent(config=C2MEConfig(), encoder=DummyEncoder())

    def _query(self, mentor, agent_id, episode, env_id=None):
        env_id = env_id or self.ENV
        return mentor.handle_query(mentor.build_query(env_id, agent_id, episode, 0.0, 0, 1.0, 0.1, False))

    def test_four_distinct_agents_do_not_activate_threshold(self):
        mentor = self._mentor()
        # 4 distinct agents, multiple samples each -> cohort not met.
        for i in range(20):
            k = self._query(mentor, agent_id=i % 4, episode=i)
            self.assertIsNone(k.stats["theta_u"])
            self.assertFalse(k.stats["activated"])

    def test_five_distinct_agents_can_compute_theta_u_when_enough_samples(self):
        mentor = self._mentor()
        # First 5 queries build history (threshold computed from prior history only).
        for agent_id in range(5):
            k = self._query(mentor, agent_id=agent_id, episode=agent_id)
        # 6th query sees 5 prior samples from 5 distinct agents -> theta_U computable.
        k = self._query(mentor, agent_id=0, episode=5)
        self.assertIsNotNone(k.stats["theta_u"])
        self.assertIn("activated", k.stats)

    def test_five_queries_same_agent_do_not_activate_threshold(self):
        mentor = self._mentor()
        for i in range(10):
            k = self._query(mentor, agent_id=0, episode=i)
            self.assertIsNone(k.stats["theta_u"])
            self.assertFalse(k.stats["activated"])

    def test_repetitions_do_not_substitute_missing_agents(self):
        mentor = self._mentor()
        # agents 0-3 appear many times, agent 4 never appears.
        for i in range(30):
            k = self._query(mentor, agent_id=i % 4, episode=i)
            self.assertIsNone(k.stats["theta_u"])
        # still no 5th distinct agent
        distinct = {int(x["agent_id"]) for x in mentor._novelty_history[self.ENV]}
        self.assertEqual(distinct, {0, 1, 2, 3})

    def test_histories_are_isolated_between_envs(self):
        mentor = self._mentor()
        for i in range(5):
            self._query(mentor, agent_id=i, episode=i, env_id=self.ENV)
        # other env has only one agent
        k_other = self._query(mentor, agent_id=0, episode=0, env_id=self.OTHER)
        self.assertIsNone(k_other.stats["theta_u"])
        self.assertEqual(len(mentor._novelty_history[self.OTHER]), 1)
        self.assertGreaterEqual(len(mentor._novelty_history[self.ENV]), 5)

    def test_no_future_leakage_for_theta_u(self):
        mentor = self._mentor()
        # Build deterministic cohort: 5 distinct agents, same context => low novelty values.
        seen = []
        for i in range(5):
            k = self._query(mentor, agent_id=i, episode=i)
            seen.append((k.stats["theta_u"], k.stats["u_c2me"]))
        # 6th query computes theta_u from previous 5 only (not including its own novelty).
        history_before = [dict(x) for x in mentor._novelty_history[self.ENV]]
        k6 = self._query(mentor, agent_id=0, episode=99)
        self.assertEqual([dict(x) for x in mentor._novelty_history[self.ENV]][:-1], history_before)
        # theta_u for 6th was based on history_before values
        expected = mentor.policy.novelty_threshold(
            self.ENV, 99,
            [float(x["novelty_u"]) for x in history_before],
            distinct_agents=len({int(x["agent_id"]) for x in history_before}),
        )
        self.assertEqual(k6.stats["theta_u"], expected)

    def test_quantile_uses_valid_cohort_values(self):
        mentor = MentorAgent(config=C2MEConfig(
            thresholds=ThresholdConfig(w_r=20, min_samples=5, min_agents=5, p_u=0.75)
        ), encoder=DummyEncoder())
        # manually seed ordered novelties from 5 distinct agents (4 each = 20)
        vals = [0.0, 0.1, 0.2, 0.3] * 5
        for idx, v in enumerate(vals):
            mentor._novelty_history[self.ENV].append(
                {"agent_id": idx % 5, "query_id": f"q{idx}", "episode": idx, "novelty_u": v}
            )
        k = self._query(mentor, agent_id=0, episode=100)
        # quantile of vals at 0.75
        from src.c2me.consolidation import quantile
        self.assertEqual(k.stats["theta_u"], quantile(vals, 0.75))


class TestC12ThetaUContract(unittest.TestCase):
    ENV = "CartPole-v1"

    def test_distinct_agents_contract(self):
        policy = ConsolidationPolicy(thresholds=ThresholdConfig(min_samples=5, min_agents=5, p_u=0.75))
        novelties = [0.0, 0.1, 0.2, 0.3, 0.4]
        self.assertIsNone(policy.novelty_threshold(self.ENV, 0, novelties, distinct_agents=None))
        self.assertIsNone(policy.novelty_threshold(self.ENV, 0, novelties, distinct_agents=0))
        self.assertIsNone(policy.novelty_threshold(self.ENV, 0, novelties, distinct_agents=4))
        self.assertIsNone(policy.novelty_threshold(self.ENV, 0, [0.1, 0.2], distinct_agents=5))
        self.assertEqual(policy.novelty_threshold(self.ENV, 0, novelties, distinct_agents=5), 0.3)
        self.assertEqual(policy.novelty_threshold(self.ENV, 0, novelties, distinct_agents=6), 0.3)

    def test_existing_callers_supply_distinct_agents(self):
        # MentorAgent is the only runtime caller and must pass distinct_agents.
        src = open("src/c2me/mentor.py").read()
        self.assertIn("novelty_threshold(", src)
        self.assertIn("distinct_agents=distinct_agents", src)


class TestC13AbstractAtomicity(unittest.TestCase):
    ENV = "CartPole-v1"

    def _mentor(self):
        cfg = C2MEConfig(
            memory=MemoryConfig(alpha=0.9),
            thresholds=ThresholdConfig(w_r=20, min_samples=1, min_agents=1, r_floor={self.ENV: 0.0}, p_r=0.0),
            consolidation=ConsolidationConfig(theta_f=0.0, n_min=1, theta_nov=0.99, eta_cons=0.1),
        )
        return MentorAgent(config=cfg, encoder=DummyEncoder())

    def _seed_active_cohort(self, mentor):
        # Build active theta_R cohort without consolidating (different env-irrelevant state not used).
        # Use direct reward history to avoid creating abstract prototypes as side effects.
        mentor._reward_history[self.ENV].extend([10.0] * 5)
        mentor._reward_agents[self.ENV].extend([0, 1, 2, 3, 4])

    def _snapshot_proto(self, mentor):
        protos = list(mentor.abstract.active(self.ENV))
        self.assertEqual(len(protos), 1)
        p = protos[0]
        return {
            "proto_id": p.proto_id,
            "centroid": tuple(p.centroid),
            "support_n": p.support_n,
            "quality_mean": p.quality_mean,
            "quality_var": p.quality_var,
            "confidence": p.confidence,
            "t_created": p.t_created,
            "t_updated": p.t_updated,
            "source_experience_ids": list(p.source_experience_ids),
            "action_summary": dict(p.action_summary),
            "archived": p.archived,
        }

    def test_existing_proto_update_rolls_back_after_exception(self):
        mentor = self._mentor()
        self._seed_active_cohort(mentor)
        # Create initial prototype.
        mentor.receive_envelope(make_envelope([make_experience(
            env_id=self.ENV, episode=10, agent_id=0, index=10, episode_reward=10.0, done=True, state=1.0)]))
        before = self._snapshot_proto(mentor)
        rec_before = len(list(mentor.episodic.records(self.ENV)))

        original_upsert = mentor.abstract.upsert
        upsert_calls = {"n": 0}
        def failing_upsert(proto):
            upsert_calls["n"] += 1
            original_upsert(proto)
            if upsert_calls["n"] == 1:
                # Fail after proto object was mutated and upserted.
                raise RuntimeError("boom-after-upsert")
            return proto
        mentor.abstract.upsert = failing_upsert

        exp = make_experience(env_id=self.ENV, episode=11, agent_id=0, index=11, episode_reward=10.0, done=True, state=1.0)
        with self.assertRaises(RuntimeError):
            mentor.receive_envelope(make_envelope([exp]))

        after = self._snapshot_proto(mentor)
        self.assertEqual(after, before)
        self.assertEqual(len(list(mentor.episodic.records(self.ENV))), rec_before)
        self.assertNotIn(exp.experience_id, mentor._seen_experience_ids)

    def test_new_proto_insert_rolls_back_after_exception(self):
        mentor = self._mentor()
        self._seed_active_cohort(mentor)
        self.assertEqual(list(mentor.abstract.active(self.ENV)), [])
        original_upsert = mentor.abstract.upsert
        def failing_upsert(proto):
            original_upsert(proto)
            raise RuntimeError("boom-new")
        mentor.abstract.upsert = failing_upsert
        exp = make_experience(env_id=self.ENV, episode=10, agent_id=0, index=10, episode_reward=10.0, done=True, state=2.0)
        rec_before = len(list(mentor.episodic.records(self.ENV)))
        with self.assertRaises(RuntimeError):
            mentor.receive_envelope(make_envelope([exp]))
        self.assertEqual(list(mentor.abstract.active(self.ENV)), [])
        self.assertEqual(len(list(mentor.episodic.records(self.ENV))), rec_before)
        self.assertNotIn(exp.experience_id, mentor._seen_experience_ids)

    def test_retry_after_failed_consolidation_has_no_duplication(self):
        mentor = self._mentor()
        self._seed_active_cohort(mentor)
        # create existing proto
        mentor.receive_envelope(make_envelope([make_experience(
            env_id=self.ENV, episode=10, agent_id=0, index=10, episode_reward=10.0, done=True, state=1.0)]))
        before = self._snapshot_proto(mentor)
        original_upsert = mentor.abstract.upsert
        state = {"fail": True}
        def failing_once(proto):
            original_upsert(proto)
            if state["fail"]:
                state["fail"] = False
                raise RuntimeError("boom-once")
        mentor.abstract.upsert = failing_once
        exp = make_experience(env_id=self.ENV, episode=11, agent_id=0, index=11, episode_reward=10.0, done=True, state=1.0)
        with self.assertRaises(RuntimeError):
            mentor.receive_envelope(make_envelope([exp]))
        self.assertEqual(self._snapshot_proto(mentor), before)

        mentor.abstract.upsert = original_upsert
        ack = mentor.receive_envelope(make_envelope([exp]))
        self.assertEqual(ack.status, "accepted")
        after = self._snapshot_proto(mentor)
        self.assertEqual(after["support_n"], before["support_n"] + 1)
        self.assertEqual(after["source_experience_ids"].count(exp.experience_id), 1)
        rec = mentor.episodic.get(self.ENV, exp.experience_id)
        self.assertIsNotNone(rec)
        self.assertEqual(rec.consolidated_proto_ids.count(before["proto_id"]), 1)

    def test_multiple_prototypes_rollback_and_receive_envelope_atomic(self):
        mentor = self._mentor()
        self._seed_active_cohort(mentor)
        # Two distinct prototypes (different states/centroids).
        mentor.receive_envelope(make_envelope([make_experience(
            env_id=self.ENV, episode=10, agent_id=0, index=10, episode_reward=10.0, done=True, state=1.0)]))
        mentor.receive_envelope(make_envelope([make_experience(
            env_id=self.ENV, episode=11, agent_id=1, index=11, episode_reward=10.0, done=True, state=99.0)]))
        protos_before = sorted([
            {**self._snapshot_proto_one(p)} for p in mentor.abstract.active(self.ENV)
        ], key=lambda x: x["proto_id"])
        self.assertEqual(len(protos_before), 2)
        rec_before = len(list(mentor.episodic.records(self.ENV)))
        rewards_before = mentor.reward_history(self.ENV)
        agents_before = mentor.reward_agents(self.ENV)

        original_upsert = mentor.abstract.upsert
        def fail_after_update(proto):
            original_upsert(proto)
            raise RuntimeError("boom-multi")
        mentor.abstract.upsert = fail_after_update
        # Closing transition (done=True) to verify reward/pending/finalized rollback too.
        exp = make_experience(env_id=self.ENV, episode=12, agent_id=2, index=12, episode_reward=777.0, done=True, state=1.0)
        with self.assertRaises(RuntimeError):
            mentor.receive_envelope(make_envelope([exp]))

        protos_after = sorted([
            {**self._snapshot_proto_one(p)} for p in mentor.abstract.active(self.ENV)
        ], key=lambda x: x["proto_id"])
        self.assertEqual(protos_after, protos_before)
        self.assertEqual(len(list(mentor.episodic.records(self.ENV))), rec_before)
        self.assertEqual(mentor.reward_history(self.ENV), rewards_before)
        self.assertEqual(mentor.reward_agents(self.ENV), agents_before)
        self.assertNotIn(exp.experience_id, mentor._seen_experience_ids)
        self.assertNotIn((self.ENV, 2, 12), mentor._finalized_episode_theta)

    def _snapshot_proto_one(self, p):
        return {
            "proto_id": p.proto_id,
            "centroid": tuple(p.centroid),
            "support_n": p.support_n,
            "quality_mean": p.quality_mean,
            "quality_var": p.quality_var,
            "confidence": p.confidence,
            "t_created": p.t_created,
            "t_updated": p.t_updated,
            "source_experience_ids": list(p.source_experience_ids),
            "action_summary": dict(p.action_summary),
            "archived": p.archived,
        }


class TestC14RollbackRestoresEnvKeyExistence(unittest.TestCase):
    ENV = "CartPole-v1"

    def _mentor(self, max_episodic_records=None):
        cfg = C2MEConfig(
            memory=MemoryConfig(alpha=0.9, max_episodic_records=max_episodic_records),
            thresholds=ThresholdConfig(w_r=20, min_samples=1, min_agents=1, r_floor={self.ENV: 0.0}, p_r=0.0),
            consolidation=ConsolidationConfig(enabled=True, theta_f=0.0, n_min=1),
        )
        m = MentorAgent(config=cfg, encoder=DummyEncoder())
        m._reward_history[self.ENV].extend([10.0] * 5)
        m._reward_agents[self.ENV].extend([0, 1, 2, 3, 4])
        return m

    def test_1_missing_env_key_not_created_on_episodic_failure(self):
        mentor = self._mentor()
        env = self.ENV
        # Ensure episodic key absent; other structures also absent.
        mentor.episodic._records.pop(env, None)
        mentor.abstract._prototypes.pop(env, None)
        mentor.familiarity._contexts.pop(env, None)
        self.assertNotIn(env, mentor.episodic._records)
        had_context = mentor.episodic.has_context(env)

        original = mentor.policy.maybe_consolidate
        def boom(*args, **kwargs):
            raise RuntimeError("boom")
        mentor.policy.maybe_consolidate = boom

        exp = make_experience(env_id=env, episode=0, agent_id=0, index=0, episode_reward=1.0, done=False, state=0.0)
        with self.assertRaises(RuntimeError):
            mentor.receive_envelope(make_envelope([exp]))

        self.assertNotIn(env, mentor.episodic._records)
        self.assertEqual(mentor.episodic.has_context(env), had_context)

    def test_2_missing_env_key_not_created_on_abstract_failure(self):
        mentor = self._mentor()
        env = self.ENV
        mentor.episodic._records.pop(env, None)
        mentor.abstract._prototypes.pop(env, None)
        self.assertNotIn(env, mentor.abstract._prototypes)

        original_upsert = mentor.abstract.upsert
        def boom(proto):
            original_upsert(proto)
            raise RuntimeError("boom")
        mentor.abstract.upsert = boom

        exp = make_experience(env_id=env, episode=0, agent_id=0, index=0, episode_reward=10.0, done=True, state=1.0)
        with self.assertRaises(RuntimeError):
            mentor.receive_envelope(make_envelope([exp]))

        self.assertNotIn(env, mentor.abstract._prototypes)

    def test_3_existing_env_keeps_key_and_restores_state(self):
        mentor = self._mentor()
        env = self.ENV
        mentor.register_env(env)
        e1 = make_experience(env_id=env, episode=0, agent_id=0, index=0, episode_reward=10.0, done=True, state=1.0)
        mentor.receive_envelope(make_envelope([e1]))
        before_epi_key = env in mentor.episodic._records
        before_abs_key = env in mentor.abstract._prototypes
        before_ids = [r.experience.experience_id for r in mentor.episodic.records(env)]
        before_abs = copy.deepcopy(mentor.abstract._prototypes[env])
        before_order = list(mentor.episodic._records[env])
        before_maxlen = mentor.episodic._records[env].maxlen

        original_upsert = mentor.abstract.upsert
        def boom(proto):
            original_upsert(proto)
            raise RuntimeError("boom")
        mentor.abstract.upsert = boom
        e2 = make_experience(env_id=env, episode=1, agent_id=0, index=1, episode_reward=10.0, done=True, state=1.0)
        with self.assertRaises(RuntimeError):
            mentor.receive_envelope(make_envelope([e2]))

        self.assertEqual((env in mentor.episodic._records), before_epi_key)
        self.assertEqual((env in mentor.abstract._prototypes), before_abs_key)
        self.assertEqual([r.experience.experience_id for r in mentor.episodic.records(env)], before_ids)
        self.assertEqual(mentor.abstract._prototypes[env], before_abs)
        self.assertEqual(list(mentor.episodic._records[env]), before_order)
        self.assertEqual(mentor.episodic._records[env].maxlen, before_maxlen)

    def test_4_full_deque_restores_content_order_maxlen(self):
        mentor = self._mentor(max_episodic_records=2)
        env = self.ENV
        e1 = make_experience(env_id=env, episode=0, agent_id=0, index=0, episode_reward=1.0, done=False)
        e2 = make_experience(env_id=env, episode=1, agent_id=0, index=1, episode_reward=1.0, done=False)
        mentor.receive_envelope(make_envelope([e1, e2]))
        before = [r.experience.experience_id for r in mentor.episodic.records(env)]
        before_maxlen = mentor.episodic._records[env].maxlen

        original = mentor.policy.maybe_consolidate
        def boom(*args, **kwargs):
            raise RuntimeError("boom")
        mentor.policy.maybe_consolidate = boom
        e3 = make_experience(env_id=env, episode=2, agent_id=0, index=2, episode_reward=1.0, done=False)
        with self.assertRaises(RuntimeError):
            mentor.receive_envelope(make_envelope([e3]))

        self.assertEqual([r.experience.experience_id for r in mentor.episodic.records(env)], before)
        self.assertEqual(mentor.episodic._records[env].maxlen, before_maxlen)

    def test_5_retry_after_rollback_processes_once_no_spurious_structures(self):
        mentor = self._mentor()
        env = self.ENV
        mentor.episodic._records.pop(env, None)
        mentor.abstract._prototypes.pop(env, None)
        exp = make_experience(env_id=env, episode=0, agent_id=0, index=0, episode_reward=10.0, done=True, state=1.0)

        original = mentor.policy.maybe_consolidate
        state = {"fail": True}
        def fail_once(*args, **kwargs):
            if state["fail"]:
                state["fail"] = False
                raise RuntimeError("boom")
            return original(*args, **kwargs)
        mentor.policy.maybe_consolidate = fail_once

        with self.assertRaises(RuntimeError):
            mentor.receive_envelope(make_envelope([exp]))
        self.assertNotIn(exp.experience_id, mentor._seen_experience_ids)
        # After rollback, env key may or may not exist depending on pre-state; here it did not.
        self.assertNotIn(env, mentor.episodic._records)
        self.assertNotIn(env, mentor.abstract._prototypes)

        mentor.policy.maybe_consolidate = original
        ack = mentor.receive_envelope(make_envelope([exp]))
        self.assertEqual(ack.status, "accepted")
        self.assertEqual([r.experience.experience_id for r in mentor.episodic.records(env)].count(exp.experience_id), 1)
        ack2 = mentor.receive_envelope(make_envelope([exp]))
        self.assertEqual(ack2.status, "duplicate")

    def test_6_full_c11_c13_integration_preserves_key_existence(self):
        cfg = C2MEConfig(
            memory=MemoryConfig(alpha=0.9, max_episodic_records=2),
            thresholds=ThresholdConfig(w_r=20, min_samples=1, min_agents=1, r_floor={self.ENV: 0.0}, p_r=0.0),
            consolidation=ConsolidationConfig(enabled=False),
        )
        mentor = MentorAgent(config=cfg, encoder=DummyEncoder())
        env = self.ENV
        # env keys absent initially
        self.assertNotIn(env, mentor.episodic._records)
        self.assertNotIn(env, mentor.abstract._prototypes)

        # Force failure after close mutation on a terminal experience in a fresh env.
        class BoomAfterPop(dict):
            def pop(self, key, default=None):
                if key == (env, 7, 99):
                    raise RuntimeError("boom-after-close")
                return super().pop(key, default)
        mentor._pending_episode_theta = BoomAfterPop(mentor._pending_episode_theta)

        terminal = make_experience(env_id=env, episode=99, agent_id=7, index=99, episode_reward=777.0, done=True)
        with self.assertRaises(RuntimeError):
            mentor.receive_envelope(make_envelope([terminal]))

        # No spurious env structures should remain.
        self.assertNotIn(env, mentor.episodic._records)
        self.assertNotIn(env, mentor.abstract._prototypes)
        self.assertNotIn(env, mentor._reward_history)
        self.assertNotIn(env, mentor._reward_agents)
        self.assertNotIn(env, mentor._episode_rewards)
        self.assertNotIn(terminal.experience_id, mentor._seen_experience_ids)
        # pending snapshot preserved for retry (C11 contract)
        self.assertIn((env, 7, 99), mentor._pending_episode_theta)
        self.assertNotIn((env, 7, 99), mentor._finalized_episode_theta)


class TestC13EpisodicRollbackDeque(unittest.TestCase):
    ENV = "CartPole-v1"

    def _mentor(self, max_episodic_records=None):
        cfg = C2MEConfig(
            memory=MemoryConfig(alpha=0.9, max_episodic_records=max_episodic_records),
            thresholds=ThresholdConfig(w_r=20, min_samples=1, min_agents=1, r_floor={self.ENV: 0.0}, p_r=0.0),
            consolidation=ConsolidationConfig(enabled=True, theta_f=0.0, n_min=1),
        )
        m = MentorAgent(config=cfg, encoder=DummyEncoder())
        # Active theta_R cohort so maybe_consolidate path is reachable.
        m._reward_history[self.ENV].extend([10.0] * 5)
        m._reward_agents[self.ENV].extend([0, 1, 2, 3, 4])
        return m

    def _ids(self, mentor):
        return [r.experience.experience_id for r in mentor.episodic.records(self.ENV)]

    def _force_fail_after_append(self, mentor):
        original = mentor.policy.maybe_consolidate
        def boom(*args, **kwargs):
            raise RuntimeError("boom-after-append")
        mentor.policy.maybe_consolidate = boom
        return original

    def test_a_no_limit_restores_initial_state(self):
        mentor = self._mentor(max_episodic_records=None)
        exp = make_experience(env_id=self.ENV, episode=0, agent_id=0, index=0, episode_reward=1.0, done=False)
        self._force_fail_after_append(mentor)
        before = self._ids(mentor)
        with self.assertRaises(RuntimeError):
            mentor.receive_envelope(make_envelope([exp]))
        self.assertEqual(self._ids(mentor), before)
        self.assertNotIn(exp.experience_id, mentor._seen_experience_ids)

    def test_b_limited_with_space_restores_exact_state(self):
        mentor = self._mentor(max_episodic_records=3)
        e1 = make_experience(env_id=self.ENV, episode=0, agent_id=0, index=0, episode_reward=1.0, done=False)
        e2 = make_experience(env_id=self.ENV, episode=1, agent_id=0, index=1, episode_reward=1.0, done=False)
        mentor.receive_envelope(make_envelope([e1, e2]))
        before = self._ids(mentor)
        self.assertEqual(before, [e1.experience_id, e2.experience_id])

        self._force_fail_after_append(mentor)
        new = make_experience(env_id=self.ENV, episode=2, agent_id=0, index=2, episode_reward=1.0, done=False)
        with self.assertRaises(RuntimeError):
            mentor.receive_envelope(make_envelope([new]))
        self.assertEqual(self._ids(mentor), before)
        self.assertNotIn(new.experience_id, mentor._seen_experience_ids)

    def test_c_limited_full_restores_evicted_oldest_and_order(self):
        mentor = self._mentor(max_episodic_records=2)
        e1 = make_experience(env_id=self.ENV, episode=0, agent_id=0, index=0, episode_reward=1.0, done=False)
        e2 = make_experience(env_id=self.ENV, episode=1, agent_id=0, index=1, episode_reward=1.0, done=False)
        mentor.receive_envelope(make_envelope([e1, e2]))
        before = self._ids(mentor)
        self.assertEqual(before, [e1.experience_id, e2.experience_id])

        self._force_fail_after_append(mentor)
        new = make_experience(env_id=self.ENV, episode=2, agent_id=0, index=2, episode_reward=1.0, done=False)
        with self.assertRaises(RuntimeError):
            mentor.receive_envelope(make_envelope([new]))

        after = self._ids(mentor)
        self.assertEqual(after, before)
        self.assertIn(e1.experience_id, after)
        self.assertNotIn(new.experience_id, after)
        self.assertEqual(len(mentor.episodic._records[self.ENV]), 2)

    def test_d_retry_after_full_deque_failure_processes_once(self):
        mentor = self._mentor(max_episodic_records=2)
        e1 = make_experience(env_id=self.ENV, episode=0, agent_id=0, index=0, episode_reward=1.0, done=False)
        e2 = make_experience(env_id=self.ENV, episode=1, agent_id=0, index=1, episode_reward=1.0, done=False)
        mentor.receive_envelope(make_envelope([e1, e2]))
        new = make_experience(env_id=self.ENV, episode=2, agent_id=0, index=2, episode_reward=1.0, done=False)

        original = mentor.policy.maybe_consolidate
        state = {"fail": True}
        def fail_once(*args, **kwargs):
            if state["fail"]:
                state["fail"] = False
                raise RuntimeError("boom-once")
            return original(*args, **kwargs)
        mentor.policy.maybe_consolidate = fail_once

        with self.assertRaises(RuntimeError):
            mentor.receive_envelope(make_envelope([new]))
        self.assertEqual(self._ids(mentor), [e1.experience_id, e2.experience_id])

        mentor.policy.maybe_consolidate = original
        ack = mentor.receive_envelope(make_envelope([new]))
        self.assertEqual(ack.status, "accepted")
        ids = self._ids(mentor)
        self.assertEqual(ids, [e2.experience_id, new.experience_id])  # capacity policy preserved
        self.assertEqual(ids.count(new.experience_id), 1)
        # duplicate retry
        ack2 = mentor.receive_envelope(make_envelope([new]))
        self.assertEqual(ack2.status, "duplicate")
        self.assertEqual(self._ids(mentor), [e2.experience_id, new.experience_id])

    def test_e_integration_with_close_restores_all_transactional_state(self):
        cfg = C2MEConfig(
            memory=MemoryConfig(alpha=0.9, max_episodic_records=2),
            thresholds=ThresholdConfig(w_r=20, min_samples=1, min_agents=1, r_floor={self.ENV: 0.0}, p_r=0.0),
            consolidation=ConsolidationConfig(enabled=False),
        )
        mentor = MentorAgent(config=cfg, encoder=DummyEncoder())
        # Fill episodic memory.
        e1 = make_experience(env_id=self.ENV, episode=0, agent_id=0, index=0, episode_reward=1.0, done=False)
        e2 = make_experience(env_id=self.ENV, episode=1, agent_id=0, index=1, episode_reward=1.0, done=False)
        mentor.receive_envelope(make_envelope([e1, e2]))

        # Build one existing familiarity record for terminal agent context key by pre-processing.
        # (familiarity state will be captured before failing terminal experience)
        before_ids = self._ids(mentor)
        before_seen = set(mentor._seen_experience_ids)
        before_fam = copy.deepcopy(mentor.familiarity._contexts)
        before_abs = copy.deepcopy(mentor.abstract._prototypes)
        before_rewards = copy.deepcopy(mentor._episode_rewards)
        before_reward_hist = copy.deepcopy(mentor._reward_history)
        before_reward_agents = copy.deepcopy(mentor._reward_agents)
        before_pending = copy.deepcopy(mentor._pending_episode_theta)
        before_finalized = copy.deepcopy(mentor._finalized_episode_theta)
        before_order = copy.deepcopy(mentor._finalized_episode_order)

        # Force exception after close-state mutation (after finalized snapshot stored).
        class BoomAfterPop(dict):
            def pop(self, key, default=None):
                if key == (self_env, 7, 99):
                    raise RuntimeError("boom-after-close")
                return super().pop(key, default)
        self_env = self.ENV
        mentor._pending_episode_theta = BoomAfterPop(mentor._pending_episode_theta)

        terminal = make_experience(env_id=self.ENV, episode=99, agent_id=7, index=99, episode_reward=777.0, done=True)
        with self.assertRaises(RuntimeError):
            mentor.receive_envelope(make_envelope([terminal]))

        self.assertEqual(self._ids(mentor), before_ids)
        self.assertEqual(mentor._seen_experience_ids, before_seen)
        self.assertEqual(mentor.familiarity._contexts, before_fam)
        self.assertEqual(mentor.abstract._prototypes, before_abs)
        self.assertEqual(mentor._episode_rewards, before_rewards)
        self.assertEqual(mentor._reward_history, before_reward_hist)
        self.assertEqual(mentor._reward_agents, before_reward_agents)
        # Pending snapshot is intentionally preserved for retry (C11 contract); finalization is rolled back.
        expected_pending = dict(before_pending)
        expected_pending[(self.ENV, 7, 99)] = None
        self.assertEqual(mentor._pending_episode_theta, expected_pending)
        self.assertEqual(mentor._finalized_episode_theta, before_finalized)
        # order key may exist as empty deque after rollback; no finalized entries must remain.
        self.assertNotIn((7, 99), list(mentor._finalized_episode_order.get(self.ENV, [])))


class TestC11LateArrivals(unittest.TestCase):
    ENV = "CartPole-v1"

    def _cfg(self, **kw):
        defaults = dict(
            memory=MemoryConfig(alpha=0.9),
            thresholds=ThresholdConfig(w_r=20, min_samples=5, min_agents=5),
            consolidation=ConsolidationConfig(theta_f=0.0, n_min=1),
        )
        defaults.update(kw)
        return C2MEConfig(**defaults)

    def _mentor_active_pool(self, retention=4096):
        mentor = MentorAgent(config=self._cfg(), encoder=DummyEncoder(), finalized_snapshot_retention=retention)
        for agent_id in range(4):
            mentor.receive_envelope(make_envelope([make_experience(
                episode=0, agent_id=agent_id, episode_reward=300.0, done=True)]))
        mentor.receive_envelope(make_envelope([make_experience(
            episode=0, agent_id=4, episode_reward=500.0, done=True)]))
        return mentor

    def test_1_late_experience_after_close_uses_original_snapshot(self):
        mentor = self._mentor_active_pool()
        theta_pre = mentor.policy.reward_threshold(
            self.ENV, 1, mentor.reward_history(self.ENV),
            distinct_agents=len(set(mentor.reward_agents(self.ENV))))
        final = make_experience(episode=1, agent_id=0, index=0, episode_reward=500.0, done=True)
        mentor.receive_envelope(make_envelope([final]))
        self.assertEqual(mentor._finalized_episode_theta[(self.ENV, 0, 1)], theta_pre)
        pool_after_close = mentor.reward_history(self.ENV)

        # Mutate pool so a recomputation would differ.
        mentor._reward_history[self.ENV].clear()
        mentor._reward_history[self.ENV].extend([999.0] * 20)
        mentor._reward_agents[self.ENV].clear()
        mentor._reward_agents[self.ENV].extend([0, 1, 2, 3, 4] * 4)
        recomputed = mentor.policy.reward_threshold(
            self.ENV, 1, mentor.reward_history(self.ENV),
            distinct_agents=len(set(mentor.reward_agents(self.ENV))))
        self.assertNotEqual(recomputed, theta_pre)

        late = make_experience(episode=1, agent_id=0, index=99, episode_reward=1.0, done=False)
        mentor.receive_envelope(make_envelope([late]))
        late_attr = [r for r in mentor.role_attributions if r["experience_id"] == late.experience_id][0]
        self.assertEqual(late_attr["theta_r"], theta_pre)
        self.assertEqual(late_attr["theta_r_snapshot_status"], "finalized")
        # Reward was not added again (pool remains mutated exactly as we set it).
        self.assertEqual(mentor.reward_history(self.ENV), [999.0] * 20)
        self.assertEqual(mentor.reward_agents(self.ENV), [0, 1, 2, 3, 4] * 4)
        self.assertEqual(mentor._episode_rewards[self.ENV][0][1], 500.0)

    def test_2_finalized_none_snapshot_is_preserved(self):
        mentor = MentorAgent(config=self._cfg(), encoder=DummyEncoder())
        # No active cohort yet -> theta_R is None
        final = make_experience(episode=1, agent_id=0, index=0, episode_reward=100.0, done=True)
        mentor.receive_envelope(make_envelope([final]))
        self.assertIsNone(mentor._finalized_episode_theta[(self.ENV, 0, 1)])

        # Make cohort active afterwards.
        for agent_id in range(5):
            mentor.receive_envelope(make_envelope([make_experience(
                episode=10 + agent_id, agent_id=agent_id, episode_reward=300.0, done=True)]))
        active = mentor.policy.reward_threshold(
            self.ENV, 99, mentor.reward_history(self.ENV),
            distinct_agents=len(set(mentor.reward_agents(self.ENV))))
        self.assertIsNotNone(active)

        late = make_experience(episode=1, agent_id=0, index=99, episode_reward=999.0, done=False)
        mentor.receive_envelope(make_envelope([late]))
        late_attr = [r for r in mentor.role_attributions if r["experience_id"] == late.experience_id][0]
        self.assertIsNone(late_attr["theta_r"])
        self.assertEqual(late_attr["theta_r_snapshot_status"], "finalized")
        # Original reward remains; no duplicate.
        self.assertEqual(mentor._episode_rewards[self.ENV][0][1], 100.0)

    def test_3_isolation_between_episodes_same_agent_env(self):
        mentor = self._mentor_active_pool()
        theta_ep1 = mentor.policy.reward_threshold(
            self.ENV, 1, mentor.reward_history(self.ENV), distinct_agents=len(set(mentor.reward_agents(self.ENV))))
        mentor.receive_envelope(make_envelope([make_experience(
            episode=1, agent_id=0, index=0, episode_reward=100.0, done=True)]))
        # ep2 sees pool including ep1 reward
        theta_ep2 = mentor.policy.reward_threshold(
            self.ENV, 2, mentor.reward_history(self.ENV), distinct_agents=len(set(mentor.reward_agents(self.ENV))))
        mentor.receive_envelope(make_envelope([make_experience(
            episode=2, agent_id=0, index=1, episode_reward=900.0, done=True)]))
        self.assertEqual(mentor._finalized_episode_theta[(self.ENV, 0, 1)], theta_ep1)
        self.assertEqual(mentor._finalized_episode_theta[(self.ENV, 0, 2)], theta_ep2)
        # late arrivals keep their own snapshots
        late1 = make_experience(episode=1, agent_id=0, index=10, episode_reward=1.0, done=False)
        late2 = make_experience(episode=2, agent_id=0, index=11, episode_reward=1.0, done=False)
        mentor.receive_envelope(make_envelope([late1, late2]))
        t1 = [r["theta_r"] for r in mentor.role_attributions if r["experience_id"] == late1.experience_id][0]
        t2 = [r["theta_r"] for r in mentor.role_attributions if r["experience_id"] == late2.experience_id][0]
        self.assertEqual(t1, theta_ep1)
        self.assertEqual(t2, theta_ep2)

    def test_4_isolation_between_agents_and_envs(self):
        mentor = MentorAgent(config=self._cfg(), encoder=DummyEncoder())
        # finalize CartPole agent 0 episode 1 with None snapshot
        mentor.receive_envelope(make_envelope([make_experience(
            env_id="CartPole-v1", episode=1, agent_id=0, index=0, episode_reward=100.0, done=True)]))
        # activate pool in Pacman and finalize episode 1
        for aid in range(5):
            mentor.receive_envelope(make_envelope([make_experience(
                env_id="ALE/MsPacman-v5", episode=0, agent_id=aid, index=aid, episode_reward=300.0, done=True)]))
        theta_pac = mentor.policy.reward_threshold(
            "ALE/MsPacman-v5", 1, mentor.reward_history("ALE/MsPacman-v5"),
            distinct_agents=len(set(mentor.reward_agents("ALE/MsPacman-v5"))))
        mentor.receive_envelope(make_envelope([make_experience(
            env_id="ALE/MsPacman-v5", episode=1, agent_id=0, index=100, episode_reward=400.0, done=True)]))

        self.assertIsNone(mentor._finalized_episode_theta[("CartPole-v1", 0, 1)])
        self.assertEqual(mentor._finalized_episode_theta[("ALE/MsPacman-v5", 0, 1)], theta_pac)
        self.assertNotIn(("ALE/MsPacman-v5", 0, 1), [(k[0], k[1], k[2]) for k in mentor._finalized_episode_theta if k[0] == "CartPole-v1" and k[1] == 0 and k[2] == 1])

    def test_5_idempotent_close_does_not_duplicate_or_change_snapshot(self):
        mentor = self._mentor_active_pool()
        pool_before = mentor.reward_history(self.ENV)
        terminal = make_experience(episode=1, agent_id=0, index=0, episode_reward=500.0, done=True)
        env = make_envelope([terminal])
        ack1 = mentor.receive_envelope(env)
        snap_after = mentor._finalized_episode_theta[(self.ENV, 0, 1)]
        pool_after = mentor.reward_history(self.ENV)
        ack2 = mentor.receive_envelope(env)
        self.assertEqual(ack1.status, "accepted")
        self.assertEqual(ack2.status, "duplicate")
        self.assertEqual(mentor._finalized_episode_theta[(self.ENV, 0, 1)], snap_after)
        self.assertEqual(mentor.reward_history(self.ENV), pool_after)
        self.assertEqual(mentor._episode_rewards[self.ENV][0][1], 500.0)
        self.assertEqual(len(pool_after), len(pool_before) + 1)

    def test_6_bounded_deterministic_retention_per_env(self):
        mentor = MentorAgent(config=self._cfg(thresholds=ThresholdConfig(w_r=20, min_samples=1, min_agents=1)),
                             encoder=DummyEncoder(), finalized_snapshot_retention=2)
        for ep in range(3):
            mentor.receive_envelope(make_envelope([make_experience(
                env_id="CartPole-v1", episode=ep, agent_id=0, index=ep, episode_reward=float(ep), done=True)]))
        mentor.receive_envelope(make_envelope([make_experience(
            env_id="ALE/MsPacman-v5", episode=0, agent_id=0, index=100, episode_reward=9.0, done=True)]))

        cart_keys = [k for k in mentor._finalized_episode_theta if k[0] == "CartPole-v1"]
        pac_keys = [k for k in mentor._finalized_episode_theta if k[0] == "ALE/MsPacman-v5"]
        self.assertEqual(set(cart_keys), {("CartPole-v1", 0, 1), ("CartPole-v1", 0, 2)})
        self.assertEqual(set(pac_keys), {("ALE/MsPacman-v5", 0, 0)})
        # Evicted snapshot is not silently recomputed.
        late_evicted = make_experience(env_id="CartPole-v1", episode=0, agent_id=0, index=999, episode_reward=999.0, done=False)
        mentor.receive_envelope(make_envelope([late_evicted]))
        attr = [r for r in mentor.role_attributions if r["experience_id"] == late_evicted.experience_id][0]
        self.assertIsNone(attr["theta_r"])
        self.assertEqual(attr["theta_r_snapshot_status"], "finalized_snapshot_evicted")

    def test_7_failure_during_close_is_atomic_and_retry_consistent(self):
        mentor = self._mentor_active_pool()
        pool_before = mentor.reward_history(self.ENV)
        agents_before = mentor.reward_agents(self.ENV)

        class FailOnFinal(DummyEncoder):
            def encode_experience(self, exp):
                if exp.done and exp.episode == 1:
                    raise RuntimeError("boom")
                return super().encode_experience(exp)

        mentor.encoder = FailOnFinal()
        terminal = make_experience(episode=1, agent_id=0, index=1, episode_reward=777.0, done=True)
        with self.assertRaises(RuntimeError):
            mentor.receive_envelope(make_envelope([terminal]))

        self.assertEqual(mentor.reward_history(self.ENV), pool_before)
        self.assertEqual(mentor.reward_agents(self.ENV), agents_before)
        self.assertNotIn(1, mentor._episode_rewards[self.ENV].get(0, {}))
        self.assertNotIn((self.ENV, 0, 1), mentor._finalized_episode_theta)
        self.assertIn((self.ENV, 0, 1), mentor._pending_episode_theta)
        pending_snapshot = mentor._pending_episode_theta[(self.ENV, 0, 1)]

        mentor.encoder = DummyEncoder()
        ack = mentor.receive_envelope(make_envelope([terminal]))
        self.assertEqual(ack.status, "accepted")
        self.assertEqual(mentor._episode_rewards[self.ENV][0][1], 777.0)
        self.assertEqual(mentor.reward_history(self.ENV), pool_before + [777.0])
        self.assertEqual(mentor._finalized_episode_theta[(self.ENV, 0, 1)], pending_snapshot)
        self.assertNotIn((self.ENV, 0, 1), mentor._pending_episode_theta)
if __name__ == "__main__":
    unittest.main()
