import sys
import tempfile
import unittest
from pathlib import Path

from src.c2me.adapter import C2MEAdapter
from src.c2me.config import C2MEConfig, ConsolidationConfig, MemoryConfig, TelemetryConfig, ThresholdConfig
from src.c2me.mentor import MentorAgent
from src.c2me.telemetry import C2METelemetry
from src.c2me.roles import MetaRole
from tests.helpers import DummyEncoder, make_envelope, make_experience


class _Buffer:
    def __init__(self):
        self.items = []

    def push(self, *args):
        self.items.append(list(args))


class TestMentorIntegration(unittest.TestCase):
    def test_universal_publication_and_ack(self):
        mentor = MentorAgent(config=C2MEConfig(), encoder=DummyEncoder())
        high = make_envelope([make_experience(episode=0, index=0, episode_reward=500.0)])
        low = make_envelope([make_experience(episode=1, index=0, episode_reward=5.0)])
        mentor.publish(high)
        mentor.publish(low)
        acks = mentor.flush_publications()
        self.assertEqual([a.status for a in acks], ["accepted", "accepted"])
        self.assertEqual(mentor.channel.pending_count, 0)
        self.assertEqual(mentor.episodic.stats("CartPole-v1")["records"], 2)
        self.assertEqual(mentor.abstract.stats("CartPole-v1")["active"], 0)

    def test_end_to_end_consolidation_retrieval_and_adapter(self):
        cfg = C2MEConfig(
            memory=MemoryConfig(alpha=0.2),
            consolidation=ConsolidationConfig(theta_f=0.5, n_min=3, theta_nov=0.90),
            # min_agents=1: end-to-end integration test uses a single expert agent;
            # cohort-size enforcement is verified separately in TestC7.
            thresholds=ThresholdConfig(min_agents=1),
        )
        with tempfile.TemporaryDirectory() as tmp:
            telemetry = C2METelemetry(
                TelemetryConfig(enabled=True, base_dir=tmp),
                experiment_id="E1",
                env_id="CartPole-v1",
                seed=7,
                run_id="t1",
            )
            mentor = MentorAgent(config=cfg, encoder=DummyEncoder(), telemetry=telemetry)
            for ep in range(7):
                exp = make_experience(
                    episode=ep,
                    agent_id=0,
                    state="s0",
                    action=1,
                    reward=1.0,
                    next_state="s1",
                    ue_uncertainty=0.01,
                    episode_reward=480.0,
                )
                mentor.publish(make_envelope([exp]))
                mentor.flush_publications()
            self.assertGreaterEqual(mentor.abstract.stats("CartPole-v1")["active"], 1)
            for warm in range(5):
                mentor.handle_query(
                    mentor.build_query("CartPole-v1", 1, 7, "s0", 1, 1.0, "s1", False)
                )
            query = mentor.build_query("CartPole-v1", 1, 7, "s0", 1, 1.0, "s1", False)
            knowledge = mentor.handle_query(query)
            self.assertTrue(knowledge.stats["activated"])
            self.assertGreaterEqual(len(knowledge.candidates), 1)
            self.assertGreater(knowledge.candidates[0].similarity, 0.99)
            transitions = mentor.adapter.to_transitions(knowledge)
            self.assertEqual(len(transitions), len(knowledge.candidates))
            self.assertEqual(len(transitions[0]), 6)
            self.assertEqual(transitions[0][5], 0.01)
            buffer = _Buffer()
            pushed = mentor.adapter.materialize(buffer, knowledge)
            self.assertEqual(pushed, len(transitions))
            self.assertEqual(buffer.items, transitions)
            stats = mentor.memory_stats("CartPole-v1", 7)
            self.assertEqual(stats["episodic"]["records"], 7)
            self.assertTrue(any(r["meta_role"] == MetaRole.EXPERT for r in mentor.role_attributions))
            self.assertTrue(any(r["meta_role"] == MetaRole.NOVICE for r in mentor.role_attributions))
            files = {p.name for p in Path(tmp).rglob("*.csv")}
            self.assertTrue({"publications.csv", "memory_state.csv", "retrieval.csv"}.issubset(files))
            self.assertTrue(mentor.telemetry.write_manifest({"config": cfg.to_dict()}).exists())

    def test_novelty_u_independent_from_ue_and_incompatible_env(self):
        mentor = MentorAgent(config=C2MEConfig(), encoder=DummyEncoder())
        for ep in range(3):
            exp = make_experience(
                episode=ep,
                state=f"novel_{ep}",
                next_state=f"next_{ep}",
                ue_uncertainty=0.001,
                episode_reward=10.0,
            )
            mentor.publish(make_envelope([exp]))
            mentor.flush_publications()
        code = mentor.encoder.encode_context("CartPole-v1", 1, 3, "unseen", 0, 0.0, "unseen2", False)
        novelty = mentor.novelty_of("CartPole-v1", 1, code, 3)
        self.assertGreater(novelty, 0.7)
        self.assertEqual(mentor.retrieval.retrieve(
            mentor.build_query("ALE/MsPacman-v5", 1, 3, "unseen", 0, 0.0, "unseen2", False),
            code,
            mentor.encoder,
            mentor.familiarity,
            mentor.episodic,
            mentor.abstract,
            None,
            novelty,
            None,
        ).candidates, [])
        disabled = C2MEAdapter(mentor.config, enabled=False)
        self.assertEqual(disabled.select(mentor.handle_query(
            mentor.build_query("CartPole-v1", 1, 3, "s0", 1, 1.0, "s1", False)
        )), [])
        self.assertNotIn("src.transfer_methods.efontl", sys.modules)


if __name__ == "__main__":
    unittest.main()
