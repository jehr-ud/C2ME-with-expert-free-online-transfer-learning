import unittest

from src.c2me.config import C2MEConfig, ConsolidationConfig, MemoryConfig, ThresholdConfig
from src.c2me.consolidation import ConsolidationPolicy, quantile
from src.c2me.data_model import AbstractPrototype, EpisodicRecord, FamiliarityRecord
from src.c2me.memory_cortical import AbstractKnowledge, EpisodicMemory
from src.c2me.memory_familiarity import MemoryOfFamiliarity
from tests.helpers import DummyEncoder, make_experience


class TestEpisodicAndAbstract(unittest.TestCase):
    def test_episodic_cap_and_evict(self):
        cfg = MemoryConfig(max_episodic_records=2, ttl_episodic_episodes=3)
        mem = EpisodicMemory(cfg)
        encoder = DummyEncoder()
        for ep in range(4):
            exp = make_experience(episode=ep, state=f"s{ep}")
            mem.append(EpisodicRecord(experience=exp, structural_code=encoder.encode_experience(exp)))
        self.assertEqual(len(list(mem.records("CartPole-v1"))), 2)
        self.assertEqual(mem.evict("CartPole-v1", 10), 2)
        self.assertEqual(mem.stats("CartPole-v1")["records"], 0)

    def test_abstract_decay_evict_and_traceability(self):
        cfg = MemoryConfig(ttl_abs_episodes=5, max_prototypes=1, archive_confidence_threshold=0.8)
        knowledge = AbstractKnowledge(cfg)
        encoder = DummyEncoder()
        c1 = encoder.encode_context("CartPole-v1", 0, 0, "a", 0, 1.0, "b", False)
        c2 = encoder.encode_context("CartPole-v1", 0, 0, "c", 0, 1.0, "d", False)
        knowledge.upsert(
            AbstractPrototype(
                proto_id="p1",
                env_id="CartPole-v1",
                encoder_id=encoder.encoder_id,
                centroid=c1.vector,
                support_n=10,
                confidence=0.9,
                t_created=0,
                t_updated=0,
                source_experience_ids=["e1"],
            )
        )
        knowledge.upsert(
            AbstractPrototype(
                proto_id="p2",
                env_id="CartPole-v1",
                encoder_id=encoder.encoder_id,
                centroid=c2.vector,
                support_n=1,
                confidence=0.5,
                t_created=0,
                t_updated=0,
                source_experience_ids=[],
            )
        )
        self.assertTrue(knowledge.link("CartPole-v1", "p2", "e2"))
        self.assertEqual(knowledge.stats("CartPole-v1")["traceability_coverage"], 1.0)
        self.assertEqual(knowledge.evict("CartPole-v1"), 1)
        self.assertEqual(knowledge.get("CartPole-v1", "p1").proto_id, "p1")
        self.assertEqual(knowledge.decay("CartPole-v1", 20), 1)
        self.assertTrue(knowledge.get("CartPole-v1", "p1").archived)


class TestConsolidation(unittest.TestCase):
    def test_quantile_and_thresholds(self):
        policy = ConsolidationPolicy(ThresholdConfig(min_samples=5, p_r=0.75, p_u=0.75))
        self.assertAlmostEqual(quantile([1, 2, 3, 4], 0.75), 3.25)
        self.assertIsNone(policy.reward_threshold("CartPole-v1", 0, [100, 200]))
        self.assertEqual(policy.reward_threshold("CartPole-v1", 0, [100, 200, 300, 400, 500]), 400.0)
        # C12: theta_U requires explicit distinct-agent cohort (fail-closed on None/missing).
        self.assertIsNone(policy.novelty_threshold("CartPole-v1", 0, [0.1, 0.2, 0.3, 0.4, 0.5]))
        self.assertEqual(policy.novelty_threshold("CartPole-v1", 0, [0.1, 0.2, 0.3, 0.4, 0.5], distinct_agents=5), 0.4)
        self.assertAlmostEqual(policy.quality("CartPole-v1", 250.0), 0.5)

    def test_maybe_consolidate_gate_and_updates(self):
        cfg = C2MEConfig(
            memory=MemoryConfig(alpha=0.2),
            consolidation=ConsolidationConfig(theta_f=0.5, n_min=3, theta_nov=0.90, eta_cons=0.10),
        )
        policy = ConsolidationPolicy(cfg.consolidation, cfg.thresholds, cfg.memory)
        encoder = DummyEncoder()
        mof = MemoryOfFamiliarity(cfg.memory)
        episodic = EpisodicMemory(cfg.memory)
        abstract = AbstractKnowledge(cfg.memory)
        exp = make_experience(episode=30, state="s0", next_state="s1", episode_reward=450.0)
        code = encoder.encode_experience(exp)
        episodic.append(EpisodicRecord(experience=exp, structural_code=code))
        fam = FamiliarityRecord(
            context_id="ctx",
            env_id=exp.env_id,
            agent_id=0,
            representation=code.vector,
            count_n=10,
            familiarity_f=0.86,
        )
        self.assertIsNone(
            policy.maybe_consolidate(exp.env_id, 30, exp, code, fam, episodic, abstract, encoder, None)
        )
        low = make_experience(episode=30, state="s9", next_state="s10", episode_reward=10.0)
        self.assertIsNone(
            policy.maybe_consolidate(
                low.env_id, 30, low, encoder.encode_experience(low), fam, episodic, abstract, encoder, 200.0
            )
        )
        proto = policy.maybe_consolidate(
            exp.env_id, 30, exp, code, fam, episodic, abstract, encoder, 200.0
        )
        self.assertIsNotNone(proto)
        self.assertEqual(proto.support_n, 1)
        self.assertEqual(abstract.stats(exp.env_id)["active"], 1)
        self.assertEqual(
            episodic.get(exp.env_id, exp.experience_id).consolidated_proto_ids, [proto.proto_id]
        )
        initial_confidence = proto.confidence
        proto2 = policy.maybe_consolidate(
            exp.env_id, 31, exp, code, fam, episodic, abstract, encoder, 200.0
        )
        self.assertEqual(proto2.proto_id, proto.proto_id)
        self.assertEqual(proto2.support_n, 2)
        self.assertGreater(proto2.confidence, initial_confidence)


if __name__ == "__main__":
    unittest.main()
