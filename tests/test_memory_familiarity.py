import math
import unittest

from src.c2me.config import MemoryConfig
from src.c2me.memory_familiarity import MemoryOfFamiliarity, build_context_id, context_hash
from tests.helpers import DummyEncoder, make_experience


class TestMemoryOfFamiliarity(unittest.TestCase):
    def test_update_frequency_familiarity_and_novelty(self):
        cfg = MemoryConfig(alpha=0.1, lambda_decay=0.01, ttl_mof_episodes=300)
        mof = MemoryOfFamiliarity(cfg)
        encoder = DummyEncoder()
        exp = make_experience(episode=0, state="s0", next_state="s1")
        code = encoder.encode_experience(exp)
        self.assertEqual(context_hash(code), context_hash(code))
        mof.register_context("CartPole-v1")
        self.assertTrue(mof.context_belongs("CartPole-v1", build_context_id("CartPole-v1", 0, code)))
        for ep in range(10):
            rec = mof.update("CartPole-v1", 0, code, ep, exposure_id=f"exp_{ep}")
        self.assertEqual(rec.count_n, 10)
        self.assertEqual(rec.frequency, 1.0)
        self.assertAlmostEqual(rec.familiarity_f, 1 - math.exp(-1.0), places=8)
        self.assertEqual(len(rec.exposure_ids), 10)
        mof.query("CartPole-v1", 0, code, 110)
        self.assertAlmostEqual(rec.recency, math.exp(-0.01 * 101), places=8)
        self.assertAlmostEqual(mof.novelty("CartPole-v1", 0, code, 110), 1 - rec.familiarity_f * rec.recency, places=8)
        self.assertEqual(mof.novelty("CartPole-v1", 1, code, 110), 1.0)

    def test_evict_ttl_and_cap(self):
        cfg = MemoryConfig(alpha=0.1, ttl_mof_episodes=5, max_familiarity_records=1)
        mof = MemoryOfFamiliarity(cfg)
        encoder = DummyEncoder()
        c1 = encoder.encode_context("CartPole-v1", 0, 0, "a", 0, 1.0, "b", False)
        c2 = encoder.encode_context("CartPole-v1", 0, 0, "c", 0, 1.0, "d", False)
        mof.update("CartPole-v1", 0, c1, 0)
        self.assertEqual(mof.evict("CartPole-v1", 20), 1)
        mof.update("CartPole-v1", 0, c1, 20)
        mof.update("CartPole-v1", 0, c2, 21)
        removed = mof.evict("CartPole-v1", 21)
        self.assertEqual(removed, 1)
        self.assertEqual(mof.stats("CartPole-v1")["records"], 1)


if __name__ == "__main__":
    unittest.main()
