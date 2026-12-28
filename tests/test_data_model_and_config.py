import unittest

from src.c2me.comms import make_envelope_id, make_episode_id, make_experience_id
from src.c2me.config import C2MEConfig, MemoryConfig
from src.c2me.data_model import SCHEMA_VERSION, Experience
from src.c2me.roles import MetaRole, RoleAttribution
from tests.helpers import make_experience


class TestConfigAndDataModel(unittest.TestCase):
    def test_config_roundtrip_and_defaults(self):
        cfg = C2MEConfig()
        self.assertEqual(cfg.schema_version, SCHEMA_VERSION)
        self.assertIsNone(cfg.memory.max_episodic_records)
        self.assertIsNone(cfg.memory.max_familiarity_records)
        self.assertIsNone(cfg.memory.max_prototypes)
        self.assertEqual(cfg.thresholds.r_floor["CartPole-v1"], 200.0)
        self.assertEqual(cfg.thresholds.gamma_novelty, 0.5)
        data = cfg.to_dict()
        restored = C2MEConfig.from_dict(data)
        self.assertEqual(restored.to_dict(), data)
        partial = C2MEConfig.from_dict({"memory": {"max_episodic_records": 50, "unknown": 1}})
        self.assertEqual(partial.memory.max_episodic_records, 50)

    def test_experience_transition_shape(self):
        exp = make_experience(state=[1, 2], action=1, reward=-1.0, next_state=[3], done=False, ue_uncertainty=0.42)
        self.assertIsInstance(exp, Experience)
        transition = exp.to_transition()
        self.assertEqual(len(transition), 6)
        self.assertEqual(transition, [[1, 2], 1, -1.0, [3], False, 0.42])

    def test_deterministic_ids_and_roles(self):
        ep1 = make_episode_id("r1", "CartPole-v1", 7, 10, 0)
        ep2 = make_episode_id("r1", "CartPole-v1", 7, 10, 0)
        self.assertEqual(ep1, ep2)
        self.assertNotEqual(make_envelope_id("r1", ep1, 0), make_envelope_id("r1", ep1, 1))
        self.assertNotEqual(make_experience_id("r1", ep1, 0, 0), make_experience_id("r1", ep1, 0, 1))
        self.assertEqual(set(MetaRole.ALL), {"Expert", "Novice", "Mentor"})
        attr = RoleAttribution(
            meta_role=MetaRole.EXPERT,
            agent_id=0,
            env_id="CartPole-v1",
            episode=1,
            reason="expert_publication",
        )
        self.assertEqual(attr.meta_role, "Expert")
        self.assertEqual(MemoryConfig().alpha, 0.1)


if __name__ == "__main__":
    unittest.main()
