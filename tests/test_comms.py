import unittest

from src.c2me.comms import PublicationChannel
from src.c2me.config import QueueConfig
from tests.helpers import make_envelope, make_experience


class TestPublicationChannel(unittest.TestCase):
    def test_publish_and_duplicate_envelope(self):
        channel = PublicationChannel()
        env = make_envelope([make_experience()])
        self.assertTrue(channel.publish(env))
        self.assertEqual(channel.pending_count, 1)
        self.assertTrue(channel.publish(env))
        self.assertEqual(channel.duplicate_count, 1)
        self.assertEqual(channel.pending_count, 1)
        acks = channel.poll_acks()
        self.assertEqual(len(acks), 1)
        self.assertEqual(acks[0].status, "duplicate")
        self.assertEqual(acks[0].duplicate_count, 1)

    def test_bounded_queue_and_deterministic_drain(self):
        channel = PublicationChannel(QueueConfig(maxsize=1, max_retries=1, max_pending_retries=2))
        e1 = make_envelope([make_experience(index=0)])
        e2 = make_envelope([make_experience(index=1)])
        e3 = make_envelope([make_experience(index=2)])
        self.assertTrue(channel.publish(e1))
        self.assertFalse(channel.publish(e2))
        self.assertFalse(channel.publish(e3))
        self.assertEqual(len(channel.pending_retries), 2)
        self.assertEqual(channel.pending_count, 3)
        drained = channel.drain()
        self.assertEqual([e.envelope_id for e in drained], [e2.envelope_id, e3.envelope_id, e1.envelope_id])
        self.assertEqual(channel.pending_count, 0)

    def test_pending_retries_bounded(self):
        channel = PublicationChannel(QueueConfig(maxsize=1, max_retries=1, max_pending_retries=1))
        channel.publish(make_envelope([make_experience(index=0)]))
        channel.publish(make_envelope([make_experience(index=1)]))
        channel.publish(make_envelope([make_experience(index=2)]))
        self.assertEqual(len(channel.pending_retries), 1)
        self.assertTrue(any(e["reason"] == "pending_retries_full" for e in channel.errors))

    def test_flush_and_consumer_error(self):
        channel = PublicationChannel()
        channel.publish(make_envelope([make_experience(index=0)]))
        acks = channel.flush(lambda e: (_ for _ in ()).throw(ValueError("boom")))
        self.assertEqual(acks[0].status, "rejected")
        self.assertTrue(any("consumer_error:ValueError" in e["reason"] for e in channel.errors))
        self.assertEqual(channel.poll_acks()[0].status, "rejected")


if __name__ == "__main__":
    unittest.main()
