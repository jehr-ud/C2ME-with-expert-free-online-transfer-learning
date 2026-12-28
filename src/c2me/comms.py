from __future__ import annotations

import hashlib
import queue
import threading
from collections import deque
from typing import Callable

from src.c2me.config import QueueConfig
from src.c2me.data_model import Acknowledgement, ExperienceEnvelope, utc_now


def _short_hash(*parts: object) -> str:
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def make_episode_id(run_id: str, env_id: str, seed: int, episode: int, agent_id: int) -> str:
    return f"ep_{_short_hash(run_id, env_id, seed, episode, agent_id)}"


def make_envelope_id(run_id: str, episode_id: str, agent_id: int, attempt: int = 1) -> str:
    return f"env_{_short_hash(episode_id, agent_id, attempt)}"


def make_experience_id(run_id: str, episode_id: str, agent_id: int, index: int) -> str:
    return f"exp_{_short_hash(episode_id, agent_id, index)}"


class PublicationChannel:
    def __init__(self, config: QueueConfig | None = None):
        self.config = config or QueueConfig()
        self.queue: queue.Queue[ExperienceEnvelope] = queue.Queue(maxsize=self.config.maxsize)
        self.pending_retries: deque[ExperienceEnvelope] = deque()
        self.ack_queue: queue.Queue[Acknowledgement] = queue.Queue()
        self.dead_letter_queue: deque[ExperienceEnvelope] = deque()
        self.seen_envelope_ids: set[str] = set()
        self.processed_envelope_ids: set[str] = set()
        self.errors: list[dict[str, object]] = []
        self.published_count = 0
        self.duplicate_count = 0
        self.overflow_count = 0
        self._attempts: dict[str, int] = {}
        self._worker: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._worker_lock = threading.Lock()

    def publish(self, envelope: ExperienceEnvelope) -> bool:
        if envelope.byte_size <= 0:
            envelope.byte_size = len(repr(envelope).encode("utf-8"))
        if envelope.envelope_id in (self.seen_envelope_ids | self.processed_envelope_ids):
            self.duplicate_count += 1
            ack = Acknowledgement(
                envelope_id=envelope.envelope_id,
                experience_ids=envelope.experience_ids,
                status="duplicate",
                received_count=0,
                duplicate_count=len(envelope.experiences),
                message="envelope_id already seen",
            )
            self.ack_queue.put_nowait(ack)
            return True
        attempt = self._attempts.get(envelope.envelope_id, 0) + 1
        envelope.attempt = attempt
        self._attempts[envelope.envelope_id] = attempt
        for retry in range(attempt, self.config.max_retries + 1):
            try:
                self.queue.put_nowait(envelope)
                self.seen_envelope_ids.add(envelope.envelope_id)
                self.published_count += 1
                return True
            except queue.Full:
                self._record_error(envelope.envelope_id, "queue_full", retry)
        self.overflow_count += 1
        if len(self.pending_retries) < self.config.max_pending_retries:
            self.pending_retries.append(envelope)
            self.seen_envelope_ids.add(envelope.envelope_id)
        else:
            self._self_dead_letter(envelope, "pending_retries_full", self.config.max_retries)
        return False

    def start_worker(self, consumer: Callable[[ExperienceEnvelope], Acknowledgement], poll_interval: float = 0.001) -> None:
        with self._worker_lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._stop_event.clear()
            self._worker = threading.Thread(
                target=self._worker_loop,
                args=(consumer, poll_interval),
                name="c2me-publication-worker",
                daemon=True,
            )
            self._worker.start()

    def stop_worker(self, timeout: float = 1.0) -> bool:
        with self._worker_lock:
            self._stop_event.set()
            worker = self._worker
        if worker is None:
            return True
        worker.join(timeout=timeout)
        if worker.is_alive():
            raise RuntimeError("C2ME worker did not terminate within timeout")
        with self._worker_lock:
            if self._worker is worker:
                self._worker = None
        return True

    @property
    def worker_running(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    def _worker_loop(self, consumer: Callable[[ExperienceEnvelope], Acknowledgement], poll_interval: float) -> None:
        while not self._stop_event.is_set():
            items = self.drain(max_items=1)
            if not items:
                self._stop_event.wait(poll_interval)
                continue
            self._consume_one(consumer, items[0])

    def drain(self, max_items: int | None = None) -> list[ExperienceEnvelope]:
        items: list[ExperienceEnvelope] = []
        while self.pending_retries and (max_items is None or len(items) < max_items):
            items.append(self.pending_retries.popleft())
        while max_items is None or len(items) < max_items:
            try:
                items.append(self.queue.get_nowait())
            except queue.Empty:
                break
        return items

    def flush(
        self,
        consumer: Callable[[ExperienceEnvelope], Acknowledgement],
        max_items: int | None = None,
    ) -> list[Acknowledgement]:
        if self.worker_running:
            self.stop_worker()
        if self.worker_running:
            raise RuntimeError("C2ME worker still active; deterministic flush aborted")
        acks: list[Acknowledgement] = []
        consumed = 0
        while max_items is None or consumed < max_items:
            items = self.drain(max_items=1)
            if not items:
                break
            ack = self._consume_one(consumer, items[0])
            acks.append(ack)
            consumed += 1
        return acks

    def poll_acks(self, max_items: int | None = None) -> list[Acknowledgement]:
        acks: list[Acknowledgement] = []
        while max_items is None or len(acks) < max_items:
            try:
                acks.append(self.ack_queue.get_nowait())
            except queue.Empty:
                break
        return acks

    def _consume_one(
        self,
        consumer: Callable[[ExperienceEnvelope], Acknowledgement],
        envelope: ExperienceEnvelope,
    ) -> Acknowledgement:
        if envelope.envelope_id in self.processed_envelope_ids:
            ack = Acknowledgement(
                envelope_id=envelope.envelope_id,
                experience_ids=envelope.experience_ids,
                status="duplicate",
                received_count=0,
                duplicate_count=len(envelope.experiences),
                message="envelope_id already processed",
            )
            self.ack_queue.put_nowait(ack)
            return ack
        try:
            ack = consumer(envelope)
        except Exception as exc:
            self._record_error(envelope.envelope_id, f"consumer_error:{type(exc).__name__}", envelope.attempt)
            ack = Acknowledgement(
                envelope_id=envelope.envelope_id,
                experience_ids=envelope.experience_ids,
                status="rejected",
                received_count=0,
                message=str(exc),
            )
        if ack.status in {"accepted", "duplicate"}:
            self.processed_envelope_ids.add(envelope.envelope_id)
            self.seen_envelope_ids.discard(envelope.envelope_id)
        else:
            attempt = envelope.attempt + 1
            envelope.attempt = attempt
            self._attempts[envelope.envelope_id] = attempt
            self.seen_envelope_ids.discard(envelope.envelope_id)
            if attempt <= self.config.max_retries:
                self.pending_retries.appendleft(envelope)
                self.seen_envelope_ids.add(envelope.envelope_id)
            else:
                self._self_dead_letter(envelope, "max_retries_exceeded", attempt)
                ack.status = "nack"
                ack.message = ack.message or "dead_letter:max_retries_exceeded"
        self.ack_queue.put_nowait(ack)
        return ack

    def _self_dead_letter(self, envelope: ExperienceEnvelope, reason: str, attempt: int) -> None:
        self.dead_letter_queue.append(envelope)
        self.seen_envelope_ids.discard(envelope.envelope_id)
        self._record_error(envelope.envelope_id, reason, attempt)

    def _record_error(self, envelope_id: str, reason: str, attempt: int) -> None:
        self.errors.append(
            {
                "timestamp": utc_now(),
                "envelope_id": envelope_id,
                "reason": reason,
                "attempt": attempt,
            }
        )
        if len(self.errors) > self.config.max_error_records:
            del self.errors[: len(self.errors) - self.config.max_error_records]

    @property
    def pending_count(self) -> int:
        return self.queue.qsize() + len(self.pending_retries)
