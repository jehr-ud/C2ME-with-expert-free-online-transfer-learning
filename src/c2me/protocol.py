from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List

from src.transfer_methods.base import TransferContext, TransferMethod, TransferResult


@dataclass
class TransferEvent:
    episode: int
    teacher_index: int
    teacher_name: str
    target_index: int
    target_name: str
    num_transferred: int
    num_candidates: int


class NoTransferProtocol:
    """
    Baseline 'no-protocol' mode: preserves original EF-OnTL scheduling/behavior.
    (Kept as 'none' so existing/baseline configs reproduce EF-OnTL-only results.)
    """

    name = "none"
    version = "baseline"

    def should_trigger(self, ctx: TransferContext) -> bool:
        return (
            ctx.episode >= ctx.ep_start_sharing
            and ctx.transfer_frequency > 0
            and (ctx.episode % ctx.transfer_frequency) == 0
        )

    def exchange(self, method: TransferMethod, agents: List[Any], transfer_buffers: List[Any], ctx: TransferContext) -> List[TransferEvent]:
        # Same exchange flow as C2ME, but labeled as baseline (no C2ME envelope).
        if not self.should_trigger(ctx):
            return []
        source_index = method.select_source(agents, transfer_buffers, ctx)
        if source_index is None:
            return []
        teacher = agents[source_index]
        events: List[TransferEvent] = []
        print(f"--- [TRANSFER/{self.name}] episode {ctx.episode} | source: {teacher.name} ({method.name}) ---")
        print(f"  Teacher Selected: Agent {source_index}")
        for target_index, target in enumerate(agents):
            if target_index == source_index:
                continue
            payload = method.select_payload(source_index, target_index, agents, transfer_buffers, ctx)
            num_candidates = len(payload)
            num_transferred = 0
            if num_candidates > 0:
                target.learn_from_samples(payload)
                num_transferred = num_candidates
                print(f"  [TRANSFER] {teacher.name} -> {target.name} | transferred={num_transferred}")
            else:
                print(f"  [TRANSFER] {teacher.name} -> {target.name} | transferred=0 (no eligible samples)")
            events.append(
                TransferEvent(
                    episode=ctx.episode,
                    teacher_index=source_index,
                    teacher_name=getattr(teacher, "name", str(source_index)),
                    target_index=target_index,
                    target_name=getattr(target, "name", str(target_index)),
                    num_transferred=num_transferred,
                    num_candidates=num_candidates,
                )
            )
        return events

    def exchange(self, method: TransferMethod, agents: List[Any], transfer_buffers: List[Any], ctx: TransferContext) -> List[TransferEvent]:
        return []


class C2MEProtocol:
    """
    C2ME (Communication protocol for transfer learning) - method-agnostic.

    It defines WHEN and HOW agents exchange knowledge; it delegates WHAT to share to a
    `TransferMethod` (e.g. EF-OnTL). This lets the same protocol be reused with other
    transfer methods.
    """

    name = "c2me"
    version = "v1"

    def should_trigger(self, ctx: TransferContext) -> bool:
        return (
            ctx.episode >= ctx.ep_start_sharing
            and ctx.transfer_frequency > 0
            and (ctx.episode % ctx.transfer_frequency) == 0
        )

    def exchange(self, method: TransferMethod, agents: List[Any], transfer_buffers: List[Any], ctx: TransferContext) -> List[TransferEvent]:
        if not self.should_trigger(ctx):
            return []

        source_index = method.select_source(agents, transfer_buffers, ctx)
        if source_index is None:
            return []

        teacher = agents[source_index]
        events: List[TransferEvent] = []
        print(f"--- [C2ME/{self.version}] Transfer event @ episode {ctx.episode} | source: {teacher.name} ({method.name}) ---")

        for target_index, target in enumerate(agents):
            if target_index == source_index:
                continue

            payload = method.select_payload(source_index, target_index, agents, transfer_buffers, ctx)
            num_candidates = len(payload)
            num_transferred = 0
            if num_candidates > 0:
                # Delivery step (protocol side): apply payload to target learner.
                target.learn_from_samples(payload)
                num_transferred = num_candidates
                print(f"  [C2ME] {teacher.name} -> {target.name} | transferred={num_transferred}")
            else:
                print(f"  [C2ME] {teacher.name} -> {target.name} | transferred=0 (no eligible samples)")

            events.append(
                TransferEvent(
                    episode=ctx.episode,
                    teacher_index=source_index,
                    teacher_name=getattr(teacher, "name", str(source_index)),
                    target_index=target_index,
                    target_name=getattr(target, "name", str(target_index)),
                    num_transferred=num_transferred,
                    num_candidates=num_candidates,
                )
            )
        return events
