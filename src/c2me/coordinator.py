from __future__ import annotations

import csv
import os
from typing import Any, List

from src.c2me.protocol import C2MEProtocol, NoTransferProtocol, TransferEvent
from src.transfer_methods.base import TransferContext, TransferMethod


def build_protocol(name: str):
    name = (name or "none").lower()
    if name in ("none", "baseline", "efontl", "off"):
        return NoTransferProtocol()
    if name == "c2me":
        return C2MEProtocol()
    raise ValueError(f"Unknown protocol '{name}'. Use 'none' or 'c2me'.")


class TransferCoordinator:
    """Runs a protocol+method and persists a transfer log for analysis/comparison."""

    def __init__(self, protocol_name: str, method: TransferMethod, log_csv_path: str | None = None):
        self.protocol = build_protocol(protocol_name)
        self.method = method
        self.log_csv_path = log_csv_path
        self.events: List[TransferEvent] = []
        if self.log_csv_path:
            os.makedirs(os.path.dirname(self.log_csv_path) or ".", exist_ok=True)
            if not os.path.exists(self.log_csv_path):
                with open(self.log_csv_path, "w", newline="") as f:
                    csv.writer(f).writerow(
                        [
                            "episode",
                            "method",
                            "protocol",
                            "teacher_index",
                            "teacher_name",
                            "target_index",
                            "target_name",
                            "num_transferred",
                            "num_candidates",
                        ]
                    )

    def maybe_transfer(self, agents: List[Any], transfer_buffers: List[Any], ctx: TransferContext) -> List[TransferEvent]:
        events = self.protocol.exchange(self.method, agents, transfer_buffers, ctx)
        if not events:
            return events
        self.events.extend(events)
        if self.log_csv_path:
            with open(self.log_csv_path, "a", newline="") as f:
                w = csv.writer(f)
                for e in events:
                    w.writerow(
                        [
                            e.episode,
                            self.method.name,
                            self.protocol.name,
                            e.teacher_index,
                            e.teacher_name,
                            e.target_index,
                            e.target_name,
                            e.num_transferred,
                            e.num_candidates,
                        ]
                    )
        return events
