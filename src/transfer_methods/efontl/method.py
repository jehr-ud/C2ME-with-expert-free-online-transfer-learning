from __future__ import annotations

from typing import Any, List, Optional

from src.transfer_methods.efontl.transferCoreEngine import select_teacher, transfer_higher_delta_confidence

from src.transfer_methods.base import TransferContext


class EFOnTLMethod:
    """
    EF-OnTL (Expert-Free Online Transfer Learning) transfer method.

    This wraps the original EF-OnTL implementation proposed in:
    https://github.com/acastagn/EF-OnTL

    The method is intentionally decoupled from the communication protocol (C2ME):
    - method = WHAT to share (source selection + sample filtering)
    - protocol = WHEN/HOW to exchange (coordination/messages/budgeting)
    """

    name = "efontl"

    def select_source(self, agents: List[Any], transfer_buffers: List[Any], ctx: TransferContext) -> Optional[int]:
        teacher = select_teacher(
            agents=agents,
            mode=ctx.source_selection_mode,
            transfer_buffers=transfer_buffers,
            ep_start_sharing=ctx.ep_start_sharing,
            evaluation_range=ctx.evaluation_range,
        )
        if teacher is None:
            return None
        # Map teacher object back to its index; fall back to name match for safety.
        for idx, agent in enumerate(agents):
            if agent is teacher:
                return idx
        for idx, agent in enumerate(agents):
            if getattr(agent, "name", None) == getattr(teacher, "name", None):
                return idx
        return None

    def select_payload(
        self,
        source_index: int,
        target_index: int,
        agents: List[Any],
        transfer_buffers: List[Any],
        ctx: TransferContext,
    ) -> List[Any]:
        """
        Returns the list of transition tuples to transfer (EF-OnTL delta-confidence).

        Note: the original `transfer_higher_delta_confidence` applies learning inside and
        returns a count. To keep C2ME as the delivery owner (protocol layer) while
        preserving EF-OnTL selection logic, we reproduce the filter here when the
        original signature doesn't return the tuples.
        """
        source_buf = transfer_buffers[source_index]
        target_agent = agents[target_index]
        target_estimator = ctx.extra.get("target_estimators", [None] * len(agents))[target_index]

        # Preferred path: filter using original primitives, return tuples (no double-learn).
        try:
            from src.transfer_methods.efontl.transferCoreEngine import filter_delta_confidence  # local import to avoid cycles
            if target_estimator is None or len(source_buf) == 0:
                return []
            deltaconfs, _ = filter_delta_confidence(source_buf, target_estimator)
            sorted_by_deltaconfs = [x for _, x in sorted(zip(deltaconfs, source_buf), key=lambda pair: pair[0])]
            b = min(ctx.batch_transfer_size, len(sorted_by_deltaconfs))
            return list(sorted_by_deltaconfs[:b])
        except Exception:
            # Fallback: call original function (may learn internally); return empty to avoid double-apply.
            try:
                n_avail = len(source_buf)
                b_size = min(ctx.batch_transfer_size, n_avail) if n_avail else ctx.batch_transfer_size
                transfer_higher_delta_confidence(
                    sourceBuffer=source_buf,
                    target_agent=target_agent,
                    target_estimator=target_estimator,
                    B=b_size,
                )
            except Exception:
                pass
            return []
