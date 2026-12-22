import random
from ..interface.types import SelectionResult


class MockSchedulerAdapter:
    def __init__(self, strategy="random", seed=0, name="mock-scheduler"):
        self.strategy = strategy
        self.name = name
        self._rng = random.Random(seed)

    def select(self, response, reason=None):
        if not response.candidates:
            return None
        c = self._pick(response.candidates)
        return SelectionResult(
            request_id=response.request_id,
            selected_candidate_id=c.candidate_id,
            decided_by=f"{self.name}({self.strategy})",
            reason=reason or f"strategy={self.strategy}",
        )

    def _pick(self, cands):
        if self.strategy == "first":
            return cands[0]
        if self.strategy == "random":
            return self._rng.choice(list(cands))
        if self.strategy == "min_frag":
            return min(cands, key=lambda c: c.fragmentation.delta_frag)
        if self.strategy == "min_link":
            return min(cands, key=lambda c: (c.topology.gpu_link_cost or 0,
                                             c.fragmentation.delta_frag))
        raise ValueError(f"unknown strategy: {self.strategy}")
