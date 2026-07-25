"""Wall-clock hard-stop support shared by all optimizers."""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class TimeBudget:
    hard_limit_seconds: float
    elapsed_offset_seconds: float = 0.0
    _started_at: float = field(default_factory=time.monotonic, init=False)

    @property
    def elapsed(self) -> float:
        return self.elapsed_offset_seconds + time.monotonic() - self._started_at

    @property
    def remaining(self) -> float:
        return max(0.0, self.hard_limit_seconds - self.elapsed)

    def reached(self, absolute_seconds: float) -> bool:
        return self.elapsed >= min(absolute_seconds, self.hard_limit_seconds)

    def expired(self, reserve_seconds: float = 0.0) -> bool:
        return self.remaining <= reserve_seconds

