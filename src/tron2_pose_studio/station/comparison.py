"""Pin experiment parameters, keeping scene, start, grid and grasp points common."""

from dataclasses import dataclass, replace

import numpy as np

from ..reach.limits import CURRENT, LEGACY, Limits


@dataclass(frozen=True)
class Reference:
    side: str
    pyr: tuple
    offset: float
    limits: Limits

    @classmethod
    def capture(cls, task):
        return cls(task.side, task.pyr, task.offset, task.limits)

    def apply(self, task):
        return replace(task, side=self.side, pyr=self.pyr, offset=self.offset, limits=self.limits)

    def label(self):
        return {"side": self.side, "pyr": self.pyr, "offset": self.offset, "profile": self.limits.name}

    def edit(self, data):
        side, pyr, offset, profile = data
        if (
            side not in ("left", "right")
            or not isinstance(pyr, list)
            or len(pyr) != 3
            or not all(type(x) in (int, float) and abs(x) <= 1000 for x in [*pyr, offset])
        ):
            raise ValueError
        limits = {"keep": self.limits, "legacy": LEGACY, "current": CURRENT}[profile]
        return Reference(side, tuple(pyr), offset, limits)


def differences(rows, bit, done, unknown):
    a, b = rows
    ready = (a & b & done) != 0
    unsure = ready & (((a | b) & unknown) != 0)
    ok = ready & ~unsure
    x, y = (a & bit) != 0, (b & bit) != 0
    n = lambda m: int(np.count_nonzero(m))
    return {
        "both": n(ok & x & y),
        "selected": n(ok & x & ~y),
        "reference": n(ok & ~x & y),
        "neither": n(ok & ~x & ~y),
        "unknown": n(unsure),
        "pending": n(~ready),
    }
