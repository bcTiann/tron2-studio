"""Short, camera-local Z16 history. All output here is display-only."""

from collections import deque
import logging

import numpy as np

from .cloud import PROFILES
from .rs_depth import StereoFilter, library

logger = logging.getLogger(__name__)


def median5(frames):
    """Median of five Z16 images, including missing samples (zero)."""
    import cv2

    low, high = cv2.min, cv2.max
    a, b, c, d, e = frames
    lo = high(low(a, b), low(c, d))
    hi = low(high(a, b), high(c, d))
    return high(low(lo, hi), low(high(lo, hi), e))


class Stabilizer:
    def __init__(self):
        self.frames = deque(maxlen=5)
        self.sdk = None
        self.disabled = False
        self.stamp = self.profile = self.anchor = None
        self.recent = self.last = None
        self.misses = self.motion = None
        self.moving = False

    def reset(self):
        if self.sdk is not None and self.frames:
            try:
                self.sdk.reset()
            except (RuntimeError, OSError):
                logger.exception("RealSense reset failed, reverting to depth median")
                self.disabled = True
                self.close()
        self._clear()

    def close(self):
        if self.sdk is not None:
            sdk, self.sdk = self.sdk, None
            sdk.close()
        self._clear()

    def _clear(self):
        self.frames.clear()
        self.stamp = self.anchor = self.last = self.recent = None
        self.misses = self.motion = None

    def update(self, meta, raw, pose):
        import cv2

        stamp = meta["depth_t"]
        profile = (meta["name"], raw.shape, tuple(meta["k"]), tuple(meta["rot"]), tuple(meta["trans"]))
        if self.stamp == stamp and self.profile == profile:
            return self.last
        # Compare to the anchor, not just the preceding frame. Even slow drift
        # must not integrate different camera rays indefinitely.
        moved = self.anchor is not None and (
            np.linalg.norm(pose[:3, 3] - self.anchor[:3, 3]) > .00045
            or np.linalg.norm(pose[:3, :3] - self.anchor[:3, :3]) > .002
        )
        gap = self.stamp is not None and not 0 < stamp - self.stamp <= 100_000_000
        if profile != self.profile:
            self.close()
        elif moved or gap:
            # Only invalidate the temporal block. Tearing down an entire SDK
            # device can take seconds on macOS, and must not stall a pan.
            self.reset()
        self.profile, self.stamp, self.moving = profile, stamp, moved
        if self.anchor is None:
            self.anchor = pose.copy()
        if moved:
            self.last = raw
            return raw

        z = raw
        if not self.disabled and library() is not None:
            try:
                if self.sdk is None:
                    self.sdk = StereoFilter(meta)
                z = self.sdk.process(stamp, raw)
            except (RuntimeError, OSError, ValueError):
                logger.exception("RealSense unavailable, using native depth median for this session")
                self.disabled = True
                self.close()
                self.stamp, self.anchor = stamp, pose.copy()
                self.last = raw
                return raw
        self.frames.append(z)
        estimate = median5(self.frames) if len(self.frames) == 5 else z
        if self.misses is None:
            self.misses = np.zeros(raw.shape, np.uint8)
            self.motion = np.zeros_like(self.misses)
        self.misses = cv2.add(self.misses, 1)
        self.misses[raw != 0] = 0
        if self.recent is not None:
            # Support coherent foreground/background transitions immediately.
            # A sporadic invalid return by itself is not evidence of motion.
            limit = 15 if meta["name"] == "head" else 6
            change = (cv2.absdiff(raw, estimate) > limit) & (raw != 0) & (estimate != 0)
            coherent = cv2.blur(change.astype(np.uint8) * 255, (5, 5)) >= 165
            # Require a consistent direction, within the working range.
            # Uncorrelated spikes and missing returns should not open a hole.
            lo_m, hi_m, *_ = PROFILES["head" if meta["name"] == "head" else "wrist"]
            lo, hi = round(lo_m * 1000), round(hi_m * 1000)
            active = cv2.inRange(raw, lo, hi)
            old = cv2.inRange(self.recent, lo, hi)
            both = cv2.bitwise_and(active, old)
            approach = cv2.compare(cv2.subtract(self.recent, raw), 2 * limit, cv2.CMP_GT)
            retreat = cv2.compare(cv2.subtract(raw, self.recent), 2 * limit, cv2.CMP_GT)
            coverage = cv2.absdiff(cv2.blur(active, (9, 9)), cv2.blur(old, (9, 9)))
            patch = cv2.max(cv2.blur(approach & both, (7, 7)), cv2.blur(retreat & both, (7, 7)))
            event = (patch >= 145) | (coverage > 190)
            # Require spatial agreement before discarding local history.
            edge = cv2.blur(event.astype(np.uint8) * 255, (15, 15)) > 155
            # Front/back edges of a translating object move in strips only
            # a few pixels wide. Demand a coherent signed strip of returns.
            strong = (patch > 68) & (cv2.blur(both, (7, 7)) > 215)
            stripe = cv2.blur(strong.astype(np.uint8) * 255, (5, 5)) > 150
            edge |= stripe
            edge = cv2.dilate(edge.astype(np.uint8), np.ones((25, 25), np.uint8)) != 0
            self.motion = cv2.subtract(self.motion, 1)
            self.motion[edge] = 5
            stable = (estimate > 0) & (self.last > 0) & (cv2.absdiff(estimate, self.last) <= limit)
            estimate = np.where(stable, cv2.addWeighted(estimate, .32, self.last, .68, 0), estimate)
            replace = (self.motion != 0) & (cv2.absdiff(estimate, raw) > limit)
            estimate = np.where(coherent | replace | (self.misses >= 4), raw, estimate)
        self.recent, self.last = raw, estimate
        return estimate
