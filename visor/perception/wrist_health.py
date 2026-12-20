"""Is the wrist camera delivering? Dead (no picture), frozen (the same picture again and again) and stale (old) streams
all count as lost once nothing new has arrived for ``stale_s`` seconds."""
from __future__ import annotations

import numpy as np


class StreamHealth:
    def __init__(self, stale_s: float = 0.5):
        self.stale_s = stale_s
        self.reset()

    def reset(self) -> None:
        self.t_new: float | None = None      # when the picture last changed
        self.sig = None
        self.reason = ""
        self.n = self.dropped = 0

    @staticmethod
    def signature(rgb: np.ndarray) -> int:
        """Cheap fingerprint: sensor noise makes two real pictures differ, a frozen stream repeats it exactly."""
        return hash(np.ascontiguousarray(rgb[::7, ::7]).tobytes())

    def update(self, t: float, frame) -> bool:
        """Feed the newest frame (``None`` = nothing delivered) at time ``t``; returns True while the stream is healthy."""
        if self.t_new is None:
            self.t_new = t
        if frame is None:
            self.dropped += 1
            self.reason = "no picture"
            return False
        else:
            s = self.signature(frame.rgb)
            if s == self.sig:
                self.reason = "picture frozen"
            else:
                self.sig, self.n = s, self.n + 1
                self.t_new = min(t, frame.t) if frame.t else t
                self.reason = "picture old"
        return (t - self.t_new) <= self.stale_s

    def age(self, t: float) -> float:
        return 0.0 if self.t_new is None else max(0.0, t - self.t_new)
