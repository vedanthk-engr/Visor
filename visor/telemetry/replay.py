"""Exact replay of a recorded run (logs/<run_id>/telemetry.jsonl + frames/), with seek.

``Replay(run_dir).messages`` is the identical message sequence that was published (frames get their JPEG bytes back).
``seek(step=...)`` / ``seek(t=...)`` return the index of the first message at that decision step / time, and
``state_at(index)`` the latest message of every kind up to that point (what each Mission Control panel shows).
"""
from __future__ import annotations

import bisect
import time
from pathlib import Path

from visor.telemetry import schema as S


class Replay:
    def __init__(self, run_dir: str | Path, load_frames: bool = True):
        self.dir = Path(run_dir)
        self.messages = []
        with open(self.dir / "telemetry.jsonl", "rb") as f:
            for line in f:
                if not line.strip():
                    continue
                m = S.from_json(line)
                if load_frames and isinstance(m, S.Frame) and "file" in m.overlay:
                    m.jpeg = (self.dir / m.overlay["file"]).read_bytes()
                    m.overlay = {k: v for k, v in m.overlay.items() if k != "file"}
                self.messages.append(m)
        self.times = [m.t for m in self.messages]
        self.steps = [m.step for m in self.messages]

    def __len__(self) -> int:
        return len(self.messages)

    def episodes(self) -> list[int]:
        return sorted({m.episode_id for m in self.messages})

    def seek(self, step: int | None = None, t: float | None = None) -> int:
        if step is not None:
            for i, s in enumerate(self.steps):
                if s >= step:
                    return i
            return len(self.messages)
        if t is not None:
            mono = all(a <= b for a, b in zip(self.times, self.times[1:]))
            if mono:
                return bisect.bisect_left(self.times, t)
            return next((i for i, x in enumerate(self.times) if x >= t), len(self.messages))
        return 0

    def state_at(self, index: int) -> dict:
        """Latest message of each kind (and the per-kind history needed by time-series panels) up to ``index``."""
        latest: dict = {}
        for m in self.messages[: index + 1]:
            latest[S.kind_of(m)] = m
        return latest

    def markers(self) -> list:
        return [m for m in self.messages if isinstance(m, (S.Marker, S.StallEvent, S.SafetyEvent))
                or (isinstance(m, S.Outcome) and m.surprise)]

    def play(self, bus, speed: float = 1.0, start: int = 0, stop=None) -> None:
        """Re-publish messages (source='replay') with their original relative timing (speed x)."""
        t0w, t0m = time.time(), None
        for m in self.messages[start:]:
            if stop is not None and stop.is_set():
                return
            if t0m is None:
                t0m = m.t
            if speed > 0:
                dt = (m.t - t0m) / speed - (time.time() - t0w)
                if dt > 0:
                    time.sleep(min(dt, 1.0))
            bus.publish(m)
