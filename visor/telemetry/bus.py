"""In-process publish/subscribe bus + recorder.

Publishers (agent, robot backend, camera, perception, safety layer) call ``bus.publish(msg)``. Subscribers are
callbacks or bounded queues (the Mission Control server drains a queue per WebSocket client). The
:class:`Recorder` writes every message to ``logs/<run_id>/telemetry.jsonl``; frame JPEGs go to
``logs/<run_id>/frames/<seq>.jpg`` and the JSONL line keeps a reference, so replay restores the identical message.
"""
from __future__ import annotations

import queue
import threading
import time
from pathlib import Path

from visor.telemetry import schema as S


class Bus:
    def __init__(self):
        self._subs: list = []
        self._lock = threading.Lock()
        self.count = 0
        self.header = dict(source="sim", run_id="", episode_id=0, checkpoint_id="")

    def set_header(self, **kw) -> None:
        """Defaults stamped onto every message that does not set them (source, run_id, episode_id, checkpoint_id)."""
        self.header.update(kw)

    def subscribe(self, fn) -> None:
        with self._lock:
            self._subs.append(fn)

    def unsubscribe(self, fn) -> None:
        with self._lock:
            if fn in self._subs:
                self._subs.remove(fn)

    def queue(self, maxsize: int = 2000) -> "queue.Queue":
        """A bounded queue subscriber; the oldest message is dropped when a slow consumer falls behind."""
        q: queue.Queue = queue.Queue(maxsize)

        def put(msg, q=q):
            try:
                q.put_nowait(msg)
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                q.put_nowait(msg)
        put.q = q
        self.subscribe(put)
        return q

    def publish(self, msg) -> None:
        for k, v in self.header.items():
            if getattr(msg, k) in ("", 0, None) and v not in ("", None):
                setattr(msg, k, v)
        if not msg.wall:
            msg.wall = time.time()
        with self._lock:
            subs = list(self._subs)
        self.count += 1
        for fn in subs:
            fn(msg)


class Recorder:
    """Writes every bus message to logs/<run_id>/ (JSONL + JPEG frames)."""

    def __init__(self, bus: Bus, run_id: str, root: str = "logs"):
        self.dir = Path(root) / run_id
        (self.dir / "frames").mkdir(parents=True, exist_ok=True)
        self.f = open(self.dir / "telemetry.jsonl", "ab")
        self.n = 0
        self._last: dict = {}
        self._lock = threading.Lock()
        self.bus = bus
        bus.subscribe(self)

    FRAME_S, STATE_S = 0.095, 0.045       # the live feed shows more than a recording needs: pictures 10 Hz, states 20 Hz

    def _due(self, key: str, wall: float, every: float) -> bool:
        if self.bus.header.get("source") != "real" or not wall:
            return True
        if wall - self._last.get(key, 0.0) < every:
            return False
        self._last[key] = wall
        return True

    def __call__(self, msg) -> None:
        if isinstance(msg, S.Frame) and not self._due(msg.camera, msg.wall, self.FRAME_S) or \
                isinstance(msg, S.JointState) and not self._due("state", msg.wall, self.STATE_S):
            return
        with self._lock:
            if self.f.closed:                # a last message of the live feed
                return
            if isinstance(msg, S.Frame) and msg.jpeg:
                name = f"frames/{msg.camera}_{self.n:07d}.jpg"
                (self.dir / name).write_bytes(msg.jpeg)
                ref = S.Frame(**{f: getattr(msg, f) for f in msg.__struct_fields__})
                ref.jpeg = b""
                ref.overlay = dict(msg.overlay, file=name)
                self.f.write(S.to_json(ref) + b"\n")
            else:
                self.f.write(S.to_json(msg) + b"\n")
            self.n += 1

    def flush(self) -> None:
        with self._lock:
            self.f.flush()

    def close(self) -> None:
        self.bus.unsubscribe(self)
        with self._lock:
            self.f.close()


_DEFAULT: Bus | None = None


def default_bus() -> Bus:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Bus()
    return _DEFAULT
