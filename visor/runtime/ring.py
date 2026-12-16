"""Shared-memory ring of world states: one writer (the world process), lock-free readers.

Every slot carries a sequence number written before and after the payload (seqlock): a reader that raced the writer
sees two different numbers and retries, so readers never block the 500 Hz loop.
"""
from __future__ import annotations

import time
from multiprocessing import shared_memory

import numpy as np

NQ, NV, NBODY, NCON, NMOCAP = 27, 24, 20, 24, 3
SLOTS = 256

STATE = np.dtype([
    ("seq0", "i8"), ("wall", "f8"), ("t", "f8"), ("epoch", "i8"),
    ("qpos", "f8", NQ), ("qvel", "f8", NV), ("q", "f8", 6), ("qd", "f8", 6), ("ctrl", "f8", 6), ("load", "f8", 6),
    ("current", "f8", 6), ("temperature", "f8", 6), ("voltage", "f8", 6),
    ("base", "f8", 3), ("bins", "f8", (3, 2)), ("mocap", "f8", (NMOCAP, 3)), ("light", "f8", (2, 3)),
    ("xpos", "f4", (NBODY, 3)), ("xquat", "f4", (NBODY, 4)), ("grasp", "f4", 3),
    ("ncon", "i4"), ("con", "f4", (NCON, 7)),            # contact point (3), force vector in the world frame (3), kind
    ("held", "u1", 3), ("sorted", "u1", 3), ("collision", "u1"),
    ("recv", "i8"), ("done", "i8"),                       # control targets received / fully executed this epoch
    ("state", "i4"), ("rtf", "f4"), ("speed", "f4"), ("starved", "i8"), ("collisions", "i8"), ("estops", "i8"),
    ("late_ms", "f4"),                                    # how late the last control period started
    ("pause_ms", "f4"), ("npause", "i8"),                 # last hold between two planner targets; number of holds
    ("seq1", "i8"),
], align=True)
STATES = ("idle", "running", "paused", "hold", "estop")


class Ring:
    """Create with ``Ring(create=True)`` in the owner; attach elsewhere with ``Ring(name)``."""

    def __init__(self, name: str | None = None, create: bool = False):
        size = 64 + STATE.itemsize * SLOTS
        self.shm = shared_memory.SharedMemory(name=name, create=create, size=size if create else 0)
        self.name = self.shm.name
        self.head = np.ndarray((1,), "i8", self.shm.buf)
        self.slots = np.ndarray((SLOTS,), STATE, self.shm.buf, offset=64)
        self.owner = create
        if create:
            self.head[0] = 0
            self.slots["seq0"] = self.slots["seq1"] = 0

    # ------------------------------------------------------------------ writer
    def write(self, rec: np.ndarray) -> int:
        """Append one record (0-d or length-1 structured array); returns its sequence number (from 1)."""
        n = int(self.head[0]) + 1
        s = self.slots[n % SLOTS]
        s["seq1"] = -n
        rec["seq0"] = n
        rec["seq1"] = -n
        self.slots[n % SLOTS] = rec
        self.slots["seq1"][n % SLOTS] = n
        self.head[0] = n
        return n

    # ------------------------------------------------------------------ readers
    @property
    def n(self) -> int:
        return int(self.head[0])

    def get(self, n: int):
        """Record ``n`` or None if it was overwritten / torn."""
        r = self.slots[n % SLOTS].copy()
        return r if r["seq0"] == n and r["seq1"] == n and self.slots["seq0"][n % SLOTS] == n else None

    def latest(self):
        for _ in range(50):
            n = self.n
            if n == 0:
                return None
            r = self.get(n)
            if r is not None:
                return r
        return None

    def wait(self, cond, timeout: float = 5.0, poll: float = 0.0005):
        """Poll until ``cond(record)`` holds; returns the record or None on timeout."""
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            r = self.latest()
            if r is not None and cond(r):
                return r
            time.sleep(poll)
        return None

    def close(self) -> None:
        self.head = self.slots = None
        try:
            self.shm.close()
            if self.owner:
                self.shm.unlink()
        except (BufferError, FileNotFoundError):
            pass
