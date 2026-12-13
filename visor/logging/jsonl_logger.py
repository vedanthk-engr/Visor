"""JSONL episode logger: one line per planning step + an episode summary line."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        return round(float(o), 5)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


class JsonlLogger:
    def __init__(self, run_id: str, root: str = "logs"):
        self.dir = Path(root) / run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.f = None

    def start_episode(self, k: int, name: str | None = None) -> Path:
        if self.f:
            self.f.close()
        p = self.dir / (name or f"episode_{k}.jsonl")
        self.f = open(p, "w")
        return p

    def log(self, rec: dict) -> None:
        rec = dict(rec)
        rec.setdefault("timestamp", time.time())
        self.f.write(json.dumps(_clean(rec)) + "\n")
        self.f.flush()

    def close(self) -> None:
        if self.f:
            self.f.close()
            self.f = None
