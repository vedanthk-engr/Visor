"""JSONL episode logger: one line per planning step + an episode summary line.

v3: serialisation and disk writes run on a background writer thread, so the control loop never waits for them.
"""
from __future__ import annotations

import json
import queue
import threading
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
        self.q: queue.Queue = queue.Queue()
        self.open = False
        self.th: threading.Thread | None = None

    def _writer(self) -> None:
        f = None
        while True:
            op, x = self.q.get()
            try:
                if op == "open":
                    if f:
                        f.close()
                    f = open(x, "w", encoding="utf-8")
                elif op == "rec" and f:
                    f.write(json.dumps(_clean(x() if callable(x) else x)) + "\n")
                elif op == "close" and f:
                    f.close()
                    f = None
            except Exception as e:          # a bad record must never stop the episode; it is reported and skipped
                print(f"[logger] record dropped: {e!r}")
            finally:
                self.q.task_done()

    def start_episode(self, k: int, name: str | None = None) -> Path:
        if self.th is None:
            self.th = threading.Thread(target=self._writer, daemon=True, name="jsonl-writer")
            self.th.start()
        p = self.dir / (name or f"episode_{k}.jsonl")
        self.q.put(("open", p))
        return p

    def log(self, rec) -> None:
        """``rec``: a dict, or a zero-argument callable that builds it on the writer thread."""
        t = time.time()

        def build():
            r = dict(rec() if callable(rec) else rec)
            r.setdefault("timestamp", t)
            return r
        self.q.put(("rec", build))

    def close(self) -> None:
        """Flush everything to disk."""
        self.q.put(("close", None))
        self.q.join()
