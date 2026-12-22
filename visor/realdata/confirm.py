"""Operator confirmation of an episode's automatic labels (<= 3 s, keyboard only).

Terminal: the labels are printed on one line; one key answers:
  Enter        labels are right
  0 1 2 3      number of cubes actually in their own bins (corrects the automatic count)
  x            discard the episode (scene was disturbed, camera blocked ...)
Mission Control's Real Data workspace offers the same keys (``/api/realdata/confirm``); the terminal reads them through
``pending.json`` in the dataset folder, whichever answers first wins.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path


def line(e: dict) -> str:
    L = e["labels"]
    c = L["counts"]
    return (f"ep {e['file'][3:7]} {e.get('policy', ''):7s} {e.get('condition', '')}: sorted {L['n_sorted']}/3 | grasp ok {c['grasp_ok']} "
            f"fail {c['grasp_fail']} | place ok {c['place_ok']} fail {c['place_fail']} | recovered {c['recovery']} | contact {c['contact_steps']}")


def _key(timeout: float | None) -> str:
    if sys.platform == "win32":
        import msvcrt
        t0 = time.time()
        while timeout is None or time.time() - t0 < timeout:
            if msvcrt.kbhit():
                return msvcrt.getwch()
            time.sleep(0.01)
        return "\r"
    return (input() or "\r")[:1]


def ask(ds, k: int, timeout: float | None = None, app_dir: Path | None = None) -> dict:
    """Confirm episode ``k`` of RealDataset ``ds`` from the terminal (or the app through pending.json)."""
    e = ds.index["episodes"][k]
    print("[confirm] " + line(e) + "   Enter = right, 0-3 = cubes sorted, x = discard", flush=True)
    pend = (app_dir or ds.root) / "pending.json"
    pend.write_text(json.dumps(dict(k=k, line=line(e), labels=e["labels"])), encoding="utf-8")
    t0 = time.time()
    ans = None
    while ans is None:
        a = (ds.root / "answer.json")
        if a.exists():
            d = json.loads(a.read_text(encoding="utf-8"))
            a.unlink()
            if d.get("k") == k:
                ans = d.get("key", "\r")
                break
        if sys.platform == "win32":
            import msvcrt
            if msvcrt.kbhit():
                ans = msvcrt.getwch()
                break
            time.sleep(0.02)
            if timeout is not None and time.time() - t0 > timeout:
                ans = "\r"
        else:
            ans = _key(timeout)
    pend.unlink(missing_ok=True)
    dt = time.time() - t0
    if ans in "0123" and ans:
        return ds.confirm(k, n_sorted=int(ans), seconds=dt)
    if ans.lower() == "x":
        return ds.confirm(k, discard=True, seconds=dt)
    return ds.confirm(k, seconds=dt)


def mock_operator(ds, k: int, truth_sorted: int) -> dict:
    """Mock rehearsal: the 'operator' looks at the hidden world and corrects the cube count (as a person would)."""
    t0 = time.time()
    e = ds.index["episodes"][k]
    n = int(truth_sorted)
    return ds.confirm(k, n_sorted=n if n != e["labels"]["n_sorted"] else None, by="mock_operator", seconds=time.time() - t0)
