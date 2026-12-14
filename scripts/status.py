"""Show the status of VISOR's long-running background jobs, read from their log files.

    python scripts/status.py            # print once
    python scripts/status.py --watch    # refresh every 10 s (Ctrl+C to quit)

Read-only: it only reads logs/ and results/, never starts or stops anything.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import time
from pathlib import Path

LOGS = Path("logs/v2")

# name, log file, total (None = unknown), progress regex (each match = one unit done), finished-marker regex
JOBS = [
    ("Test evaluation (frozen, 227 episodes)", "evaluate_v2.log", 227, r"^\[eval\] \d+/227", r"\"generalization\""),
    ("Disturbance suite (validation)", "disturbance_val.log", 48, r"^\[eval\] \d+/48", r"^occlusion random"),
    ("Mock: collect 20 episodes", "collect_real_mock.log", 20, r"collect_real\] ep \d+ ", r"\d+ episodes in"),
    ("Mock: fine-tune (train_v2 --real)", "train_v2_mock.log", None, None, r"chosen|real_finetune_"),
    ("Demo videos", "make_videos_v2.log", 3, r"^wrote \S+\.mp4", r"\"videos\"|demo_v2_summary"),
]


def python_procs() -> int:
    try:
        out = subprocess.check_output(["tasklist", "/FI", "IMAGENAME eq python.exe"], text=True,
                                      stderr=subprocess.DEVNULL)
        return sum(1 for ln in out.splitlines() if ln.lower().startswith("python.exe"))
    except Exception:
        return -1


def bar(frac: float, w: int = 24) -> str:
    k = int(round(frac * w))
    return "[" + "#" * k + "." * (w - k) + "]"


def job_line(name, log, total, prog_re, done_re) -> str:
    p = LOGS / log
    if not p.exists():
        return f"  {'not started':12s} {name}"
    txt = p.read_text(encoding="utf-8", errors="replace")
    age = time.time() - p.stat().st_mtime
    err = "Traceback" in txt
    finished = bool(done_re and re.search(done_re, txt, re.M))
    done = len(re.findall(prog_re, txt, re.M)) if prog_re else 0
    state = "ERROR" if err else "done" if finished else ("running" if age < 600 else "idle/stopped")
    prog = f"{bar(done / total)} {done}/{total}" if total else ""
    last = ""
    for ln in reversed(txt.splitlines()):
        if ln.strip() and "Warning" not in ln and "self.tf" not in ln:
            last = ln.strip()[:90]
            break
    return f"  {state:12s} {name:42s} {prog:36s} (log updated {int(age)} s ago)\n      last: {last}"


def show() -> None:
    os.system("cls" if os.name == "nt" else "clear")
    print(f"VISOR background jobs  -  {time.strftime('%H:%M:%S')}   python processes: {python_procs()}\n")
    for j in JOBS:
        print(job_line(*j))
    print()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--every", type=float, default=10.0)
    a = ap.parse_args()
    os.chdir(Path(__file__).resolve().parents[1])
    while True:
        show()
        if not a.watch:
            break
        time.sleep(a.every)


if __name__ == "__main__":
    main()
