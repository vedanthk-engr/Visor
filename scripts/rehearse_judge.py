"""Stage 6 acceptance rehearsal: the full ps_official protocol in both camera modes on sim (accelerated) and on Mock
hardware (mock operator with realistic misplacements), plus the no-recalibration protocol on Mock. Sequential; each
session resumes if it already exists. Writes results/v5/judge_rehearsal.json."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "v5" / "trials"
RUNS = [("sim", "overhead_only", "ps_official"), ("sim", "overhead_wrist", "ps_official"),
        ("mock", "overhead_only", "ps_official"), ("mock", "overhead_wrist", "ps_official"),
        ("mock", "overhead_only", "no_recal"), ("mock", "overhead_wrist", "no_recal")]


def main() -> None:
    only = sys.argv[1:]
    summary = {}
    p = ROOT / "results" / "v5" / "judge_rehearsal.json"
    if p.exists():
        summary = json.loads(p.read_text())
    for be, mode, proto in RUNS:
        name = f"rehearsal_{be}_{mode}_{proto}"
        if only and name not in only:
            continue
        folder = OUT / name
        args = ["--resume", str(folder)] if (folder / "session.json").exists() else \
            ["--backend", be, "--camera-mode", mode, "--protocol", proto, "--session", name,
             "--render-check", "--sheets", "A3"]
        t0 = time.time()
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "judge_mode.py"), *args], cwd=ROOT,
                           capture_output=True, text=True)
        (folder).mkdir(parents=True, exist_ok=True)
        (folder / "console.log").write_text(r.stdout + r.stderr, encoding="utf-8")
        sb = json.loads((folder / "scoreboard.json").read_text()) if (folder / "scoreboard.json").exists() else {}
        summary[name] = dict(returncode=r.returncode, minutes=round((time.time() - t0) / 60, 1),
                             progress=sb.get("progress"), score_estimate=sb.get("score_estimate"),
                             blocks={k: {kk: v[kk] for kk in ("n", "success", "cubes", "time_s", "collision",
                                                              "contact_light", "safety_hold", "latency")} for k, v in sb.get("blocks", {}).items()},
                             ablation={k: sb["ablation"][k] for k in ("full", "off", "p_mcnemar")} if "ablation" in sb else None,
                             overrides=sb.get("overrides"), void_attempts=sb.get("void_attempts"))
        p.write_text(json.dumps(summary, indent=1))
        print(name, summary[name], flush=True)


if __name__ == "__main__":
    main()
