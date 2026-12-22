"""Freeze weights + code + config + calibration for the scored trials (``visor.finale.freeze``).

    python scripts/freeze_real.py --packs checkpoints/real/20261228_1530          # both camera modes found inside
    python scripts/freeze_real.py --working                                       # the v5 working sets as they are
    python scripts/freeze_real.py --backend mock --packs ...                      # Mock rehearsal (calib/mock)
    python scripts/freeze_real.py --status
    python scripts/freeze_real.py --release "finale over"                         # after the finale only

Creates checkpoints/frozen/real_<stamp>/ (or --name) with freeze.json and activates it: from then on the trial runner
loads only these files and refuses to start if any frozen file or any code file changed; training scripts refuse to run.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--packs", help="folder with <camera_mode>/ model sets (quick_finetune_real output)")
    g.add_argument("--working", action="store_true", help="freeze the v5 working sets (checkpoints/v5/<mode>)")
    g.add_argument("--status", action="store_true")
    g.add_argument("--release", metavar="REASON")
    ap.add_argument("--backend", choices=["real", "mock"], default="real")
    ap.add_argument("--name", default=None)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    from visor.finale.freeze import FreezeGuard, freeze
    from visor.modes import load_pack
    from visor.paths import load_config
    g = FreezeGuard()
    if a.status:
        if not g.frozen:
            print("no active freeze")
            return
        p = g.problems()
        print(json.dumps(dict(g.record, files=len(g.record["files"])), indent=1))
        print("VERIFIED" if not p else "PROBLEMS:\n  " + "\n  ".join(p))
        sys.exit(0 if not p else 1)
    if a.release is not None:
        if not g.frozen:
            sys.exit("no active freeze")
        g.release(a.release)
        print(f"released {g.record['name']}: {a.release}")
        return
    if g.frozen:
        sys.exit(f"a freeze is already active ({g.record['name']}); release it first (with a reason)")
    cfg = load_config(ROOT / a.config)
    src = ROOT / (a.packs if a.packs else cfg["paths"]["checkpoints"])
    packs = {}
    for m in ("overhead_wrist", "overhead_only"):
        if (src / m / "manifest.json").exists():
            load_pack(src / m, m)                                  # refuses a broken or mixed-up model set
            packs[m] = src / m
    if not packs:
        sys.exit(f"no model sets in {src}")
    calib = ROOT / cfg.get("hw", {}).get("calib_dir", "calib")
    calib = calib / "mock" if a.backend == "mock" else calib
    name = a.name or f"real_{a.backend}_{time.strftime('%Y%m%d_%H%M%S')}"
    rec = freeze(name, packs, ROOT / a.config, calib if calib.exists() else None, note=a.note or f"backend {a.backend}, packs {src}")
    print(f"[freeze] {rec['path']}: {len(rec['files'])} files, modes {rec['modes']}, code {rec['code_hash'][:12]}, "
          f"git {rec['git_commit'][:10]}{'' if rec['git_clean'] else ' (UNCOMMITTED CHANGES in visor/scripts/config!)'}")
    print("[freeze] active: the trial runner now loads only these files; training is refused until --release")


if __name__ == "__main__":
    main()
