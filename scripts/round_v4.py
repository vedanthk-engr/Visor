"""Validate one change of a mode's model set and take it over only if it is better (the rule of every v4 fine-tuning step).

    python scripts/round_v4.py --camera-mode overhead_wrist --name r0w [--ckpt CAND.pt --dirs data/v4/overhead_wrist/r0]
                               [--set planner.weights.collision=4 upgrades.veto_cost=2 ...] [--note "..."] [--baseline]

With ``--ckpt`` the candidate is calibrated first (events, surprise thresholds). Accepted if it sorts more validation
scenes completely and no category (condition, disturbance, wrist-critical type) loses more than one scene; with equally many
scenes it must need less contact without getting more than 3 % slower. ``--set`` values become settings of the model set.
Every attempt is a line of results/v4/finetune_<mode>.csv.
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_v4 import validate  # noqa: E402
from visor.modes import add_mode_arg, apply_mode, load_pack, update_pack, write_manifest  # noqa: E402
from visor.cameras import mode_of  # noqa: E402
from visor.paths import load_config  # noqa: E402

SETS = ["val60", "std14", "dist", "dist2", "wrist", "wrist2"]
HEAD = ["time", "name", "change", "ckpt", "n", "success", "cubes", "contact", "stalls", "retries", "time_s", "worst_category", "accepted", "reason"] + SETS


def score(r: dict) -> dict:
    s = {k: v["full"] for k, v in r["summary"].items()}
    cats: dict = {}
    for e in r["results"]:
        k = e.get("disturb") or ("std14" if e["set"] == "std14" else e["condition"])
        cats[k] = cats.get(k, 0) + bool(e["success"])
    n = sum(v["n"] for v in s.values())
    return dict(n=n, success=sum(v["success"] for v in s.values()), cubes=sum(v["cubes"] for v in s.values()), contact=sum(v["collisions"] for v in s.values()),
                stalls=sum(v["stalls"] for v in s.values()), retries=sum(v["retries"] for v in s.values()),
                time_s=round(sum(v["time_s"] * v["n"] for v in s.values()) / n, 2), cats=cats, sets={k: v["success"] for k, v in s.items()})


def verdict(new: dict, old: dict | None) -> tuple[bool, str, str]:
    if old is None:
        return True, "baseline", ""
    d = {k: new["cats"].get(k, 0) - v for k, v in old["cats"].items()}
    w = min(d, key=d.get)
    worst = f"{w} {d[w]:+d}"
    if d[w] < -1:
        return False, f"{w} lost {-d[w]} scenes", worst
    if new["success"] != old["success"]:
        return new["success"] > old["success"], f"{new['success']} vs {old['success']} scenes", worst
    ok = new["contact"] < old["contact"] and new["time_s"] <= 1.03 * old["time_s"]
    return ok, f"equal scenes; contact {new['contact']} vs {old['contact']}, {new['time_s']} vs {old['time_s']} s", worst


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_mode_arg(ap)
    ap.add_argument("--name", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--dirs", nargs="*", default=[])
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--note", default="")
    ap.add_argument("--baseline", action="store_true", help="measure the current model set again (after a code change)")
    ap.add_argument("--sets", nargs="+", default=SETS)
    a = ap.parse_args()
    cfg = apply_mode(load_config(), a.camera_mode)
    mode = mode_of(cfg)
    work, trial = Path(cfg["paths"]["checkpoints"]) / mode, Path("checkpoints/v4/trial") / mode
    state = Path("results/v4/val") / f"incumbent_{mode}.json"
    shutil.rmtree(trial, ignore_errors=True)
    shutil.copytree(work, trial)
    old_set = json.loads((work / "manifest.json").read_text(encoding="utf-8")).get("settings") or {}
    sets = dict(old_set)
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            sets[k] = json.loads(v)
        except json.JSONDecodeError:
            sets[k] = v
    if a.ckpt:
        shutil.copyfile(a.ckpt, trial / "visor_wm.pt")
        subprocess.run([sys.executable, "-W", "ignore", "scripts/calibrate_v4.py", "--ckpt", a.ckpt, "--out", str(trial), "--dirs", *a.dirs], check=True)
    write_manifest(trial, mode, sets, a.note or a.name)
    load_pack(trial, mode)
    r = validate(f"{mode}_{a.name}", a.sets, ["full"], cfg, str(trial), None, 10)
    new = score(r)
    old = None if a.baseline or not state.exists() else json.loads(state.read_text())
    ok, why, worst = verdict(new, old)
    if ok:
        files = {p.name: p for p in trial.iterdir() if p.name != "manifest.json"}
        update_pack(cfg, mode, files, sets, a.note or a.name)
        state.write_text(json.dumps(dict(new, name=a.name), indent=1))
    f = Path(f"results/v4/finetune_{mode}.csv")
    first = not f.exists()
    with open(f, "a", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        if first:
            w.writerow(HEAD)
        w.writerow([time.strftime("%F %T"), a.name, a.note or " ".join(a.set) or a.ckpt, r["ckpt_sha"][:8], new["n"], new["success"], new["cubes"], new["contact"], new["stalls"],
                    new["retries"], new["time_s"], worst, "yes" if ok else "no", why] + [new["sets"].get(s, "") for s in SETS])
    print(f"=== {mode} {a.name}: {new['success']}/{new['n']} contact {new['contact']} time {new['time_s']}  ->  {'ACCEPTED' if ok else 'rejected'} ({why}; worst {worst})")


if __name__ == "__main__":
    main()
