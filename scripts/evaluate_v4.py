"""Stage 11: freeze V.I.S.O.R. v4 (both camera modes) and run the test scenes exactly once.

    python scripts/evaluate_v4.py --rehearse DIR     # the whole pipeline on a few validation-range scenes
    python scripts/evaluate_v4.py --freeze
    python scripts/evaluate_v4.py --run              # refuses if results/v4/eval_raw.json exists or something frozen changed
    python scripts/evaluate_v4.py --tables_only      # rebuild tables and plots from eval_raw.json

Test scenes, never used before the freeze (995000-995110 and 996000-996110 are excluded, see DECISIONS.md):
  gen             995200 + 10 k          25 scenes (5 standard, 5 layout, 5 lighting, 5 surface, 3 base moved, 2 combined)
                  both modes | scripted rules in both modes | v3 frozen, in its own world with its depth camera
  ablation        996200 + 10 k          10 paired scenes per mode, with and without prediction (same candidates)
  norecal         996400 + 10 k          5 scenes with a moved base, only the automatic wiggle calibration
  mock            996500 + 10 k          10 episodes through the hardware code path on Mock with random gaps
  fallback        996700 + 10 k          5 scenes, the wrist camera is unplugged after 8 s
  disturbance     997000 + 100 t + 10 k  8 types x 3 scenes
  wrist_critical  999000 + 100 t + 10 k  6 types x 3 scenes
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
FROZEN, OUT = Path("checkpoints/frozen/v4"), Path("results/v4")
GEN = [("standard", 5), ("layout", 5), ("lighting", 5), ("surface", 5), ("base_relocation", 3), ("combined", 2)]
ABL = ["standard", "layout", "lighting", "surface", "base_relocation", "combined", "standard", "layout", "lighting", "combined"]
W, O = "overhead_wrist", "overhead_only"
CODE = ["visor/planning", "visor/models", "visor/perception", "visor/control", "visor/sim", "visor/hw", "visor/eval", "visor/data", "visor/cameras.py",
        "visor/modes.py", "visor/profile.py", "visor/robot_spec.py"]
COLS = ["suite", "variant", "seed", "condition", "disturb", "success", "cubes_correct", "sim_time_s", "plan_steps", "retries", "estops", "collisions",
        "surprises", "stalls", "observe_actions", "fallback", "error", "log_file"]


def jobs_v4(run_id: str) -> list[dict]:
    from visor.sim.disturb import TYPES, WRIST_TYPES
    J: list[dict] = []

    def add(suite, seed, variant, condition="standard", **k):
        mode = dict(scripted=("scripted", O), scripted_wrist=("scripted", W), random_wrist=("random", W), random_only=("random", O)).get(variant, ("full", variant))
        J.append(dict(tag=suite, suite=suite, variant=variant, seed=seed, condition=condition, mode=mode[0], wm=mode[1], run_id=run_id, episode_id=len(J), **k))
    k = 0
    for cond, n in GEN:
        for _ in range(n):
            for v in (W, O, "scripted", "scripted_wrist"):
                add("gen", 995200 + 10 * k, v, cond)
            k += 1
    for i, cond in enumerate(ABL):
        for v in (W, O, "random_wrist", "random_only"):
            add("ablation", 996200 + 10 * i, v, cond)
    for i in range(5):
        for v in (W, O):
            add("norecal", 996400 + 10 * i, v, "base_relocation")
        add("fallback", 996700 + 10 * i, W, wrist_fault=["drop", 8.0])
    for i in range(10):
        for v in (W, O, "scripted", "scripted_wrist"):
            add("mock", 996500 + 10 * i, v, backend="mock", gaps_level=1.0)
    for ti, t in enumerate(TYPES):
        for j in range(3):
            for v in (W, O, "scripted", "scripted_wrist"):
                add("disturbance", 997000 + 100 * ti + 10 * j, v, disturb=t)
    for ti, t in enumerate(WRIST_TYPES):
        for j in range(3):
            for v in (W, O, "scripted", "scripted_wrist"):
                add("wrist_critical", 999000 + 100 * ti + 10 * j, v, disturb=t)
    return J


V3_RUN = r"""
import json, os, sys
os.environ["VISOR_PROFILE"] = "v3"
sys.path.insert(0, ".")
import yaml
from visor.eval.run_eval import run_jobs
if __name__ == "__main__":
    cfg = yaml.safe_load(open("checkpoints/frozen/v3/config.yaml", encoding="utf-8"))
    cfg["camera_mode"] = "overhead_only"
    cfg["upgrades"]["touch_ckpt"] = "checkpoints/frozen/v3/touch.pt"
    cfg["perception"] = dict(depth=True)
    r = run_jobs(json.load(open(sys.argv[1])), cfg, dict(default="checkpoints/frozen/v3/visor_wm.pt"), int(sys.argv[3]))
    json.dump(r, open(sys.argv[2], "w"), default=str)
"""


def run_v3(jobs: list[dict], workers: int) -> list[dict]:
    """v3 in its own frozen world (profile switch; the regression test proves that it is bit-identical to the v3 tag)."""
    tmp = ROOT / "logs" / "_v3_eval"
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "run.py").write_text(V3_RUN)
    (tmp / "jobs.json").write_text(json.dumps(jobs))
    (tmp / "out.json").unlink(missing_ok=True)
    subprocess.run([sys.executable, "-W", "ignore", str(tmp / "run.py"), str(tmp / "jobs.json"), str(tmp / "out.json"), str(workers)], cwd=ROOT, check=True,
                   env=dict(os.environ, VISOR_PROFILE="v3", VISOR_QUIET="1", PYTHONPATH=str(ROOT)))
    return json.loads((tmp / "out.json").read_text())


def run_all(J: list[dict], which: str, workers: int) -> list[dict]:
    from visor.eval.run_eval import run_jobs
    from visor.modes import apply_mode, find_pack
    from visor.paths import load_config
    cfgs, ck = {}, {}
    for m in (W, O):
        cfg = apply_mode(load_config(str(FROZEN / "config.yaml") if which == "frozen" else "config.yaml"), m)
        p = find_pack(cfg, m, which)
        cfgs[m], ck[m] = p.config(cfg), p.wm
    cfgs["fallback"], ck["fallback"] = cfgs[O], ck[O]
    return run_jobs(J, cfgs[W], ck, workers, cfgs)


# ---------------------------------------------------------------------- freeze
def git(*a) -> str:
    return subprocess.check_output(["git", *a], text=True).strip()


def freeze() -> dict:
    from visor.models.ensemble import file_hash
    from visor.modes import load_pack
    from visor.paths import load_config
    if git("status", "--porcelain", "config.yaml", *CODE):
        sys.exit("Commit the code first: the freeze records a git commit.")
    cfg = load_config()
    FROZEN.mkdir(parents=True, exist_ok=True)
    shutil.copy("config.yaml", FROZEN / "config.yaml")
    modes = {}
    for m in (W, O):
        src = Path(cfg["paths"]["checkpoints"]) / m
        load_pack(src, m)                                       # refuses files that do not match their manifest
        shutil.rmtree(FROZEN / m, ignore_errors=True)
        shutil.copytree(src, FROZEN / m)
        p = load_pack(FROZEN / m, m)
        modes[m] = dict(name=p.name, files=p.manifest["files"], settings=p.manifest["settings"], manifest=file_hash(str(FROZEN / m / "manifest.json")))
    info = dict(modes=modes, config=file_hash(str(FROZEN / "config.yaml")), git_commit=git("rev-parse", "HEAD"), frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                scenes={s: sorted({j["seed"] for j in jobs_v4("")if j["suite"] == s}) for s in dict.fromkeys(j["suite"] for j in jobs_v4(""))})
    (OUT / "freeze.json").write_text(json.dumps(info, indent=1))
    return info


def check_frozen(info: dict) -> None:
    from visor.models.ensemble import file_hash
    from visor.modes import load_pack
    for m, d in info["modes"].items():
        if load_pack(FROZEN / m, m).manifest["files"] != d["files"]:
            sys.exit(f"{m}: the frozen models changed.")
    if file_hash(str(FROZEN / "config.yaml")) != info["config"]:
        sys.exit("The frozen config.yaml changed.")
    ch = git("diff", "--name-only", info["git_commit"], "--", *CODE)
    if ch:
        sys.exit(f"Code changed after the freeze: {ch}")


# ---------------------------------------------------------------------- tables
def agg(rows: list[dict]) -> dict:
    n = len(rows)
    if not n:
        return {}
    s = lambda k: int(sum(int(r.get(k) or 0) for r in rows))
    ok = [float(r["sim_time_s"]) for r in rows if r["success"]]
    return dict(n=n, success=sum(bool(r["success"]) for r in rows), cubes=s("cubes_correct"), cube_accuracy=s("cubes_correct") / (3 * n),
                mean_time_s=float(np.mean([float(r["sim_time_s"]) for r in rows])), mean_time_success_s=float(np.mean(ok)) if ok else None,
                retries=s("retries"), estops=s("estops"), collisions=s("collisions"), surprises=s("surprises"), stalls=s("stalls"),
                errors=sum(bool(r.get("error")) for r in rows))


def sign_p(a: int, b: int) -> float:
    from math import comb
    n = a + b
    return 1.0 if not n else min(1.0, 2 * sum(comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n)


def paired(rows: list[dict], a: str, b: str, suite: str) -> dict | None:
    by = lambda v: {r["seed"]: r for r in rows if r["variant"] == v and (suite == "all" or r["suite"] == suite)}
    A, B = by(a), by(b)
    ks = sorted(set(A) & set(B))
    if not ks:
        return None
    x = np.array([[bool(A[k]["success"]), bool(B[k]["success"]), int(A[k]["cubes_correct"]), int(B[k]["cubes_correct"])] for k in ks], float)
    rng = np.random.default_rng(0)
    I = rng.integers(0, len(ks), (10000, len(ks)))
    ci = lambda d: [float(v) for v in np.percentile(d[I].mean(1), [2.5, 97.5])]
    ds, dc = x[:, 0] - x[:, 1], x[:, 2] - x[:, 3]
    oa, ob = int((ds > 0).sum()), int((ds < 0).sum())
    ca, cb = int((dc > 0).sum()), int((dc < 0).sum())
    return dict(a=a, b=b, suite=suite, n=len(ks), only_a=oa, only_b=ob, p=sign_p(oa, ob), success_diff=float(ds.mean()), success_diff_ci95=ci(ds),
                cubes_diff=float(dc.mean()), cubes_diff_ci95=ci(dc), p_cubes=sign_p(ca, cb))


def tables(res: list[dict], info: dict, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "trials.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLS, extrasaction="ignore")
        w.writeheader()
        for r in sorted(res, key=lambda r: (r["suite"], r["seed"], r["variant"])):
            fb = r.get("fallback")
            w.writerow({**{c: r.get(c, "") for c in COLS}, "success": int(bool(r["success"])), "sim_time_s": round(float(r["sim_time_s"]), 2),
                        "fallback": json.dumps(fb) if fb else ""})
    suites = list(dict.fromkeys(r["suite"] for r in res))
    var = lambda s: list(dict.fromkeys(r["variant"] for r in res if r["suite"] == s))
    sel = lambda s, v: [r for r in res if r["suite"] == s and r["variant"] == v]
    cat = lambda s, key: {v: {c: agg([r for r in sel(s, v) if r.get(key) == c]) for c in dict.fromkeys(r.get(key) for r in res if r["suite"] == s)} for v in var(s)}
    P = [paired(res, W, b, s) for s in ("gen", "disturbance", "wrist_critical", "mock", "ablation", "norecal", "all") for b in (O, "v3", "scripted", "scripted_wrist", "random_wrist")]
    P += [paired(res, O, b, s) for s in ("gen", "disturbance", "wrist_critical", "mock", "ablation") for b in ("v3", "scripted", "random_only")]
    S = dict(freeze={k: v for k, v in info.items() if k != "scenes"}, suites={s: {v: agg(sel(s, v)) for v in var(s)} for s in suites},
             per_condition=cat("gen", "condition"), per_disturbance=cat("disturbance", "disturb"), per_wrist=cat("wrist_critical", "disturb"), paired=[p for p in P if p])
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=float))
    return S


def show(S: dict) -> None:
    for s, d in S["suites"].items():
        print(f"{s:15s}" + "  ".join(f"{v} {a['success']}/{a['n']} ({a['cubes']} cubes, {a['mean_time_s']:.1f} s, contact {a['collisions']})" for v, a in d.items()))
    for p in S["paired"]:
        print(f"  {p['suite']:15s}{p['a']} vs {p['b']}: n {p['n']}, only a {p['only_a']}, only b {p['only_b']}, p {p['p']:.3f}, cubes {p['cubes_diff']:+.2f} {np.round(p['cubes_diff_ci95'], 2)}")


def v3_jobs(J: list[dict], run_id: str) -> list[dict]:
    g = [j for j in J if j["suite"] == "gen" and j["variant"] == W]
    return [dict({k: j[k] for k in ("seed", "condition", "suite", "tag")}, mode="full", wm="default", variant="v3", run_id=run_id + "_v3", episode_id=i) for i, j in enumerate(g)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--tables_only", action="store_true")
    ap.add_argument("--rehearse", default=None, metavar="DIR")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    os.chdir(ROOT)
    os.environ["VISOR_QUIET"] = "1"
    if a.freeze:
        print(json.dumps(freeze(), indent=1))
        return
    if a.rehearse:
        run_id, keep, J = "rehearsal_v4", {}, []
        for j in jobs_v4(run_id):                              # one scene per kind, moved 130000 below the test range
            s = keep.setdefault((j["suite"], j.get("disturb")), [])
            if j["seed"] not in s and len(s) < (2 if j["suite"] in ("gen", "ablation") else 1):
                s.append(j["seed"])
            if j["seed"] in s:
                J.append(dict(j, seed=j["seed"] - 130000, episode_id=len(J)))
        assert all(865000 <= j["seed"] < 870000 for j in J)
        res = run_all(J, "working", a.workers) + run_v3(v3_jobs(J, run_id), 4)
        show(tables(res, {}, Path(a.rehearse)))
        print("errors:", [r["error"] for r in res if r.get("error")])
        return
    raw = OUT / "eval_raw.json"
    if a.tables_only:
        d = json.loads(raw.read_text())
        show(tables(d["results"], d["freeze"], OUT))
        return
    if not a.run:
        ap.error("--rehearse, --freeze, --run or --tables_only")
    if raw.exists():
        sys.exit(f"{raw} exists: the test scenes are used exactly once.")
    info = json.loads((OUT / "freeze.json").read_text())
    check_frozen(info)
    run_id = time.strftime("%Y%m%d_%H%M%S") + "_test_v4"
    J = jobs_v4(run_id)
    res = run_all(J, "frozen", a.workers)
    raw.write_text(json.dumps(dict(run_id=run_id, freeze=info, results=res), indent=1, default=str))
    res += run_v3(v3_jobs(J, run_id), a.workers)
    raw.write_text(json.dumps(dict(run_id=run_id, freeze=info, results=res), indent=1, default=str))
    show(tables(res, info, OUT))


if __name__ == "__main__":
    main()
