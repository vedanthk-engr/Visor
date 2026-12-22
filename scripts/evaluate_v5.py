"""Stage 12: freeze V.I.S.O.R. v5 (both camera modes) and run the simulation and Mock test scenes exactly once.

    python scripts/evaluate_v5.py --rehearse --workers 6   # whole pipeline on validation seeds, few scenes per suite
    python scripts/evaluate_v5.py --freeze                 # needs committed code; writes results/v5/freeze.json
    python scripts/evaluate_v5.py --run --workers 6        # one use of the test seeds; resumable (finished trials are kept)
    python scripts/evaluate_v5.py --tables_only

Suites, per camera mode (test base seeds; v5 frozen, v4 frozen and the scripted controller on the same scenes):
  official     1100000  25 standard + 25 changed + 10 ablation pairs (prediction on / off)       v5, v4, scripted
  norecal      1104000  5 scenes with a moved base, only the automatic wiggle calibration        v5
  mock         1105000  10 episodes through the hardware code path on Mock with random gaps      v5
  fallback     1106000  5 scenes, the wrist camera is unplugged after 8 s (overhead_wrist only)   v5
  disturbance  1150000  8 types x 3 scenes                                                         v5, v4, scripted
  hard         1200000  harder wrist-critical suite, every type x 5 scenes                         v5, v4, scripted

Rules, fixed before the test: every finished trial is appended to eval_raw.jsonl at once and never repeated. Only
infrastructure errors (out of memory, a worker process that died) are run again, and each is logged in
eval_infra.jsonl; any other exception counts as a failed trial.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from validate_v5 import resolve  # noqa: E402
from visor.finale import simrun  # noqa: E402
from visor.finale.protocol import Trial, make_trials  # noqa: E402

OUT = ROOT / "results" / "v5"
FROZEN = ROOT / "checkpoints" / "frozen" / "v5"
W, O = "overhead_wrist", "overhead_only"
TEST = dict(official=1100000, norecal=1100000, mock=1105000, fallback=1106000, disturbance=1150000, hard=1200000)
RANGES = ["v5_test_official", "v5_test_disturb", "v5_test_wrist"]
REHEARSE = dict(official=1055000, norecal=1055000, mock=1081000, fallback=1057500, disturbance=1075000, hard=1065000)
# what the test measures: changes here after the freeze are refused (UI, docs and report scripts may still change)
CODE = ["visor/planning", "visor/models", "visor/perception", "visor/control", "visor/sim", "visor/hw", "visor/eval", "visor/data",
        "visor/safety", "visor/finale/protocol.py", "visor/finale/simrun.py", "visor/finale/taxonomy.py", "visor/cameras.py", "visor/modes.py",
        "visor/robot_spec.py", "scripts/evaluate_v5.py", "scripts/validate_v5.py"]
INFRA = re.compile(r"MemoryError|Insufficient memory|OutOfMemory|bad_alloc|returned a result with an exception set|BrokenProcessPool|paging file")
VARIANTS = [("v5", "official norecal mock fallback disturbance hard"), ("v4", "official disturbance hard"), ("scripted", "official disturbance hard")]


def git(*a) -> str:
    return subprocess.check_output(["git", *a], text=True, cwd=ROOT).strip()


def trials(suite: str, base: dict, small: bool) -> list[tuple[Trial, dict]]:
    from visor.sim.disturb import HARD_TYPES, TYPES
    b = base[suite]
    if suite == "official":
        n = dict(n_standard=2, n_changed=5, n_ablation=2) if small else {}
        return [(t, {}) for t in make_trials("ps_official", b, prefix="E", **n)]
    if suite == "norecal":
        return [(t, dict(nominal_base=False)) for t in make_trials("no_recal", b, prefix="E", n_norecal=1 if small else 5)]
    if suite == "mock":
        return [(Trial(f"EK{k:02d}", "mock", "standard", b + 10 * k), dict(backend="mock", gaps_level=1.0)) for k in range(2 if small else 10)]
    if suite == "fallback":
        return [(Trial(f"EF{k:02d}", "fallback", "standard", b + 10 * k), dict(wrist_fault=("drop", 8.0))) for k in range(2 if small else 5)]
    types, n, c = (TYPES, 3, "D") if suite == "disturbance" else (HARD_TYPES, 5, "H")
    return [(Trial(f"E{c}{i}{k}", suite, "standard", b + 1000 * i + 10 * k), dict(disturb=t)) for i, t in enumerate(types) for k in range(1 if small else n)]


def jobs(mode: str, variant: str, suites: list[str], base: dict, small: bool, run_id: str) -> list[dict]:
    J = []
    for s in suites:
        if s == "fallback" and mode != W:
            continue
        for t, extra in trials(s, base, small):
            arms = t.arms if (variant == "v5" and t.block == "ablation") else ["scripted" if variant == "scripted" else "full"]
            for arm in arms:
                J.append(dict(seed=t.seed, condition=t.condition, mode=arm, wm="default", run_id=run_id, tag=s, set=s, suite=s, trial_id=t.trial_id,
                              block=t.block, arm=arm, variant=variant, camera_mode_eval=mode, key=f"{mode}/{variant}/{s}/{t.trial_id}/{arm}", **extra))
    for k, j in enumerate(J):
        j["episode_id"] = k
    return J


def run_block(J: list[dict], cfgs: dict, ck: dict, workers: int, raw: Path, infra: Path) -> None:
    """Every job once; rows are appended as they finish. Infrastructure errors come back with fewer workers."""
    from visor.eval.run_eval import _init_worker, run_job
    done = {json.loads(x)["key"] for x in raw.read_text(encoding="utf-8").splitlines()} if raw.exists() else set()
    todo = [j for j in J if j["key"] not in done]
    for attempt in range(5):
        if not todo:
            return
        w = max(1, workers >> attempt)
        again = []
        with ProcessPoolExecutor(w, initializer=_init_worker, initargs=(cfgs["default"], ck, cfgs)) as ex:
            fut = {ex.submit(run_job, j): j for j in todo}
            for f in as_completed(fut):
                j = fut[f]
                try:
                    r = f.result()
                    err = str(r.get("error") or "")
                except (BrokenProcessPool, MemoryError, OSError) as e:
                    r, err = None, f"BrokenProcessPool {e!r}"
                if r is None or INFRA.search(err):
                    again.append(j)
                    with open(infra, "a", encoding="utf-8") as h:
                        h.write(json.dumps(dict(key=j["key"], attempt=attempt, workers=w, error=err[:300], at=time.strftime("%F %T"))) + "\n")
                    continue
                row = dict(simrun.slim(r), key=j["key"], suite=j["suite"], variant=j["variant"], camera_mode=j["camera_mode_eval"],
                           disturb=j.get("disturb"), error=r.get("error"))
                with open(raw, "a", encoding="utf-8") as h:
                    h.write(json.dumps(row, default=str) + "\n")
        todo = again
    if todo:
        sys.exit(f"{len(todo)} trials still hit infrastructure errors; free some memory and start --run again (finished trials are kept).")


def frozen_cfg(mode: str, base_cfg: Path) -> dict:
    from visor.modes import apply_mode
    from visor.paths import load_config
    return apply_mode(load_config(base_cfg), mode)


def run_all(raw: Path, base: dict, small: bool, workers: int, cfg_path: Path, pack: str) -> None:
    os.environ.setdefault("VISOR_QUIET", "1")
    run_id = "v5_rehearsal" if small else "v5_test"
    for mode in (W, O):
        for variant, suites in VARIANTS:
            cfgs, ck = resolve(frozen_cfg(mode, cfg_path), "v4" if variant == "v4" else pack, None)
            J = jobs(mode, variant, suites.split(), base, small, f"{run_id}_{mode}_{variant}")
            t0 = time.time()
            run_block(J, cfgs, ck, workers, raw, raw.with_name(raw.stem + "_infra.jsonl"))
            R = [r for r in read(raw) if r["camera_mode"] == mode and r["variant"] == variant and r["arm"] != "random"]
            print(f"[{run_id}] {mode} {variant}: {sum(bool(r['success']) for r in R)}/{len(R)} sorted all three, {time.time() - t0:.0f} s", flush=True)


def read(raw: Path) -> list[dict]:
    return [json.loads(x) for x in raw.read_text(encoding="utf-8").splitlines()]


def freeze() -> dict:
    from visor.finale.freeze import code_hash
    from visor.models.ensemble import file_hash
    from visor.modes import load_pack
    from visor.paths import load_config
    if (OUT / "freeze.json").exists() and (OUT / "eval_raw.jsonl").exists():
        sys.exit("v5 was already frozen and tested.")
    if git("status", "--porcelain", "config.yaml", *CODE):
        sys.exit("Commit the code first: the freeze records a git commit.")
    cfg = load_config(ROOT / "config.yaml")
    FROZEN.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "config.yaml", FROZEN / "config.yaml")
    modes = {}
    for m in (W, O):
        src = ROOT / cfg["paths"]["checkpoints"] / m
        load_pack(src, m)                                       # refuses files that do not match their manifest
        shutil.rmtree(FROZEN / m, ignore_errors=True)
        shutil.copytree(src, FROZEN / m)
        p = load_pack(FROZEN / m, m)
        modes[m] = dict(name=p.name, files=p.manifest["files"], settings=p.manifest["settings"], manifest=file_hash(str(FROZEN / m / "manifest.json")))
    info = dict(version="v5", modes=modes, config=file_hash(str(FROZEN / "config.yaml")), git_commit=git("rev-parse", "HEAD"), code_hash=code_hash(),
                code_paths=CODE, frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"), test_base_seeds=TEST, infra_rule=INFRA.pattern)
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


def tables(raw: Path, out: Path) -> dict:
    R = read(raw)
    S: dict = dict(modes={}, infra_retries=0)
    inf = raw.with_name(raw.stem + "_infra.jsonl")
    if inf.exists():
        S["infra_retries"] = len(inf.read_text(encoding="utf-8").splitlines())
    for m in (W, O):
        M = S["modes"][m] = dict(suites={}, paired=[])
        sel = lambda s, v: [r for r in R if r["camera_mode"] == m and r["suite"] == s and r["variant"] == v]
        for s in TEST:
            for v, _ in VARIANTS:
                rows = sel(s, v)
                if not rows:
                    continue
                arm = "scripted" if v == "scripted" else "full"
                full = [r for r in rows if r["arm"] == arm]
                d = dict(all=simrun.agg(full), errors=sum(bool(r.get("error")) for r in full))
                if s == "official":
                    d["protocol"] = simrun.summarize(rows, arm)
                if s in ("disturbance", "hard"):
                    d["by_type"] = {t: simrun.agg([r for r in full if r["disturb"] == t]) for t in dict.fromkeys(r["disturb"] for r in full)}
                if s == "fallback":
                    d["fallback"] = [r.get("fallback") for r in full]
                M["suites"].setdefault(s, {})[v] = d
        for b in ("v4", "scripted"):
            for s in ("official", "disturbance", "hard"):
                A = {(r["trial_id"]): bool(r["success"]) for r in sel(s, "v5") if r["arm"] == "full"}
                B = {(r["trial_id"]): bool(r["success"]) for r in sel(s, b)}
                k = sorted(set(A) & set(B))
                a_, b_ = sum(A[x] and not B[x] for x in k), sum(B[x] and not A[x] for x in k)
                M["paired"].append(dict(suite=s, a="v5", b=b, n=len(k), only_a=a_, only_b=b_, p_mcnemar=simrun.mcnemar_p(a_, b_)))
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=str))
    for m, M in S["modes"].items():
        print(f"== {m}")
        for s, D in M["suites"].items():
            print(f"  {s:12s}" + "   ".join(f"{v} {d['all']['success']}/{d['all']['n']} ({d['all']['collision']} coll, {d['errors']} err)" for v, d in D.items()))
        for p in M["paired"]:
            print(f"  {p['suite']:12s}v5 vs {p['b']}: n {p['n']}, only v5 {p['only_a']}, only {p['b']} {p['only_b']}, p {p['p_mcnemar']}")
    return S


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--rehearse", action="store_true")
    ap.add_argument("--tables_only", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    raw = OUT / "eval_raw.jsonl"
    if a.rehearse:
        from visor.seeds import guard_validation
        guard_validation([t.seed for s in REHEARSE for t, _ in trials(s, REHEARSE, True)])
        d = OUT / "rehearsal_stage12"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        run_all(d / "eval_raw.jsonl", REHEARSE, True, a.workers, ROOT / "config.yaml", "working")
        tables(d / "eval_raw.jsonl", d)
    if a.freeze:
        f = freeze()
        print(f"[freeze] v5 at {f['git_commit'][:10]}, code {f['code_hash'][:12]}")
    if a.run:
        from visor.seeds import checkout, load
        if not (OUT / "freeze.json").exists():
            sys.exit("Freeze first.")
        check_frozen(json.loads((OUT / "freeze.json").read_text()))
        reg = load()
        for r in RANGES:
            if not reg[r].used:
                checkout(r, "scripts/evaluate_v5.py --run")
            elif reg[r].used_by != "scripts/evaluate_v5.py --run":
                sys.exit(f"{r} was used by {reg[r].used_by}")
        run_all(raw, TEST, False, a.workers, FROZEN / "config.yaml", "frozen")
        tables(raw, OUT)
    if a.tables_only:
        tables(raw, OUT)


if __name__ == "__main__":
    main()
