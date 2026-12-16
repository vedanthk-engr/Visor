"""Stage 12: one improvement round's bookkeeping — categorize failures, record before/after, plot progress.

    python scripts/improve_round.py report --round 1 --val results/v3/val_r1_all_sim.json [--dist results/v3/disturbance_val.json]
    python scripts/improve_round.py progress            # results/rounds/progress.png from results/rounds/rounds.json

Each failed or slow episode (> 60 s) gets ONE category from its log (decision history + summary):
perception miss, wrong held state, stall/loop, grasp slip, drop, collision, safety hold, timeout, calibration.
The fix itself (one hypothesis per round) is made by hand/agent and recorded with ``--hypothesis`` / ``--fix``.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROUNDS = Path("results/rounds")
SLOW_S = 60.0


def categorize(r: dict) -> str | None:
    if r.get("success") and float(r.get("sim_time_s", 0)) <= SLOW_S:
        return None
    if r.get("error"):
        return "crash"
    cal = r.get("calib") or {}
    if cal and cal.get("ok") is False:
        return "calibration"
    if cal.get("trans_err_mm", 0) > 10:
        return "calibration"
    h = r.get("history", [])
    kinds = [x["kind"] for x in h]
    if int(r.get("collisions", 0)) > 0:
        return "collision"
    if int(r.get("estops", 0)) >= 5:
        return "safety hold"
    # loop: long runs of reach/perturb/look without a grasp
    run, worst = 0, 0
    for k in kinds:
        run = run + 1 if k in ("reach", "perturb", "look", "stall", "observe") else 0
        worst = max(worst, run)
    if worst >= 12 or int(r.get("stalls", 0)) >= 3:
        return "stall/loop"
    n_grasp = kinds.count("grasp")
    n_place = kinds.count("place")
    if n_grasp > n_place + 2:
        return "grasp slip"
    if kinds.count("release") > n_place + 1:
        return "drop"
    if int(r.get("observe_actions", 0)) >= 6:
        return "perception miss"
    if int(r.get("retries", 0)) >= 3:
        return "wrong held state"
    return "timeout" if not r.get("success") else "slow"


def report(a) -> None:
    out = ROUNDS / f"round_{a.round}"
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads(Path(a.val).read_text())["results"]
    if a.dist and Path(a.dist).exists():
        rows += [dict(r, condition="disturb:" + r.get("disturb", "?"))
                 for r in json.loads(Path(a.dist).read_text())["results"] if r["mode"] == "full"]
    cats = Counter()
    lines = [f"# Round {a.round} — failures", "", f"source: `{a.val}`" + (f", `{a.dist}`" if a.dist else ""), ""]
    if a.hypothesis:
        lines += [f"**Hypothesis:** {a.hypothesis}", ""]
    if a.fix:
        lines += [f"**Fix:** {a.fix}", ""]
    lines += ["| seed | condition | cubes | time s | category | log |", "|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("mode", "full") != "full":
            continue
        c = categorize(r)
        if c is None:
            continue
        cats[c] += 1
        lines.append(f"| {r['seed']} | {r['condition']} | {r['cubes_correct']}/3 | {float(r['sim_time_s']):.0f} | {c} | "
                     f"`{r.get('log_file', '')}` |")
    lines += ["", "## Categories", ""] + [f"- {k}: {v}" for k, v in cats.most_common()]
    (out / "failures.md").write_text("\n".join(lines), encoding="utf-8")
    full = [r for r in rows if r.get("mode", "full") == "full" and not str(r["condition"]).startswith("disturb")]
    dist = [r for r in rows if str(r["condition"]).startswith("disturb")]
    summ = dict(round=a.round, val=a.val, success=sum(bool(r["success"]) for r in full), n=len(full),
                cubes=sum(int(r["cubes_correct"]) for r in full),
                dist_success=sum(bool(r["success"]) for r in dist), dist_n=len(dist),
                categories=dict(cats), hypothesis=a.hypothesis, fix=a.fix, accepted=a.accepted)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    reg = ROUNDS / "rounds.json"
    allr = json.loads(reg.read_text()) if reg.exists() else []
    allr = [x for x in allr if x["round"] != a.round] + [summ]
    reg.write_text(json.dumps(sorted(allr, key=lambda x: x["round"]), indent=1))
    print(json.dumps(summ, indent=1))


def report_v3(a) -> None:
    """v3 round: one validate_v3 file holds all three validation sets (val60, std14, dist)."""
    out = Path(a.root) / f"round_{a.round}"
    out.mkdir(parents=True, exist_ok=True)
    d = json.loads(Path(a.val).read_text())
    rows = [r for r in d["results"] if r.get("mode", "full") == "full"]
    cats, bad = Counter(), []
    for r in rows:
        c = categorize(r)
        if c:
            cats[c] += 1
            bad.append((r, c))
    L = [f"# Round {a.round}: failures", "", f"Source: `{a.val}` (model {d['ckpt_sha']})", "", f"**Hypothesis:** {a.hypothesis}", "",
         f"**Change:** {a.fix}", "", f"**Kept:** {'yes' if a.accepted else 'no, reverted'}", "",
         "Listed: every run that failed, touched a collision, or took more than 60 s.", "",
         "| set | seed | condition | cubes | time s | category | log |", "|---|---|---|---|---|---|---|"]
    L += [f"| {r['set']} | {r['seed']} | {r.get('disturb') or r['condition']} | {r['cubes_correct']}/3 | {float(r['sim_time_s']):.0f} | {c} | "
          f"`{r.get('log_file', '')}` |" for r, c in bad]
    L += ["", "## Categories", ""] + [f"- {k}: {v}" for k, v in cats.most_common()]
    (out / "failures.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    S = {st: d["summary"][st]["full"] for st in d["summary"] if "full" in d["summary"][st]}
    summ = dict(round=a.round, val=a.val, ckpt_sha=d["ckpt_sha"], sets=S, success=sum(v["success"] for v in S.values()),
                n=sum(v["n"] for v in S.values()), cubes=sum(v["cubes"] for v in S.values()),
                collisions=sum(v["collisions"] for v in S.values()), categories=dict(cats), hypothesis=a.hypothesis,
                fix=a.fix, accepted=a.accepted)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    reg = Path(a.root) / "rounds.json"
    allr = [x for x in (json.loads(reg.read_text()) if reg.exists() else []) if x["round"] != a.round] + [summ]
    reg.write_text(json.dumps(sorted(allr, key=lambda x: x["round"]), indent=1))
    print(json.dumps({k: summ[k] for k in ("round", "success", "n", "cubes", "collisions", "categories", "accepted")}))


def progress_v3(a) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rs = json.loads((Path(a.root) / "rounds.json").read_text())
    x = [r["round"] for r in rs]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for st, lab, c in (("val60", "60 mixed scenes", "#1f7ea6"), ("std14", "14 earlier scenes", "#7d8794"), ("dist", "24 disturbed scenes", "#c9772b")):
        pts = [(r["round"], 100 * r["sets"][st]["success"] / r["sets"][st]["n"]) for r in rs if st in r["sets"]]
        if pts:
            ax[0].plot(*zip(*pts), "o-", color=c, label=lab)
    ax[0].set(title="Scenes fully sorted, % (validation)", xlabel="Round", ylim=(0, 104))
    ax[0].legend(frameon=False, fontsize=8, loc="lower right")
    ax[1].bar(x, [r["collisions"] for r in rs], color=["#1f7ea6" if r["accepted"] else "#dde2e8" for r in rs], width=0.6)
    ax[1].set(title="Collision steps, all validation scenes (pale: reverted)", xlabel="Round")
    for q in ax:
        q.spines[["top", "right"]].set_visible(False)
        q.set_xticks(x)
    fig.tight_layout()
    fig.savefig(Path(a.root) / "progress.png", dpi=150)


def progress(_a) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rs = json.loads((ROUNDS / "rounds.json").read_text())
    x = [r["round"] for r in rs]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(x, [r["success"] for r in rs], "o-", color="#2a6fdb", label="full sorts (of 14)")
    ax[0].plot(x, [r["cubes"] / 3 for r in rs], "s--", color="#888", label="cubes / 3")
    for r in rs:
        if not r.get("accepted", True):
            ax[0].annotate("reverted", (r["round"], r["success"]), textcoords="offset points", xytext=(0, 8),
                           ha="center", fontsize=8, color="#b33")
    ax[0].set_xlabel("round")
    ax[0].set_title("Standard validation (seeds 850000+)")
    ax[0].set_ylim(0, 14.5)
    ax[0].legend(frameon=False, fontsize=8)
    d = [(r["round"], 100 * r["dist_success"] / r["dist_n"]) for r in rs if r.get("dist_n")]
    if d:
        ax[1].plot(*zip(*d), "o-", color="#d9822b")
    ax[1].set_xlabel("round")
    ax[1].set_title("Disturbance validation: full sorts (%)")
    ax[1].set_ylim(0, 100)
    for a_ in ax:
        a_.spines[["top", "right"]].set_visible(False)
        a_.set_xticks(x)
    fig.tight_layout()
    fig.savefig(ROUNDS / "progress.png", dpi=150)
    print("wrote", ROUNDS / "progress.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report")
    r.add_argument("--round", type=int, required=True)
    r.add_argument("--val", required=True)
    r.add_argument("--dist", default=None)
    r.add_argument("--hypothesis", default="")
    r.add_argument("--fix", default="")
    r.add_argument("--accepted", type=lambda s: s.lower() in ("1", "true", "yes"), default=True)
    r.add_argument("--root", default=None, help="results/v3/rounds selects the v3 format")
    sub.add_parser("progress").add_argument("--root", default=None)
    a = ap.parse_args()
    v3 = {"report": report_v3, "progress": progress_v3}
    (v3 if a.root else {"report": report, "progress": progress})[a.cmd](a)


if __name__ == "__main__":
    main()
