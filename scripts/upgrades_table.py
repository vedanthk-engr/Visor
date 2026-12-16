"""Build results/v2/upgrades.csv from the on/off validation runs (14 standard validation scenes, same seeds, r0 model)
and the upgrade-specific evaluation files.   python scripts/upgrades_table.py

Reference run "all on" = tag r0_ACE (A, C, E on; B, J off — the frozen configuration). Each "off" run switches one
upgrade off from that reference; "+B" / "+J" switch one on.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

R = Path("results/v2")


def val(tag):
    p = R / f"val_{tag}_sim.json"
    if not p.exists():
        return None
    rs = json.loads(p.read_text())["results"]
    n = len(rs)
    lat = [float(r["latency_mean_ms"]) for r in rs if r.get("latency_mean_ms")]
    return dict(n=n, success=sum(bool(r["success"]) for r in rs), cubes=sum(int(r["cubes_correct"]) for r in rs),
                time=sum(float(r["sim_time_s"]) for r in rs) / n, stalls=sum(int(r.get("stalls", 0)) for r in rs),
                surprises=sum(int(r.get("surprises", 0)) for r in rs),
                latency=sum(lat) / len(lat) if lat else None)


def fmt(v):
    return "" if v is None else f"{v['success']}/{v['n']} ({v['cubes']}/{3 * v['n']} cubes, {v['time']:.1f} s)"


def main() -> None:
    ref = val("r0_ACE")
    none = val("abl_none")
    rows = []

    def add(up, desc, on, off, note, kept):
        d_s = (on["success"] - off["success"]) if on and off else ""
        d_c = (on["cubes"] - off["cubes"]) if on and off else ""
        rows.append(dict(upgrade=up, description=desc, with_upgrade=fmt(on), without=fmt(off), delta_full_sorts=d_s,
                         delta_cubes=d_c, other_metric=note, kept=kept))
    te = json.loads((R / "touch_eval.json").read_text()) if (R / "touch_eval.json").exists() else {}
    tv = te.get("val", {})
    add("A", "proprioceptive touch classifier gates the held inference", ref, val("abl_noA"),
        f"contact-type acc {tv.get('accuracy', 0):.3f}; bin wall read as cube {tv.get('wall_read_as_cube')}/"
        f"{tv.get('wall_total')}", "yes")
    vh = json.loads((R / "value_head_eval.json").read_text()) if (R / "value_head_eval.json").exists() else {}
    on_b = val("abl_plusB")
    add("B", "learned value head (2-step beam not built)", on_b, ref,
        f"value corr {vh.get('val_corr', 0):.2f}", "yes" if on_b and ref and on_b["success"] > ref["success"] else "no (not better)")
    off_c = val("abl_noC")
    add("C", "stall detector + boredom penalty", ref, off_c,
        f"stalls detected {ref['stalls'] if ref else ''} on vs {off_c['stalls'] if off_c else ''} off (loop rate)", "yes")
    cf = json.loads((R / "conformal.json").read_text()) if (R / "conformal.json").exists() else {}
    h = cf.get("heldout", {})
    def rng(d):
        v = [d[p]["false_alarm"] for p in ("reach", "grasp", "carry", "place") if p in d]
        return f"{min(v):.1%}–{max(v):.1%}" if v else "?"
    cp, pp = h.get("conformal_per_phase", {}), h.get("pooled_p95", {})
    add("E", "per-phase split-conformal surprise thresholds", ref, val("abl_noE"),
        f"held-out false alarms per phase {rng(cp)} (pooled threshold: {rng(pp)}); overall "
        f"{cp.get('false_alarm', 0):.1%}; detection {cp.get('detection', 0):.1%}", "yes")
    add("I", "explanations (score terms chosen vs runner-up + reason) in every decision record", None, None,
        "no behaviour change by design", "yes")
    on_j = val("abl_plusJ")
    add("J", "precomputed top-down IK table (latency)", on_j, ref,
        f"latency {on_j['latency']:.0f} vs {ref['latency']:.0f} ms" if on_j and ref and on_j["latency"] else
        "profile: 908 -> 447 ms per decision", "measured only (off in frozen config)")
    rk = json.loads((R / "real_finetune_mock.json").read_text()) if (R / "real_finetune_mock.json").exists() else {}
    note = ""
    if rk:
        g = lambda v, k: f"{rk[v].get(k, float('nan')):.1f}"
        note = (f"Mock-hardware held-out +16 error (moving cube / gripper, mm): sim-only "
                f"{g('sim_only', 'moving_cube_err_mm_h16')}/{g('sim_only', 'gripper_err_mm_h16')}, fine-tune "
                f"{g('finetune', 'moving_cube_err_mm_h16')}/{g('finetune', 'gripper_err_mm_h16')}, residual "
                f"{g('residual', 'moving_cube_err_mm_h16')}/{g('residual', 'gripper_err_mm_h16')}; chosen {rk.get('chosen')}")
    add("K", "residual world model (sim-to-real)", None, None, note or "not run", "hardware path only")
    add("F", "self-reset (un-sort) for unattended practice", None, None,
        "could not reliably pick cubes out of bins in sim", "no (experimental, manual reset used)")
    for u, d in (("D", "information-gain active perception"), ("G", "perception-aware world model"),
                 ("H", "hindsight surprise replay")):
        add(u, d, None, None, "not implemented in the time available", "no")
    rows.append(dict(upgrade="all", description="A + C + E vs everything off", with_upgrade=fmt(ref),
                     without=fmt(none), delta_full_sorts=(ref["success"] - none["success"]) if ref and none else "",
                     delta_cubes=(ref["cubes"] - none["cubes"]) if ref and none else "", other_metric="", kept=""))
    with open(R / "upgrades.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r["upgrade"], "|", r["with_upgrade"], "|", r["without"], "|", r["delta_full_sorts"], "|", r["other_metric"])


if __name__ == "__main__":
    main()
