# Stage 3 review: collisions and fallback

**Verdict: partly met.**
- **Collisions:** the −50% target is **not met**. Every lever tried was measured and rejected on its own data, and the default behaviour is unchanged.
- **Contacts:** classification works and is in every run.
- **Fallback:** the wrist heartbeat makes fallback a per-control-step check. Its numbers are in the fallback section below.

## What the contacts are

`scripts/contact_analysis.py` → `results/v5/perf/contacts.md`.

- **Kind:** every contact step in v5 validation is a finger on a bin wall. There are no link, table or cube collisions.
- **Force:** median force is 28–32 N, so almost every contact step counts as a collision under the ≥10 N rule.
- **When:** contacts happen while reaching for, descending to, or grasping a cube that sits inside a bin, or a cube that touches a bin wall. In these cases the finger clearance of the best grasp is about 4 mm, or negative (no grasp fits).
- **Where:** they concentrate in a few scenes. 15 of the 95 official+mixed validation scenes ever produced a collision, and 6–8 of them do so in a given configuration.

## Why the totals are a bad A/B metric

Episodes are deterministic for a given code, config and seed: the 3 repeats of each scene in the `contact` set gave identical counts. But any change to the planner perturbs the trajectories, and per-scene collision steps then move both ways:
- careful vs base, overhead_only: 31→12, 17→54, 16→3, 1→14 steps;
- the threshold-0.6 veto never fires (no candidate reaches P = 0.6), yet its run gave 52 collision steps against 96 for the unchanged baseline run made a few commits earlier.

So I compared settings on the **contact set**: the 15 scenes that ever collided, ×3. That set holds most of the signal. I also report colliding scenes as well as steps.

## Levers tried (all validation seeds, never test seeds)

| Lever (key) | overhead_only | overhead_wrist | Kept? |
|---|---|---|---|
| Baseline (contact set, 45 episodes) | 42/45 sorted, 288 collision steps, 8 scenes | 45/45 sorted, 117 steps, 6 scenes | — |
| Slow down risky reach/descend: `upgrades.careful_p=0.15` | 42/45, **381** steps, 8 scenes | 45/45, **129** steps, 3 scenes | No: steps went up in both modes |
| Raw collision-head veto 0.3: `veto_raw_p=0.3, veto_scope=all` (official+mixed) | 84/85, 63 steps (baseline run 96) | 85/85, 61 steps (baseline 61) | No: within run-to-run noise |
| Veto 0.6 (official+mixed) | 84/85, 52 steps | not usable (8 episodes died of MemoryError, see below) | No: never fires (probe) |
| Stop the chunk when the arm lags its command | — | — | Not built: probe shows no separation (below) |

**Collision-head probe** (`scripts/collision_probe.py`, `results/v5/perf/collision_probe_overhead_only.json`):
- On clean decisions, the chosen action has P(collision) mean 0.011 and p95 0.057.
- The decisions that did touch a wall had P = 0.33–0.40.
- So the head does notice tight geometry. But the action it flags is usually the only grasp of that cube, so a veto just delays it and a slow-down does not lower the force enough.

**Tracking probe** (`scripts/tracking_probe.py`, `results/v5/perf/tracking_probe_overhead_only.json`):
- The commanded-vs-measured joint error is a median of 4.7° in free motion and 4.2° during wall contact.
- The command leads the arm by design, so this error cannot tell a blocked move from a normal one: any stop threshold catches contacts only as often as it falsely stops free motion.
- The same data set the Twin Divergence Monitor's thresholds: 10° and 16°, against free-motion p99 of 8° and p99.9 of 15°.

## Fallback (wrist heartbeat)

- `perception.wrist_deadline_ms: 450`. Every 50 ms control step checks the age of the newest wrist picture, so a lost camera is caught inside a chunk rather than at the next look.
- On the real camera, a frozen driver that repeats the same picture counts as lost: the grab thread tracks the time of the last *changed* frame.
- Measured on the Mock rig (`run_real --backend mock --real --slow --wrist_fault S`, practice seeds): detected after 450 ms (fault at 15 s) and 500 ms (fault at 20 s), so within the 0.5 s limit.
- Sorted all three, `overhead_wrist`, seeds 1301700-1301704:

  | | no fault | wrist camera lost at 20 s | `overhead_only` |
  |---|---|---|---|
  | before the zone fix | 4/5 | 1/5 | 3/5 |
  | after the zone fix | 5/5 | 5/5 | 5/5 |

  The 1/5 looked like a fallback problem and was not one. In every failed Mock episode the exclusion zone had raised a false alarm and the arm was waiting for a confirmation that nobody gave. Two causes: the parked arm's own shadow is part of the learnt background, so the table looks "changed" when the arm swings away; and the zone was never told the calibrated base pose, so with a moved base it expected the arm in the wrong place. Both are fixed and have regression tests (`tests/test_safety_zone.py`).
- During a real hold the planner now waits (up to 60 s) instead of using up its plan steps on moves that are not executed.
- `zone_eval`, 24 episodes: hand-free episodes stopped by a false alarm 5 -> 0. Hand frames detected 93.4 % (93.5 % without the shadow rule), hand events 227/232. The per-frame rate is below the 95 % target of Stage 4; the earlier 97.4 % came from 12 episodes.

## Honest gaps and what would work

- Contacts with a cube inside a bin need a different grasp, not a different choice. Options: a top-down pinch with a narrower jaw opening, a nudge out of the bin, or asking the operator. I did not build these before the freeze. The time went to measurement, which showed that the cheap levers do not work.
- Collision steps are reported with their scene count everywhere, so a judge sees "8 of 95 scenes" rather than a bare step total.

## Infrastructure lesson

A browser e2e run overlapped a 10-worker validation. Workers ran out of memory: 8 episodes failed with MemoryError, and one validation pool hung for good after a worker died.
- Those rows are infrastructure failures and are not counted.
- Browser tests and validation pools no longer run at the same time.

## Improvement pass

- The contact set was added to `validate_v5.py` (`--sets contact`).
- Rows carry `careful_moves`, and histories carry contacts per decision.
- `contact_kind` is in every episode summary, and `scripts/collision_compare.py` shows sorts and collisions side by side.
