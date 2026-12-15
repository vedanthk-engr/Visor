# v2 baseline: why the app lags (measured before any v3 change)

Machine: Windows 11, 12 logical cores, AMD Radeon 740M (used by MuJoCo and the browser), RTX 4050 idle, torch CPU.
Sources: `decision_v2.json` (3 episodes, one process, 166 decisions), `pyspy_v2.speedscope.json` (6,706 samples),
`app_v2.json` (25 s of a combined scene, headless Chromium 1080p on the Radeon GPU).

**Correction to v2's published latency.** v2 reports 604 ms mean per decision. That was measured with 4 episodes in
parallel. One process alone needs **154 ms mean / 291 ms p95**. All v3 before/after comparisons use the
single-process number, so v3's speed-up is not inflated by the old measurement condition.

## Ranked causes
| # | Cause | Evidence | Effect |
|---|---|---|---|
| 1 | **Sim, control, perception, planner, rendering and telemetry share one Python thread** | joint updates arrive in bursts: gap p50 13 ms, p95 371 ms, max 566 ms; real-time factor 0.88 with the app open | the arm freezes between chunks; this is the visible lag |
| 2 | **Perception: 78 ms per observation** (60 % of wall time incl. rendering) | `_bin_wall_mask` 36 ms, `chroma_masks` 14 ms x2, `backproject` 9 ms; whole-image float64 numpy reductions | blocks every decision |
| 3 | **Every decision observes twice**: the log record renders and runs perception again | `log_record` 173 ms mean per decision | doubles #2 for nothing |
| 4 | **IK: ~97 scalar solves per decision**, 102 ms mean | py-spy: 21 % inclusive in `solve_robust`, 15 % in the multi-start | most of the planning latency |
| 5 | Synthetic sensor noise: 22 ms per frame (RGB 17.7, depth 4.6); the renders themselves take 3.2 + 3.6 ms | micro-benchmark | sim-only cost |
| 6 | World-model forward: 32 ms (5 members called one by one, 3 calls) | `wm_forward` | second part of planning latency |
| 7 | Cameras published only every other control step from the sim thread | 8.7 fps per camera | choppy video |

Not a cause: the browser. The v2 UI held 60 fps (median and p5) with 2 long tasks in 25 s. JSON telemetry is 229 kB/s.

Consequence: moving work off the sim thread fixes #1 and #7; vectorizing perception and IK fixes #2, #4 and #5;
building the log from the next decision's observation removes #3.
