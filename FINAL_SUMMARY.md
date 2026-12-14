# V.I.S.O.R. v2 — final summary

V.I.S.O.R. moved from the v1 SO-ARM100 simulation to the **SO-101**: a calibrated MuJoCo twin, the complete real-arm
code path verified on Mock hardware, upgrades A–K measured one at a time, three improvement rounds, and **VISOR
Mission Control**. Every number below comes from files in `results/v2/`. **Nothing has run on a physical SO-101
yet.** HARDWARE_TODO.md lists what remains.

## What was built
- **SO-101 twin + hardware layer:** LeRobot SO101 driver, USB camera, Mock backends hiding a randomized-gap MuJoCo
  world, and the RealSafety layer (limits, velocity/acceleration caps, geofence, load/temperature holds, watchdog,
  e-stop, slow mode).
- **Sim-to-real tools:** camera, table, base, joint and colour calibration with printables; Nelder-Mead system
  identification; RGB-only perception.
- **Real-arm scripts:** `run_real.py` (typed confirmation, shadow → slow → unlock), `collect_real.py`,
  `train_v2.py --real` (fine-tune vs residual), `eval_real.py` plus protocol.
- **Upgrades:** A touch, C stall detector and E per-phase conformal surprise are on. B value head and J IK table were
  measured and switched off. I explanations are logged. K residual was compared. F self-reset is experimental.
  D, G and H were not built.
- **Mission Control:** FastAPI + 20 Hz WebSocket telemetry, React/three.js twin, 11 panels, e-stop, replay.

## Results (frozen `dffaa10c422b627a`, test seeds used once)
| | result |
|---|---|
| sim test, 25 scenes | **17/25 full, 64/75 cubes (85 %)** · no prediction 1/75 · scripted 71/75 · flat-MLP 69/75 · v1 decision layer 59/75 |
| prediction on vs off | +2.52 cubes/scene, CI [2.2, 2.8], p < 10⁻⁷; ablation 22/30 vs 0/30, p = 0.004 |
| disturbances, 24 scenes | 16/24, 59/72 cubes · scripted 68/72 · no prediction 2/72 |
| Mock hardware, 10 episodes | 6/10, 26/30 cubes through the real-arm code path |
| upgrades (validation) | all off 6/14 → A + C + E 12/14; C alone +3 |
| sysID (Mock) | tracking 6.32 → 2.89 mrad (−54 %) |
| perception | 1.5–1.6 mm, 100 % detection |
| real-path on Mock | shadow ≤ 0.026 rad motion; slow 5/7 full; unlock logic refused correctly; fine-tune +16 gripper 26 → 6 mm |
| prediction evidence | +16 moving-cube error 14.6 mm (chosen) / 15.6 mm (counterfactual); touch 99.1 %; value corr 0.88 |

## Honest reading
Prediction is what makes the planner work, but on the test scenes the full v2 system is **not** better than a
hand-written scripted controller with the same perception, nor than the flat-MLP planner (trained on more data).
The upgrades' validation gain did not carry over measurably (vs v1 decision layer: +0.2 cubes/scene, p = 0.51).
Latency is about 600 ms per decision, far above the 120 ms target. The worst case is a cube starting in a wrong bin (0/3).

## Where things are
`README.md` (v2 then v1) · `outputs/report_v2.html` · `outputs/demo_v2_*.mp4` · `PITCH_NOTES.md` ·
`DECISIONS.md` · `HARDWARE_TODO.md` · `docs/REAL_EVAL_PROTOCOL.md` · launch everything:
`python scripts/launch_all_v2.py`.

---

# Appendix — v1 final summary (unchanged)


Simulation prototype for CodeRed26 Track 4 PS-1: an SO-ARM100 (MuJoCo) sorts red/green/blue cubes into matching bins
by planning with a learned action-conditioned world model. Every number below comes from files in `results/`.

## What was built
- Randomized MuJoCo scene (layout, lighting, table surface, base relocation, combined), noisy overhead RGB-D perception,
  wiggle self-calibration, IK + action-chunk primitives + safety filter.
- Data: 300 scripted-expert episodes (95.3 % expert success, 18 % injected failures, exploration) + 120 on-policy
  planner episodes (DAgger-style). Split by whole episode / scene configuration.
- World models: object-centric transformer ensemble (5 × 287 k params, chosen on validation) and flat-MLP ensemble
  (5 × 184 k params). Predict state at +8/+16 steps and grasp/place/collision/drop probabilities.
- MPC planner: ~80 imagined 16-step candidates per decision (phase-relevant proposals + CEM), predicted-outcome scoring
  with uncertainty penalty, execute 8, replan; surprise monitor; active perception; JSONL logs per decision.

## Results (frozen checkpoint `776b04208756dd96`, test seeds never used before)
| | result |
|---|---|
| generalization, 25 trials | **20/25 (80 %)** full success — standard 5/5, layout 4/5, lighting 4/5, surface 3/5, base relocation 3/3, combined 1/2 |
| ablation, 10 paired scenes | world model **9/10** (28/30 cubes) vs prediction-disabled random candidates **0/10** (0/30); +2.8 cubes/scene, sign test p = 0.002 |
| scripted controller, same 10 scenes | 9/10 (29/30 cubes) — **the world model is on par with, not better than, a hand-written controller** |
| flat MLP in the planner | 6/10 (20/30) |
| base relocation without / with calibration | 0/5 vs 5/5 (calibration error 0.1–1.3 mm) |
| world model, held-out test episodes | moving-cube error 5.6 / 7.8 / 11.1 mm at +8 / +16 / +32 steps (physics baseline 26.4 mm at +16); AUROC grasp 0.995, place 1.000, collision 0.968, drop 0.976; uncertainty–error ρ 0.84 |
| counterfactual prediction | actions not taken, executed from snapshots: 7.9 mm from the true state (chosen 8.0 mm); from the perceived state 18.2 / 14.7 mm — perception dominates the closed-loop error |
| latency | 167 ms mean / 346 ms p95 per decision (single CPU process) |

## Deliverables
- `outputs/report.html` — full report with figures (architecture, training curves, prediction error, uncertainty,
  correct/incorrect prediction evidence, trials, ablation, failure analysis, limitations, hardware path).
- `outputs/demo_dashboard.mp4` (combined-condition scene, 3/3 sorted) and `outputs/demo_surprise.mp4` (cube pushed
  away mid-grasp, surprise → replan, 3/3 sorted).
- `results/eval_trials.csv`, `results/ablation.csv`, `results/summary.json`, `results/eval_raw.json`, `results/freeze.json`,
  `results/world_model_eval.json`, `results/prediction_evidence*.json`, `logs/<run>/episode_*.jsonl`.
- `README.md`, `DECISIONS.md`, `PROGRESS.md`, `PITCH_NOTES.md`, `scripts/launch_all.py` / `.bat`.

## Honest caveats
- Simulation only; no LeRobot leader/follower hardware was used.
- The world-model planner does not beat a hand-written scripted controller on these scenes; it beats the
  prediction-disabled baseline required by the brief by a wide margin.
- Planner fixes were made on 14 validation scenes (6/14 → 13/14); test performance (20/25) is lower than validation, as expected.
- Object-centric training took 15.4 min (round 1); round 0 took ~30 min, over the 20-minute target.
- Evaluation episodes ran 10 in parallel, so latencies in the tables (~500–750 ms) are higher than single-process latency.
