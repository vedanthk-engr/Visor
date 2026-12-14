# VISOR — final summary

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
