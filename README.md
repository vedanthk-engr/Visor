# V.I.S.O.R. — world-model-based robotic sorting (simulation prototype)

An SO-ARM100 arm in MuJoCo sorts red, green and blue cubes into the matching bins. It does this by
**imagining the consequences of candidate actions with a learned, action-conditioned world model** and executing the
best one, re-planning every 0.4 s. CodeRed26 · Track 4 · PS-1.

> One-liner: *VISOR looks, imagines what each possible move would do, picks the move whose imagined future sorts
> the most cubes safely, and replans when reality surprises it.*

## Quick start

```bash
python -m venv .venv && .venv\Scripts\activate          # (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python scripts/launch_all.py                            # opens outputs/report.html + the live viewer
python scripts/launch_all.py --rebuild                  # reruns everything: data -> training -> eval -> report (~2-3 h on CPU)
```
Windows: double-click `scripts\launch_all.bat`. macOS viewer: `mjpython scripts/run_demo.py --viewer`.

Individual stages:

| step | command | output |
|---|---|---|
| render randomized scenes | `python scripts/render_scenes.py` | `outputs/scenes/` |
| expert demonstrations | `python scripts/collect_data.py` | `data/episodes/` (300 episodes) |
| train both world models | `python -u scripts/train.py` | `checkpoints/`, `results/world_model_eval.json`, plots |
| on-policy (DAgger-style) round | `python -u scripts/collect_onpolicy.py --n 120` then `train.py` again | `data/episodes_onpolicy/` |
| surprise threshold | `python scripts/calibrate_surprise.py` | `results/surprise_threshold.json` |
| validation (tuning) runs | `python scripts/evaluate.py --val` | `results/val_run_*.json` |
| **frozen test evaluation** | `python scripts/evaluate.py` | `results/eval_trials.csv`, `ablation.csv`, `summary.json` |
| prediction evidence | `python scripts/prediction_evidence.py` | `results/plots/prediction_evidence_*.png` |
| demo videos | `python scripts/run_demo.py --condition combined` / `--perturb --out outputs/demo_surprise.mp4` | `outputs/*.mp4` |
| report | `python scripts/make_report.py` | `outputs/report.html` |

All settings live in `config.yaml`.

## How it works

1. **Perception (no ground truth).** A noisy overhead RGB-D camera (depth σ 1.5 mm) is back-projected; colour
   (rg-chromaticity) + height masks give cube positions/yaw and bin positions. A held cube is located by forward
   kinematics (the jaw hides it). Cubes hidden under the arm are remembered; if one stays hidden the arm folds away and
   looks again.
2. **Wiggle self-calibration.** After a base relocation the arm moves its wrist marker through 6 poses; a 2-D Kabsch
   fit between commanded (base frame) and observed (camera frame) positions gives the base pose (median 0.8 mm / 0.06°).
3. **Candidates.** ~48 phase-relevant 16-step joint-space action chunks (reach / descend / grasp / lift / carry /
   place / release / look, with random offsets and yaw flips) + 2 CEM refinement rounds (≈80 imagined futures per decision).
4. **World model.** An ensemble of 5 object-centric transformers (robot, action, 3 cube and 3 bin tokens; cube tokens
   are colour-agnostic) predicts the state after 8 and 16 steps (cube positions, held, in-correct-bin flags) and four
   event probabilities (grasp, place, collision, drop). Trained on 300 scripted demonstrations (18 % injected failures,
   15 % exploration) plus 120 episodes of the planner's own experience; split by episode. A flat MLP was trained as the
   comparison architecture.
5. **Scorer.** `10·Δprogress + P(grasp) + 1.5·P(place) − 3·P(collision) − 2·P(drop) − 20·ensemble-disagreement`, where
   progress rewards cubes predicted inside their matching bin (flag *and* predicted position), held cubes, and
   closeness. The sorting order is not scripted: it emerges from which imagined future scores best.
6. **Execute 8 of 16 steps** through a safety filter (joint & speed limits, fingertip ≥ 5 mm above the table, workspace
   box, e-stop), observe, compare with the model's 8-step prediction (**surprise monitor**: error above the validation
   95th percentile → fresh look, half speed, replan), repeat.
7. **Logs.** One JSONL line per decision (observed state, all candidates with scores, chosen action, prediction, executed
   actions, actual outcome, prediction error, surprise, latency, safety events, checkpoint hash) in `logs/<run>/`.

## Results

See `outputs/report.html` (all numbers are read from `results/`) and `FINAL_SUMMARY.md`.

## Layout

```
config.yaml            all parameters
assets/                MJCF scene + SO-ARM100 (MuJoCo Menagerie, with grasp site / wrist marker added)
visor/sim              scene, randomization (standard/layout/lighting/surface/base_relocation/combined)
visor/control          IK (damped least squares), action-chunk primitives, safety filter
visor/perception       RGB-D state estimator, wiggle calibration
visor/data             scripted expert, data collection, on-policy recorder, dataset/splits
visor/models           flat MLP, object-centric transformer, ensemble
visor/train            training loop
visor/planning         candidates, scorer, MPC agent (surprise monitor, active perception)
visor/eval             world-model metrics, parallel episode runner
visor/viz              dashboard video, imagination overlay / viewer geoms
scripts/               entry points (see table above)
tests/                 grasp, IK corner and calibration tests
```

Docs: `DECISIONS.md` (every judgement call and why), `PROGRESS.md`, `PITCH_NOTES.md`, `FINAL_SUMMARY.md`.

## Honesty notes

- Simulation only; the hackathon asks for a LeRobot leader/follower setup — the hardware path is in the report.
- Test seeds (900000+) were never used for training or tuning; tuning used validation seeds (850000+). The checkpoint
  was frozen (hash in `results/freeze.json`) before the test runs.
- If a number is not in `results/`, it was not measured.
