# V.I.S.O.R. — one page for judges

**What it is.** A low-cost SO-101 arm sorts three coloured cubes into three bins. It plans with a learned **world
model**: every 0.4 s it imagines about 80 candidate action sequences, predicts what each would do to the cubes, and
executes the best one. A few of these candidates are suggestions from a scripted controller. They get a small fixed
bonus in the score, and the model can still outvote them. With the predictions switched off (the ablation: a random pick
among the same candidates), no scene was completed.

## What to watch during a trial
1. **Placement.** The operator places the cubes and bins from a printed true-scale sheet (QR code = trial id and seed).
   The app's placement guide checks every object with the camera (cube ±12 mm / 15°, bin ±15 mm) before the start.
2. **The run.** Mission Control -> Judge shows the live camera, the phase, and the plan the model chose. The arm
   replans when the world does not match its prediction ("surprise"), for example after a slipped grasp.
3. **Safety.** A hand entering the table zone puts the arm on hold; it resumes only after 1 s clear **and** the
   operator confirms. Space / the red button / the e-stop stop it at any time. Every stop is logged and counted.
4. **Scoring.** The system scores itself from the overhead camera; the operator confirms or corrects. A correction
   needs a written reason and is shown on the scoreboard as an **override** — nothing is changed silently.

## How the score is computed (`visor/finale/simrun.py: summarize`)
| Block | Trials | Score |
|---|---|---|
| Standard | 25, fixed lighting/surface/base | autonomous sorting = 25 × successes / trials |
| Changed | 25, cycled over layout, lighting, surface, base relocation, combined | generalization = 25 × mean success rate over the five conditions |
| Ablation | 10 pairs, same scene: full model vs. random choice among the same candidates, same step budget | full vs. off successes, McNemar p-value |

A trial succeeds when all 3 cubes are in their matching bins. Latency, collisions (≥10 N or a non-finger link),
holds and e-stops are reported per condition next to the score.

## Rules the team held itself to
- Trial scenes come from fixed seeds (scored real trials 1400000+); they were never used for training or tuning.
- The models used in the trials are **frozen**: a hash of every model file and of the code is checked before every
  trial; training is refused while frozen. The freeze record is in the session folder.
- If the laptop crashes, the interrupted trial is **voided and repeated**; the void is counted on the scoreboard.

## Where the evidence is
- Live: Mission Control -> **Judge** (`-`): scoreboard, every trial's video, final picture and record.
- `results/v5/trials/<session>/`: `session.json`, `journal.jsonl` (every event, time-stamped), `units/*/record.json`.
- `judge_pack/INDEX.html`: report, simulation test results, model and dataset cards, safety evidence.
- `docs/FINALE_RUNBOOK.md`: how the rig was brought up and calibrated; `DECISIONS.md`: every judgement call.
