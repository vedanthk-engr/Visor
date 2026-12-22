# Real-arm evaluation protocol (V.I.S.O.R. v4)

The simulated test has a physical counterpart with the same structure. It runs only after
HARDWARE_TODO §1–§4 pass. Normal speed must be unlocked: 3 consecutive clean slow episodes.

## Camera mode
| situation | protocol |
|---|---|
| Any cameras allowed | `--camera-mode overhead_wrist` for every part |
| Comparison of the two modes | Both modes on the same seeds. Alternate which mode goes first from scene to scene, and lay the scene out again in between |
| Rules require the same single camera for every team | `--camera-mode overhead_only` for every part. Unplug the wrist camera, so that nobody has to take our word for it |

Report the mode with every number. Never mix trials of both modes in one total. If a trial falls back to one camera, it counts
for the mode it was started in, and the fallback is reported.

## Freeze
- Use the frozen models in `checkpoints/frozen/v4/<mode>/` (hashes in `results/v4/freeze.json`). If real
  fine-tuning (`scripts/finetune_v3.py`) is used, freeze its output the same way **before** evaluating, and
  report the variant used.
- No tuning between trials. Calibration runs once before the session. The no-recalibration part is the exception:
  it allows only the automatic wiggle calibration.

## Parts
| part | command | trials | what changes |
|---|---|---|---|
| generalization | `python scripts/eval_real.py --part generalization` | 25: 5 standard, 5 layout, 5 lighting, 5 surface, 3 base relocation, 2 combined | layout from the seed; lighting/surface/base as prompted |
| ablation | `python scripts/eval_real.py --part ablation` | 10 scenes × {full, prediction-disabled} | same scene, same budget, same candidate generator, same perception |
| no-recalibration | `python scripts/eval_real.py --part norecal` | 5 | base moved 2–4 cm; only the wiggle self-calibration |

Seeds: generalization 940100+, ablation 940300+, no-recalibration 940500+. This real-protocol range is never used
for training or tuning. The script prints every object position in table-frame millimetres. The table origin is
the centre of the ArUco board's position during calibration (mark it with tape).

## Rules for each trial
1. Lay out the scene as printed. Check cube positions with a ruler (±3 mm) and bin positions (±5 mm).
2. Step back, press Enter. **Nobody touches the scene until the arm parks.** If anyone does, type `x`: the trial
   is invalid and is re-run with the same seed at the end.
3. Scoring: the script shows the camera's count of sorted cubes. The operator confirms or corrects it, and a cube
   counts only if it rests inside its matching bin. Both numbers are logged.
4. E-stop (space in Mission Control or the power switch) counts as a failure for that trial. Log the reason in
   the notes.

## Metrics to report (same as sim)
Cube accuracy, full success, completion time, retries, safety holds / e-stops, surprises, stalls, planning latency
(mean / p95). Paired ablation: sign test over the 10 scene pairs, plus a bootstrap CI on the cube-accuracy
difference. Report the real numbers **next to** the sim and Mock numbers. Never merge them.

## Rehearsal on Mock
`--backend mock` runs the same script with simulated operator steps. It was used to check that the protocol runs
end to end. These numbers are Mock numbers, not real ones.
