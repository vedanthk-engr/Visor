# Stage 9 — fine-tuning the world model

**Result: no candidate was taken over. v5 uses the v4 world model (6806a361).**

## What was tried
Six ways to fine-tune, one change each (`scripts/finetune_v5.py`), judged on whether the arm sorts more scenes, not on prediction error.
144 validation scenes per mode: 60 finale-type, 24 disturbed, 30 close-look, 30 harder close-look. Rule fixed beforehand: more scenes sorted,
no category more than one scene worse, then a second win on fresh scenes.

| Candidate | Two cameras | One camera | Prediction error after 0.8 s (two / one) | Picks the best option (two / one) |
|---|---|---|---|---|
| **in use** | **139** | **138** | 17.3 / 11.8 mm | 78 / 82 % |
| low_lr | 133 | 133 | 14.1 / 10.1 | 85 / 85 |
| decision (extra weight on close decisions) | 134 | 131 | 14.1 / 10.2 | 85 / 85 |
| ranking (order of options as a loss) | 135 | 135 | 14.4 / 10.4 | 85 / 87 |
| refresh (one member replaced) | 136 | 133 | 16.2 / 11.2 | 80 / 85 |
| per_mode (one model per camera mode) | 134 | 132 | 14.2 / 10.3 | 84 / 85 |
| shared_drop (wrist inputs, dropped at random) | 131 | 128 | 13.5 / 9.9 | 85 / 87 |

No scene was lost to a technical error. Table: `results/v5/finetune.csv`.

## What it means
- All twelve candidates predict better and sort fewer scenes. v4 saw the same. Held-out prediction error is not a good guide for this choice.
- The losses are in disturbed and difficult scenes; on the 60 finale-type scenes every model sorts 59 or 60.
- **Caution:** the planner's weights and limits were tuned over several versions with the model in use, on scenes of the same kind. That
  favours it. A single difference of 3 to 5 scenes is within chance; twelve out of twelve in the same direction is not a coincidence,
  but it may say as much about the tuning as about the models. A fair rematch would retune the planner for each candidate. Not done.

## Other targets
- **Harder close-look scenes:** 28 of 30 in both modes, for the planner and for the scripted rules. They do not show an advantage of the wrist camera.
  The scenes were written before any result was seen and were not changed afterwards.
- **Disturbances at least as good as the scripted controller:** decided by the one-time test, see `stage_12.md`.
