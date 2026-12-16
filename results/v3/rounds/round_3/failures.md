# Round 3: failures

Source: `results/v3/val/r2fix_oc96_r0.json` (model 6806a3612796ecbb)

**Hypothesis:** On the same data the object-centric model predicts cubes better (9.5 vs 11.3 mm at +16) and drops and collisions better, so it should choose better.

**Change:** Object-centric model (width 96, 2 layers), same round 0 data.

**Kept:** yes

Listed: every run that failed, touched a collision, or took more than 60 s.

| set | seed | condition | cubes | time s | category | log |
|---|---|---|---|---|---|---|
| dist | 965200 | wrong_bin | 0/3 | 77 | collision | `logs/20261215_222202_v3val_r2fix_oc96_r0/episode_91.jsonl` |

## Categories

- collision: 1
