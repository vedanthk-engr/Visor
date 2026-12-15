# Round 4: failures

Source: `results/v3/val/r4_oc96_r0.json` (model 6806a3612796ecbb)

**Hypothesis:** The planner hovers for ever over a hard cube: the model rightly predicts contact for the only grasps left, and nothing makes it try another cube.

**Change:** A stalled cube is put aside for 15 decisions; when every cube left has stalled, predicted contact costs 20 % of normal.

**Kept:** yes

Listed: every run that failed, touched a collision, or took more than 60 s.

| set | seed | condition | cubes | time s | category | log |
|---|---|---|---|---|---|---|
| dist | 965000 | wrong_bin | 2/3 | 65 | stall/loop | `logs/20261215_222818_v3val_r4_oc96_r0/episode_89.jsonl` |

## Categories

- stall/loop: 1
