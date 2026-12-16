# Round 5: failures

Source: `results/v3/val/r4_oc96_r1h.json` (model 37caa3d1d528d12b)

**Hypothesis:** 700 on-policy episodes and replaying the previous model's surprises three times as often improve the model where the planner really goes.

**Change:** Retrained on rounds 0+1 with surprise replay. Predictions improve slightly (9.3 vs 9.5 mm) but not the sorting, so it was not adopted.

**Kept:** no, reverted

Listed: every run that failed, touched a collision, or took more than 60 s.

| set | seed | condition | cubes | time s | category | log |
|---|---|---|---|---|---|---|
| dist | 961100 | knock_carry | 3/3 | 62 | collision | `logs/20261215_225140_v3val_r4_oc96_r1h/episode_78.jsonl` |
| dist | 963200 | cube_on_rim | 0/3 | 57 | stall/loop | `logs/20261215_225140_v3val_r4_oc96_r1h/episode_85.jsonl` |
| dist | 965000 | wrong_bin | 0/3 | 57 | stall/loop | `logs/20261215_225140_v3val_r4_oc96_r1h/episode_89.jsonl` |
| dist | 965100 | wrong_bin | 1/3 | 55 | stall/loop | `logs/20261215_225140_v3val_r4_oc96_r1h/episode_90.jsonl` |

## Categories

- stall/loop: 3
- collision: 1
