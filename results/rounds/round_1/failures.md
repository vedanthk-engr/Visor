# Round 1 — failures

source: `results/v2/val_r1_none_sim.json`

**Hypothesis:** planner loops (reach/perturb) come from states the expert data never shows: add 120 on-policy DAgger episodes (r1) and retrain

**Fix:** retrained ensemble on expert + on-policy r1 data

| seed | condition | cubes | time s | category | log |
|---|---|---|---|---|---|
| 850200 | standard | 1/3 | 67 | stall/loop | `logs/20261214_193204_val_r1_none_sim/episode_2.jsonl` |
| 850300 | standard | 2/3 | 61 | collision | `logs/20261214_193204_val_r1_none_sim/episode_3.jsonl` |
| 850400 | layout | 2/3 | 67 | stall/loop | `logs/20261214_193204_val_r1_none_sim/episode_4.jsonl` |
| 850500 | layout | 0/3 | 61 | stall/loop | `logs/20261214_193204_val_r1_none_sim/episode_5.jsonl` |
| 850600 | lighting | 2/3 | 65 | stall/loop | `logs/20261214_193204_val_r1_none_sim/episode_6.jsonl` |
| 850700 | lighting | 2/3 | 71 | collision | `logs/20261214_193204_val_r1_none_sim/episode_7.jsonl` |
| 850900 | surface | 2/3 | 57 | stall/loop | `logs/20261214_193204_val_r1_none_sim/episode_9.jsonl` |
| 851000 | base_relocation | 2/3 | 65 | collision | `logs/20261214_193204_val_r1_none_sim/episode_10.jsonl` |
| 851100 | base_relocation | 1/3 | 57 | stall/loop | `logs/20261214_193204_val_r1_none_sim/episode_11.jsonl` |
| 851200 | combined | 1/3 | 73 | stall/loop | `logs/20261214_193204_val_r1_none_sim/episode_12.jsonl` |
| 851300 | combined | 1/3 | 63 | stall/loop | `logs/20261214_193204_val_r1_none_sim/episode_13.jsonl` |

## Categories

- stall/loop: 8
- collision: 3