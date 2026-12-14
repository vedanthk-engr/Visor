# Round 0 — failures

source: `results/v2/val_r0_sim.json`

**Hypothesis:** baseline: world model trained on expert data only (round 0)

| seed | condition | cubes | time s | category | log |
|---|---|---|---|---|---|
| 850200 | standard | 2/3 | 63 | collision | `logs/20261214_165642_val_r0_sim/episode_2.jsonl` |
| 850300 | standard | 2/3 | 61 | stall/loop | `logs/20261214_165642_val_r0_sim/episode_3.jsonl` |
| 850500 | layout | 2/3 | 65 | stall/loop | `logs/20261214_165642_val_r0_sim/episode_5.jsonl` |
| 850600 | lighting | 2/3 | 67 | stall/loop | `logs/20261214_165642_val_r0_sim/episode_6.jsonl` |
| 851300 | combined | 1/3 | 71 | stall/loop | `logs/20261214_165642_val_r0_sim/episode_13.jsonl` |

## Categories

- stall/loop: 4
- collision: 1