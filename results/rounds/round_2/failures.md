# Round 2 — failures

source: `results/v2/val_r0_ACE_sim.json`

**Hypothesis:** failures are reach/perturb loops and false-alarm slowdowns, not model error: break loops (stall detector penalising every recurring kind/cube, rate-limited forced look) and use per-phase conformal surprise thresholds

**Fix:** r0 model + upgrades A (touch), C (stall, refined), E (conformal) on

| seed | condition | cubes | time s | category | log |
|---|---|---|---|---|---|
| 850500 | layout | 2/3 | 67 | stall/loop | `logs/20261214_194700_val_r0_ACE_sim/episode_5.jsonl` |
| 850600 | lighting | 2/3 | 46 | collision | `logs/20261214_194700_val_r0_ACE_sim/episode_6.jsonl` |

## Categories

- stall/loop: 1
- collision: 1