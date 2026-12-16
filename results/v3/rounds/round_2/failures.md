# Round 2: failures

Source: `results/v3/val/r2fix_flat512_r0.json` (model f8a225251cc7f3ac)

**Hypothesis:** The four failed disturbance scenes have mechanical causes: a wall clamped together with the cube, cubes seen 8-13 cm up in the air, and grasps with a finger inside a wall.

**Change:** True morphological opening in cube detection, un-jam reflex in every mode, corner grasps, hysteresis on the grasp side.

**Kept:** yes

Listed: every run that failed, touched a collision, or took more than 60 s.

| set | seed | condition | cubes | time s | category | log |
|---|---|---|---|---|---|---|
| dist | 965100 | wrong_bin | 2/3 | 65 | collision | `logs/20261215_222003_v3val_r2fix_flat512_r0/episode_90.jsonl` |
| val60 | 991060 | layout | 2/3 | 75 | stall/loop | `logs/20261215_222003_v3val_r2fix_flat512_r0/episode_16.jsonl` |
| val60 | 994060 | base_relocation | 2/3 | 35 | collision | `logs/20261215_222003_v3val_r2fix_flat512_r0/episode_46.jsonl` |

## Categories

- collision: 2
- stall/loop: 1
