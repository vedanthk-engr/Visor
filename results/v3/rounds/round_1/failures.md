# Round 1: failures

Source: `results/v3/val/f512r0_early_w0.5.json` (model f8a225251cc7f3ac)

**Hypothesis:** The arm stops between chunks and misses moving cubes; the expert's proposal needs a prior to beat noise in the scores.

**Change:** Early look (decide during the last 100 ms of the running chunk) and an expert prior of 0.5. Flat 512 model, round 0 data.

**Kept:** yes

Listed: every run that failed, touched a collision, or took more than 60 s.

| set | seed | condition | cubes | time s | category | log |
|---|---|---|---|---|---|---|
| dist | 961200 | knock_carry | 2/3 | 71 | collision | `logs/20261215_212727_v3val_f512r0_early_w0.5/episode_153.jsonl` |
| dist | 962200 | bin_moved | 2/3 | 79 | collision | `logs/20261215_212727_v3val_f512r0_early_w0.5/episode_156.jsonl` |
| dist | 963000 | cube_on_rim | 3/3 | 63 | collision | `logs/20261215_212727_v3val_f512r0_early_w0.5/episode_157.jsonl` |
| dist | 965100 | wrong_bin | 1/3 | 77 | collision | `logs/20261215_212727_v3val_f512r0_early_w0.5/episode_164.jsonl` |
| dist | 965200 | wrong_bin | 1/3 | 59 | collision | `logs/20261215_212727_v3val_f512r0_early_w0.5/episode_165.jsonl` |
| val60 | 991010 | layout | 3/3 | 65 | stall/loop | `logs/20261215_212727_v3val_f512r0_early_w0.5/episode_11.jsonl` |
| val60 | 991060 | layout | 3/3 | 73 | collision | `logs/20261215_212727_v3val_f512r0_early_w0.5/episode_16.jsonl` |

## Categories

- collision: 6
- stall/loop: 1
