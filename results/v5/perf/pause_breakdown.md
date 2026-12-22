# Pause between chunks: where the time goes

Measured on 2026-12-22 with nothing else running (`scripts/pause_profile.py`, validation seeds 1050500+, 6 episodes per mode in sim, 4 on Mock; raw data `quiet_{sim,mock}_{off,on}.json`). "Off" = the Stage 2 keys `pipeline_fresh`, `early_look_hw`, `surprise_fresh_once` switched off.

A pause is the time from the end of one 0.4 s chunk to the first command of the next one. "Without camera" leaves out rendering the picture (MuJoCo, 22 ms overhead, 31 ms with the wrist view). On the real arm a grab thread already holds the newest picture, so that number is the better estimate for hardware. It has not been measured on hardware.

| p50 / p95, ms | keys | pause | without camera |
|---|---|---|---|
| sim, overhead_wrist | off | 0 / 87.7 | 0 / 62.7 |
| sim, overhead_wrist | on | 0 / 89.8 | 0 / 62.9 |
| sim, overhead_only | off | 0 / 71.6 | 0 / 51.3 |
| sim, overhead_only | on | 0 / 70.1 | 0 / 50.6 |
| Mock, overhead_wrist | off | 54.2 / 91.9 | 23.1 / 61.8 |
| Mock, overhead_wrist | on | 0 / 97.7 | 0 / 65.2 |
| Mock, overhead_only | off | 40.4 / 92.3 | 16.4 / 61.5 |
| Mock, overhead_only | on | 0 / 71.6 | 0 / 50.9 |

**Target: p95 <= 50 ms in both modes. Missed.** `overhead_only` is at 51 ms without the camera; `overhead_wrist` is at 63-65 ms.

What helped is the early look on the hardware path: about 80 % of the chunk changes on Mock now have no pause at all (median 54 and 40 ms -> 0). The p95 is set by the other 20 %.

| Kind of hand-off | share | pause without camera, p95 |
|---|---|---|
| early look (the last 100 ms of the chunk still run) | 78-84 % | 0-11 ms |
| fresh look needed (after grasp, release, surprise) and the plan has to be made again | the rest | 72-82 ms (Mock, keys off) |

In those cases perception (about 12-28 ms) and a full plan (about 39 ms) run one after the other, and the arm must be still because the gripper has just closed or opened. Going below 50 ms there needs a faster world-model pass (fewer candidates, which costs quality) or a GPU.
