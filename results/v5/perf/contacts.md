# Contacts on validation (v5 Stage 3)

One count = one control step (50 ms) in which an arm part touched something it should not (any non-finger link, or a finger on a bin wall). Collision = >= 10 N or a non-finger link (taxonomy).

## s2_on_overhead_only (overhead_only, 85 episodes)

| Contact (arm part - object) | Steps | Of them collisions | Episodes | Median force |
|---|---|---|---|---|
| finger-bin | 104 | 96 | 9 | 27.9 N |

| Condition | finger-bin |
|---|---|
| base_relocation | 16 |
| combined | 11 |
| layout | 4 |
| lighting | 7 |
| standard | 46 |
| surface | 20 |

`results/v5/val/s2_on_overhead_wrist.json`: no contact_kind recorded (run older than Stage 3)
## s3c_base_overhead_only (overhead_only, 45 episodes)

| Contact (arm part - object) | Steps | Of them collisions | Episodes | Median force |
|---|---|---|---|---|
| finger-bin | 312 | 288 | 27 | 27.9 N |

| Condition | finger-bin |
|---|---|
| base_relocation | 48 |
| combined | 33 |
| layout | 12 |
| lighting | 21 |
| standard | 138 |
| surface | 60 |

## s3c_base_overhead_wrist (overhead_wrist, 45 episodes)

| Contact (arm part - object) | Steps | Of them collisions | Episodes | Median force |
|---|---|---|---|---|
| finger-bin | 129 | 117 | 21 | 31.7 N |

| Condition | finger-bin |
|---|---|
| combined | 9 |
| layout | 39 |
| lighting | 18 |
| standard | 12 |
| surface | 51 |
