# v4 test: planning latency per condition (derived)

DERIVED from results/v4/eval_raw.json (per-decision latency_ms in each episode history). The v4 test ran in a 10-worker pool: these are pool times, not single-process planning latency (v4 single-process: 42/43 ms mean, results/v4/perf/MODES.md).

| Suite | System | Condition | Mean | p95 | Max | Decisions |
|---|---|---|---|---|---|---|
| ablation | overhead_only | all | 163.3 ms | 201.1 ms | 259.0 ms | 301 |
| ablation | overhead_only | base_relocation | 166.0 ms | 191.9 ms | 219.6 ms | 40 |
| ablation | overhead_only | combined | 157.6 ms | 194.1 ms | 216.0 ms | 58 |
| ablation | overhead_only | layout | 168.1 ms | 201.6 ms | 259.0 ms | 64 |
| ablation | overhead_only | lighting | 163.3 ms | 202.2 ms | 236.8 ms | 49 |
| ablation | overhead_only | standard | 160.9 ms | 191.1 ms | 250.4 ms | 51 |
| ablation | overhead_only | surface | 164.3 ms | 204.2 ms | 218.4 ms | 39 |
| ablation | overhead_wrist | all | 162.6 ms | 202.6 ms | 327.6 ms | 295 |
| ablation | overhead_wrist | base_relocation | 160.1 ms | 202.1 ms | 215.7 ms | 23 |
| ablation | overhead_wrist | combined | 166.6 ms | 203.6 ms | 232.5 ms | 52 |
| ablation | overhead_wrist | layout | 163.4 ms | 224.2 ms | 327.6 ms | 71 |
| ablation | overhead_wrist | lighting | 158.7 ms | 196.3 ms | 218.4 ms | 61 |
| ablation | overhead_wrist | standard | 163.2 ms | 189.7 ms | 218.0 ms | 63 |
| ablation | overhead_wrist | surface | 163.0 ms | 216.5 ms | 228.7 ms | 25 |
| disturbance | overhead_only | all | 138.0 ms | 213.4 ms | 840.3 ms | 1027 |
| disturbance | overhead_only | standard | 138.0 ms | 213.4 ms | 840.3 ms | 1027 |
| disturbance | overhead_wrist | all | 139.8 ms | 207.3 ms | 760.0 ms | 989 |
| disturbance | overhead_wrist | standard | 139.8 ms | 207.3 ms | 760.0 ms | 989 |
| fallback | overhead_wrist | all | 169.5 ms | 229.1 ms | 307.4 ms | 131 |
| fallback | overhead_wrist | standard | 169.5 ms | 229.1 ms | 307.4 ms | 131 |
| gen | overhead_only | all | 172.3 ms | 225.1 ms | 401.8 ms | 761 |
| gen | overhead_only | base_relocation | 166.6 ms | 209.8 ms | 244.2 ms | 76 |
| gen | overhead_only | combined | 169.7 ms | 214.0 ms | 247.9 ms | 59 |
| gen | overhead_only | layout | 169.0 ms | 220.0 ms | 258.4 ms | 145 |
| gen | overhead_only | lighting | 166.8 ms | 206.5 ms | 251.4 ms | 171 |
| gen | overhead_only | standard | 180.7 ms | 255.3 ms | 401.8 ms | 156 |
| gen | overhead_only | surface | 176.8 ms | 233.8 ms | 272.9 ms | 154 |
| gen | overhead_wrist | all | 170.8 ms | 216.2 ms | 479.7 ms | 690 |
| gen | overhead_wrist | base_relocation | 163.9 ms | 198.4 ms | 212.0 ms | 79 |
| gen | overhead_wrist | combined | 170.5 ms | 206.2 ms | 273.6 ms | 57 |
| gen | overhead_wrist | layout | 169.7 ms | 215.4 ms | 394.1 ms | 145 |
| gen | overhead_wrist | lighting | 165.3 ms | 205.9 ms | 243.9 ms | 133 |
| gen | overhead_wrist | standard | 175.1 ms | 213.2 ms | 479.7 ms | 132 |
| gen | overhead_wrist | surface | 177.0 ms | 248.6 ms | 327.4 ms | 144 |
| gen | v3 | all | 115.8 ms | 154.1 ms | 369.8 ms | 787 |
| gen | v3 | base_relocation | 93.7 ms | 119.9 ms | 132.4 ms | 104 |
| gen | v3 | combined | 90.2 ms | 111.9 ms | 134.2 ms | 57 |
| gen | v3 | layout | 130.1 ms | 170.7 ms | 369.8 ms | 160 |
| gen | v3 | lighting | 113.7 ms | 140.5 ms | 154.7 ms | 160 |
| gen | v3 | standard | 131.1 ms | 174.9 ms | 275.2 ms | 154 |
| gen | v3 | surface | 112.3 ms | 135.3 ms | 162.9 ms | 152 |
| mock | overhead_only | all | 310.4 ms | 920.6 ms | 2342.2 ms | 275 |
| mock | overhead_only | standard | 310.4 ms | 920.6 ms | 2342.2 ms | 275 |
| mock | overhead_wrist | all | 696.4 ms | 860.5 ms | 55225.1 ms | 277 |
| mock | overhead_wrist | standard | 696.4 ms | 860.5 ms | 55225.1 ms | 277 |
| norecal | overhead_only | all | 171.1 ms | 253.3 ms | 306.2 ms | 144 |
| norecal | overhead_only | base_relocation | 171.1 ms | 253.3 ms | 306.2 ms | 144 |
| norecal | overhead_wrist | all | 165.1 ms | 208.2 ms | 259.4 ms | 138 |
| norecal | overhead_wrist | base_relocation | 165.1 ms | 208.2 ms | 259.4 ms | 138 |
| wrist_critical | overhead_only | all | 120.6 ms | 145.4 ms | 285.1 ms | 645 |
| wrist_critical | overhead_only | standard | 120.6 ms | 145.4 ms | 285.1 ms | 645 |
| wrist_critical | overhead_wrist | all | 125.8 ms | 149.5 ms | 174.0 ms | 697 |
| wrist_critical | overhead_wrist | standard | 125.8 ms | 149.5 ms | 174.0 ms | 697 |
