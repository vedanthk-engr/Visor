# Stage 5 — Real data -> quick fine-tune -> freeze (rehearsed on Mock)

No real arm exists yet, so the whole chain ran on the Mock backend (MockWorld with hidden gaps). Real numbers must
come from the rig on 28 December; nothing here is presented as real-arm evidence.

## Built
- `scripts/collect_real.py` path (30 episodes per mode, slow profile, guard on), `scripts/quick_finetune_real.py`
  (fine-tune from the frozen sim weights, AdamW 3e-4, real:sim windows 1:1; residual MLP as comparison), split by
  episode 16/7/7 (train/val/test), decision = better on real validation AND not worse in a closed-loop check on
  8 practice seeds (1350000+), `scripts/freeze_real.py` (freeze record + active pointer), FreezeGuard before every
  trial, training refused while a freeze is active.

## Results (Mock, `results/v5/real/finetune_mock_20261222_1542_*.json`)
| mode | +16 cube err base -> ft (test) | closed loop base / candidate | decision |
|---|---|---|---|
| overhead_only | 27.3 -> 13.4 mm | 8/8, 0 contacts / 8/8, **21 contacts** | ROLLBACK |
| overhead_wrist | 28.4 -> 12.6 mm | 8/8, 0 / 8/8, 0 | accepted |

- Collection: 30/30 episodes sorted per mode, ~7 min per mode; fine-tune ~3 min per mode on CPU.
- Freeze -> trial with the fine-tuned wrist model -> refusal to train while frozen -> release: all verified.

## Critique -> improvement pass
1. First run accepted overhead_only although its closed loop had 21 contacts vs 0: the criterion looked only at
   success and cubes. **Fixed:** contacts may rise by at most max(5, 25 %); rerun rolled overhead_only back.
2. The residual model is evaluated but cannot be loaded by the planner; only fine-tunes can be accepted (DECISIONS).
3. Mock force baseline was measured before the arm settled (thresholds 1.1-1.7). **Fixed:** settle wait in calibrate.
4. The Mock trial session `stage5_mock_active_freeze` has TS02 0/3; root cause was the zone carry-over bug fixed in
   Stage 6 (base wiggle under a false hold). Kept as found, not re-scored.
