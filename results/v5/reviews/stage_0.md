# Stage 0 — Safeguard, push, seed registry, baseline

## Done
- Committed the untracked v4 files (`assets/overhead_mount/`, `scripts/make_overhead_mount.py`, `scripts/demo_overhead_mount.py`)
  and the 12 extra rows in `results/v4/val/log.csv` (genuine r1f validation runs from 2026-12-21 that were never committed).
- Tagged `v4-final`, pushed `v4` and the tag to `origin`, created branch `v5`. Removed the `.v3_final` worktree.
- `tests/test_v4_regression.py` + `tests/v4_reference/`: 10 validation scenes x 2 camera modes, frozen v4 config and packs,
  chosen candidates + SHA-256 of every executed action + outcomes. Recorded on the v4-final tree; a second recording was identical.
- `visor/seeds.py` + `results/seed_registry.json`: every range with kind/purpose/used; `checkout()` refuses reuse and use
  before the freeze record; `guard_validation()` refuses any test seed. 4 unit tests.
- `config.yaml` now points to v5 folders; `config_v4.yaml` is the frozen v4 config; `launch_v4` runs it through `VISOR_CONFIG`.
  `checkpoints/v5/<mode>/` start as exact copies of the frozen v4 packs.
- `visor/finale/protocol.py` (ps_official / ps_mixed / no_recal), `visor/finale/simrun.py` (PS aggregation, ablation pairs,
  McNemar), `visor/finale/taxonomy.py` (safety taxonomy), `scripts/validate_v5.py` (v5 validation driver).
- Baseline: `results/v5/baseline.json` (v4 frozen, both modes, official + mixed, full and scripted).

## Baseline (v5 validation, seed base 1050000)
| Mode | Standard 25 | Changed 25 | Mixed 25 | Ablation full vs off | Contact steps std / changed |
|---|---|---|---|---|---|
| overhead_wrist | 24 | 25 | 25 | 10 vs 0 (p=0.002) | 16 / 11 |
| overhead_only | 25 | 25 | 25 | 10 vs 0 (p=0.002) | 37 / 79 |
| scripted (ow / oo) | 25 / 25 | 25 / 25 | 25 / 25 | | 15 / 15, 2 / 87 |

## Critique -> improvement pass
- The validation set saturates (25/25 nearly everywhere): it cannot separate candidates on success. Selection in Stage 9 must
  add the harder wrist-critical suite and disturbance validation, and break ties on contact, time and latency (as the prompt says).
- Latency measured inside 10 parallel workers is 4-5x the single-process number (~190 ms vs 42 ms in v4's MODES.md).
  **Improvement applied:** `validate_v5` labels it as pool latency; PS tables will take latency from a single-process pass
  over the same (deterministic) scenes (Stage 1).
- Contact force: raw simulated contact forces (6-215 N) and servo loads (saturated at every contact) do not separate
  brushes from impacts by themselves. **Improvement applied:** the taxonomy uses a physical 10 N line plus "non-finger link
  touched" (see `visor/finale/taxonomy.py`), and tables keep total contact steps for comparison with v4.
