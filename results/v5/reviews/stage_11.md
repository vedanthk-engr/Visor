# Stage 11 — Hardware bring-up kit refresh

## Built
- `scripts/preflight.py` / `visor/hw/preflight.py`: cameras (picture, blank/black, exposure drift, wrist present and not
  the same device), camera moved (phase correlation vs a stored reference, > 3 px fails), servos (answering, temperature
  warn 50 / fail 60 C, voltage +-12 %, load at rest), calibration (files, age warn 12 h / fail 36 h), models (pack,
  manifest mode, freeze), safety (stop devices, zone, force state), disk. Each red/amber line has a fix-it hint.
  Exit code 0 READY / 1 warnings / 2 not ready; `--json`; writes `results/v5/preflight/latest.json`.
- Bring-up wizard (`visor/hw/wizard.py`, Mission Control -> Hardware): 11 steps (servos, directions, cameras,
  intrinsics, table, base, joints, wrist, colours, force, preflight) with the exact real command, a "moves the arm"
  badge, Run on Mock, Next/Skip. New joint-direction check (`hw_calibrate.py directions`): 5 deg nudge per joint,
  measured 4.75-4.92 deg on Mock.
- `docs/FINALE_RUNBOOK.md`: day plan, packing list, bring-up order, data/fine-tune/freeze, scored trials, physical
  safety, failure playbook (14 symptoms). `docs/JUDGE_GUIDE.md`: one page for judges.

## Acceptance
- Preflight catches every injected fault (`tests/test_preflight.py`, 6 passed): camera unplugged, wrist unplugged,
  stale calibration, wrong checkpoint (other mode's pack), hot servo (66 C) — each red at the expected check and no
  other red besides the expected camera-moved side effect.
- Wizard steps run on Mock (directions PASS, servos/cameras/force/preflight ok; calibration steps through
  `hw_calibrate.py all`).

## Critique -> improvement pass
1. Mock preflight showed a black overhead picture (no scene loaded) -> lays out a practice scene first.
2. Mock calibration had gone stale (40 h) and failed preflight, as designed -> recalibrated.
3. The force calibration measured loads before the arm had settled -> settle wait; and the closed-loop result led to
   turning the supervisor off by default (runbook says how and when to turn it on).
4. Open: real-camera specifics (exposure drift thresholds, USB bandwidth) are untested without hardware; the
   playbook lists the manual fixes.
