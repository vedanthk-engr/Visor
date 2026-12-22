# Stage 6 — Judge Mode: scene generator, placement sheets and guide, crash-safe runner

## Built
- `visor/finale/scenegen.py`: protocol trials -> scenes that are reachable, visible from the (measured) camera,
  separated in the picture, and detectable (twin render + the real detector, all errors < 15 mm). Nominal base
  reproduces `sample_scene` exactly (22/22 checked against the sim test generator).
- `visor/finale/sheets.py`: printable true-scale placement sheets (A3/A4 tiles, 15 mm overlap, registration
  crosses, 10 cm ruler, QR per trial, base outline A and moved-base outline B).
- `visor/finale/guide.py`: perception-measured placement check (cube 12 mm / 15 deg, bin 15 mm), swapped/missing
  detection, arrows and "n/6 in place" overlay.
- `visor/finale/runner.py` + `scripts/judge_mode.py`: crash-safe session (atomic JSON + fsync journal), unit states,
  void-on-resume, freeze verify before each trial, mock or human operator (terminal keys or Mission Control),
  H.264 videos, per-unit records and a live scoreboard (`simrun.summarize`, McNemar for ablation pairs).
- Mission Control "Judge" workspace (`-`): scoreboard, per-condition table, ablation chips, current trial with guide
  image, operator questions (placement go/override, zone clear, score confirm/correct with reason), unit grid + detail.

## Tests / evidence
- `tests/test_finale_judge.py` 3 passed (crash at two points + resume, scene equality, 28 misplacement cases).
- Guide: 72/72 synthetic misplacements classified correctly on Mock, ~1.8 s per check.
- Rehearsal (worktree at the committed code, `results/v5/judge_rehearsal.json`): sim ps_official both modes 70/70
  units, standard 25/25, ablation full 10 vs random 0 (p = 0.002). Mock sessions re-run after the fixes below.
- Human-operator session via the app API (`ui_human_test`): go, zone clear, confirm and one score override with a
  reason; screenshots in `docs/images/v5/ui/stage6/`, 0 browser errors.

## Critique -> improvement pass
1. Rehearsal TS02 on Mock failed 0/3: the zone monitor kept the previous scene's background, flagged the newly placed
   cubes as an intrusion and held the arm during the base wiggle (base pose 14 mm / 5.8 deg off). **Fixed:**
   `SafetyGuard.new_scene` re-learns the zone per scene (runner + run_real). Replay 3/3.
2. Informational events (zone re-learned, zone confirmed) inflated hold counts. **Fixed:** `count=False`; per-unit
   guard deltas in each record.
3. `hash()` salting made the mock operator non-deterministic -> `zlib.crc32`.
4. mp4v videos did not play in the browser -> ffmpeg libx264 yuv420p pipe.
5. Rehearsing in the working tree failed the freeze code-hash check while editing (correct behaviour) -> rehearsals
   run from a git worktree at a commit.
6. Closed-loop Mock test of the force supervisor: 20 false holds in 10 episodes even with a LOO-fitted envelope.
   **Changed:** `safety.force.enabled: false` by default; the Stage 4 claim (offline residuals only) is corrected here.

## Update: Mock rehearsals after the false zone holds were fixed (commit 4a96fa8, fresh sessions)

| Session on Mock | Autonomous (25) | Generalization (25) | Ablation, prediction on / off | Units done |
|---|---|---|---|---|
| overhead_only, before | 25 | 19 | 9 / 0 of 10 | 70/70 |
| overhead_only, after | 24 (TS09: 2 of 3 cubes) | 25 | 10 / 0 of 10 | 70/70 |
| overhead_wrist, before | 24 | 19 | 5 / 0 of 5 | 61/70 |
| overhead_wrist, after | 25 | 25 | 10 / 0 of 10 | 70/70 |

The earlier misses came from the exclusion zone reacting to the arm's own shadow, not from the planner (see stage_3.md,
stage_4.md). These are practice seeds on simulated hardware: a rehearsal of the procedure, not a prediction of the score on the
real arm. The sessions are kept in `results/v5/trials/rehearsal_*`; the old ones carry `before_zone_fix` in the name.

## Update: live view during trials

While recording the Judge video, Operate, Twin and Theatre turned out to be empty during trials: `judge_mode.py` never passed its telemetry to
the app. **Fixed** (`visor/finale/liveview.py`): the running trial is shown on every page, and the Judge page shows the live camera with the
reason for the current move. A display error switches the view off and never stops the trial (`tests/test_liveview.py`). `--realtime` slows
Mock and simulation down to the clock for an audience.
