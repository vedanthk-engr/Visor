# BUILD PROMPT — V.I.S.O.R. v5 ("Finale Edition")
## PS compliance · Weak-spot fixes · Real-arm & finale-day tooling · Stand-out features · Fine-tuning

> Put this file in the repo root (`V:\Project\Visor`, branch `v4`) and tell Claude Code (in Antigravity):
> **"Read VISOR_V5_BUILD_PROMPT.md completely and execute it end to end, autonomously, starting with Stage 0.
> Don't stop until Stage 14 is done. If you stop for any reason, continue from PROGRESS.md."**

---

## 0. Your role and how you must work

You are continuing **V.I.S.O.R. (Vision-Informed Sorting via Outcome Reasoning)** for the CodeRed26 grand finale
(Track 4 / XP Robotics PS-01 "World Model Based Robotic Sorting", **28–29 December 2026, BMSIT&M, Bengaluru**).
v1–v4 are complete and honest; v4 (two camera modes, RGB-only perception, wrist branch, Mission Control) is strong in
simulation but **nothing has run on the physical SO-101 yet**. The team assembles the hardware right after this build.

v5 must:
1. **Close every remaining software requirement of the problem statement** (§1.2), especially everything needed on
   the physical arm on finale day.
2. **Fix every v4 weak spot** (§1.3).
3. **Build finale-day tooling** so that, once the arm is assembled, calibration → real data → quick fine-tune →
   freeze → 25 + 25 scored trials + 10 ablation pairs → report is a guided, reliable, one-app workflow.
4. **Add stand-out features** that make judges remember us (§10).
5. **Fine-tune further** — carefully, keeping v4 as the safe fallback.

**Time budget: the whole build must finish within ~36 hours of work.** Respect the priority order in §18. Hardware
readiness beats extra polish. Never leave the repo in a broken state: `launch_v4` must keep working until `launch_v5`
is verified.

I am not going to touch anything — **you must build, test, debug, run and present the result fully autonomously.**

**Operating rules:**

1. **Do not ask me questions.** When something is ambiguous, pick the most reasonable option, write it down in
   `DECISIONS.md` (one line: decision + why), and keep going.
2. **Work in the stages below, in order.** After each stage: run it, check it against that stage's acceptance criteria,
   fix until it passes, then `git commit` with a clear message. If a stage is still failing after ~45 minutes of effort,
   apply that stage's listed fallback, note it in `DECISIONS.md`, and move on. Never stall.
3. **Run everything yourself.** Read errors and tracebacks, fix them, re-run. Do not hand me commands to run.
4. **Be honest.** Never hardcode success, fake metrics, or tune on the test scenes. All numbers in reports must come
   from actual runs. If the world model does not beat the baseline, report that truthfully — the hackathon rewards
   honest ablations.
5. Keep code clean, typed where convenient, with docstrings, and configurable via one `config.yaml`.
6. Keep a running `PROGRESS.md` with a checklist of stages and their status so I can see where you are.
7. At the very end, **launch the live demo window, generate the demo video and HTML report, open the report, and print
   a final summary** (see Stage 14).

**Additional rules for v5:**

8. **Protect v4.** First: commit the untracked `assets/overhead_mount/`, `scripts/make_overhead_mount.py`,
   `scripts/demo_overhead_mount.py` (and decide about `results/v4/val/log.csv`), tag `v4-final`, **push `v4` and the
   tag to `origin`**, then create branch `v5`. Remove the leftover `.v3_final` worktree (`git worktree remove`) and
   note `V:\tmp_ref2.json` in `FINAL_SUMMARY.md` for manual deletion. Never modify `results/v1..v4/`,
   `checkpoints/frozen/v3|v4/`. v5 writes to `results/v5/`, `checkpoints/v5/`, `checkpoints/frozen/v5/`.
9. **Regression guards stay green:** `tests/test_v3_regression.py` and a new `tests/test_v4_regression.py` (v4 frozen
   checkpoints + v4 config, both camera modes, 10 validation seeds, bit-identical decisions recorded from `v4-final`
   before any change) must pass at the end of every stage.
10. **Seeds.** Already used for tests (never reuse): 900000+, 950000+, 970000+, 980000+, 985000+, 995000–996110,
    995200+, 997000+, 999000+. Validation (reuse freely): 850000+, 960000+, 965000+, 990000–990059, plus new
    **1050000+** (60 scenes, mirrors finale protocol). **v5 sim test seeds, used once after the Stage 12 freeze:
    1100000+ (25 standard + 25 changed + 10 ablation pairs), 1150000+ (disturbance), 1200000+ (wrist-critical,
    harder suite).**
11. **Hardware safety is absolute.** Every real command through `RealSafety`; `--real` + typed confirmation; shadow →
    slow → normal; nothing hardware-facing in tests or training; Mock backends for everything. New safety features
    (§7) must have unit tests driven through Mock.
12. **Offline-first.** The finale venue may have no internet. Everything (Python wheels, Node build, fonts, models,
    docs, report assets) must work fully offline on the Windows laptop. No CDN calls at runtime.
13. **Measure, critique, improve.** Evidence in `results/v5/`, screenshots in `docs/images/v5/`, a review per stage in
    `results/v5/reviews/stage_N.md` with one improvement pass driven by it.
14. Windows first (`V:\`, PowerShell, `.bat`), also macOS/Linux. A GPU venv exists (`.venv_gpu`) — use it for training
    when it helps; everything must also run on CPU.

---

## 1. Context

### 1.1 The official problem statement (re-read it at https://www.codered26.xyz/tracks/track-4/problems/ps-1 if online)
Key lines: learned action-conditioned world model whose predictions affect planning/ranking; not a simulator alone,
not an LLM giving instructions, not colour detection with fixed trajectories; order inferred from observation;
planner generates candidates, scores predicted outcomes, executes within bounds, replans; logging (episode records,
action timestamps, predictions, chosen actions, actual outcomes, failures, checkpoint identity); **25 scored
generalization trials** (layouts, lighting, tabletop appearance, base relocation, combined; every scene reachable and
visually solvable); **10 paired ablation scenes** (full vs prediction-disabled, same action budget, report all);
deliverables: **autonomous physical demo**, future-prediction evidence (≥ 2 candidates from the same observation,
correct and incorrect), held-out evaluation (**per-condition** cube accuracy, full success, completion time, retries,
emergency stops, **planning latency**), ablation, **training evidence** (objective, action representation,
normalization, prediction horizon, parameter count, held-out future prediction evaluation); scoring: **autonomous
sorting 25 = full-success fraction across 25 standard-scene trials**, generalization 25 = mean full success across
changed conditions, world-model use 25 (prediction quality 10, traceable effect on action choice 10, honest ablation 5),
engineering & reproducibility 15 (runnable code, data and configs, latency and failure logs), technical explanation 10
(architecture and results, limitations and failure analysis); dataset 60–120 complete episodes with grasp failures and
recovery attempts with explicit outcome labels, split by episode and scene configuration; freeze weights and code
before the scored trials; no leader control / manual assistance / hidden operator during trials; physical safety:
conservative speed and force limits, accessible stop mechanism, clear exclusion zone; optional second camera if all
teams have equivalent access; optional **no-recalibration award** (separate, stricter protocol).
Judges told the team verbally that **no leader arm is needed**.

### 1.2 Remaining PS gaps (software side) — v5 must close all of them
1. **Per-condition planning latency** missing from held-out tables (only overall in `perf/MODES.md`).
2. **Training evidence** in the report lacks objective, action representation and normalization (README has params,
   horizons, held-out errors only).
3. **"Emergency stops" are ambiguous**: v4 tables count 3–10 per condition — these are software safety holds, not
   operator e-stops. Judges will read them literally.
4. **Scoring mirror**: v4's test had 5 standard scenes inside 25; the PS scores autonomous sorting on **25 standard
   scenes** and generalization on the changed conditions. Support both protocols (25 standard + 25 changed, or
   25 mixed) everywhere — sim test, real trial runner, reports.
5. **Real dataset tooling** for 60–120 *real* episodes with outcome labels, failures and recoveries, split by episode/
   scene config — and a fast, safe real fine-tune + freeze path usable at the venue.
6. **Physical safety support**: stop mechanism integration, exclusion-zone monitoring, force limits verified on the
   real servos.
7. **Real-trial execution & evidence**: scene generation with printable/projectable placement, automatic scoring,
   per-trial logs/video, freeze enforcement, report regeneration from real results.

### 1.3 v4 weak spots — fix all
1. **Pause between moves 108–112 ms p95** (v3: 72–81, target ≤ 50 ms).
2. **Fine-tuned world models rejected** (better prediction, fewer sorts) → both modes still use v3's world model.
3. **Wrist mode indistinguishable** from overhead-only (both perfect); disturbances: wrist 22, overhead 23, scripted 24.
4. **Collision veto calibrated (AUROC 0.96–0.97) but off.**
5. **Collisions/contacts high in some cells** (e.g. 17 in 5 standard scenes, overhead_wrist).
6. Fallback switch 0.4–0.8 s after last wrist frame (target 0.5 s).
7. Seed slip in v4 (documented) — prevent structurally (§3).
8. `v4` not pushed; stray files.

---

## 2. Repository additions (v5)

```
visor/finale/            # trial protocol engine, scene generator, scorer, judge mode, preflight, freeze guard
visor/safety/            # exclusion-zone monitor, stop-button bridge, force/torque supervisor
visor/realdata/          # real episode recorder, auto-labeler, dataset cards, splits
visor/explain/           # counterfactual "what-if" engine, scorecards, narration strings
scripts/preflight.py  scripts/finale_run.py  scripts/realdata_collect.py  scripts/quick_finetune_real.py
scripts/freeze_real.py  scripts/make_report_v5.py  scripts/make_scorecards.py  scripts/bundle_offline.py
scripts/launch_v5.py (+ .bat/.sh)
docs/FINALE_RUNBOOK.md  docs/JUDGE_GUIDE.md  docs/DATASET_CARD.md  docs/MODEL_CARD.md  docs/ARCHITECTURE_V5.md
tests/test_v4_regression.py  tests/test_seed_registry.py  tests/test_finale_*.py  tests/test_safety_*.py
```

---

## 3. Stage 0 — Safeguard, push, seed registry, baseline

1. Rule 8 actions (commit untracked, tag `v4-final`, push `v4` + tag, branch `v5`, worktree cleanup).
2. Record v4 regression references; add `tests/test_v4_regression.py`; confirm v3 and v4 guards pass.
3. **Seed registry** (`visor/seeds.py` + `results/seed_registry.json`): every test seed range is registered with its
   purpose and "used" flag; any script that evaluates on a test range must check out the range through the registry
   (refuses reuse, refuses use before a freeze record exists). Unit test it. This prevents v4's seed slip.
4. Baseline: v4 frozen, both modes, on the new 60-scene validation set 1050000+ in **both protocols**
   (25 standard + 25 changed equivalent sampling) → `results/v5/baseline.json`.

**Acceptance:** pushed; guards green; registry tests pass; baseline saved.
**Fallback:** if push fails, commit locally, add exact push commands to `FINAL_SUMMARY.md`.

---

## 4. Stage 1 — PS reporting gaps (fast wins)

1. **Per-condition planning latency** (mean, p95, max) in every results table (sim and real), from single-process
   timing recorded per decision (planner-only and end-to-end). Re-derive for v4 frozen results from logs where possible
   (label as derived) without altering `results/v4/`.
2. **Clear safety-event taxonomy** across code, logs, tables, UI and report:
   `operator_estop` (human pressed stop), `safety_hold` (software limit/watchdog/geofence/veto/fallback hold),
   `contact_light` (incidental contact below force threshold), `collision` (contact above threshold or predicted-veto
   miss). The PS metric "emergency stops" = `operator_estop` (plus automatic hard stops if any); others reported
   separately and explained.
3. **Training evidence section** (report + `docs/MODEL_CARD.md`) for every frozen model: objective (all loss terms
   and weights), **action representation** (16-step joint-delta chunks at 20 Hz, gripper channel), **normalization**
   (per-joint/per-feature mean–std from training split, stored with checkpoint), prediction horizons (+8/+16/+32
   chained), parameter counts (per member, ensemble), training data (sources, counts, splits by episode & scene
   config), held-out future-prediction evaluation (moving-cube error vs horizon, event AUROCs, calibration, uncertainty–
   error correlation), training curves.
4. **Dataset card** (`docs/DATASET_CARD.md`): episodes, outcome labels (grasp failures, recoveries), split policy,
   counts per condition, sim vs real.

**Acceptance:** tables and report regenerate with all PS fields; a script `scripts/check_ps_compliance.py` walks the PS
checklist (§1.1) and prints PASS/FAIL with the evidence file for each item — all software items PASS.

---

## 5. Stage 2 — Pause ≤ 50 ms and smoother motion

1. Profile the chunk hand-off end to end (planner output → validation → IK → executor queue → first motion) in both
   modes; write `results/v5/perf/pause_breakdown.md`.
2. Fixes, measured one at a time: zero-copy hand-off (shared memory), pre-computed IK for the pipelined plan's first
   segment, cheaper surprise validation (vectorized, early exit), executor **trajectory blending** (start the next
   chunk with velocity continuity instead of stopping), lock-free queues, avoid GC/logging on the hot path
   (background writer), process priority/affinity on Windows.
3. Real-arm consideration: blended trajectories must still respect `RealSafety` velocity/acceleration caps.

**Acceptance:** pause ≤ 50 ms p95 in both modes in sim and Mock; regression guards still pass; validation not lower.
**Fallback:** if 50 ms cannot be met, get as low as possible and report honestly with the breakdown.

---

## 6. Stage 3 — Collisions, veto, contact reduction

1. Turn the calibrated collision head into a **hard veto + soft cost** for real-arm modes (`--real`, Mock) and evaluate
   it in sim on validation; choose thresholds by validation (max success with ≤ X % false vetoes).
2. Investigate the high-contact cells (e.g. 17 in standard, overhead_wrist): classify contacts (gripper–bin wall,
   arm–cube, arm–table), fix candidate geometry (approach heights, wall clearance, wrist roll) and add contact-aware
   candidate pruning.
3. Fallback timing: switch to overhead-only ≤ 0.5 s after the last wrist frame (heartbeat with deadline, not polling).

**Acceptance:** collisions on validation reduced ≥ 50 % in both modes without fewer sorts; fallback ≤ 0.5 s p95.

---

## 7. Stage 4 — Physical safety features (Mock-verified)

1. **Stop mechanism bridge:** support (a) keyboard space/Esc, (b) app E-STOP, (c) a **USB HID button or foot pedal**
   (any key-emitting device, configurable), (d) a cheap **USB serial e-stop** (ESP32/Arduino pin → serial heartbeat;
   missing heartbeat = stop). All trigger controlled stop → torque off, logged as `operator_estop`.
2. **Exclusion-zone monitor:** use the overhead camera to detect a **hand/person entering the workspace** (skin/motion/
   foreground segmentation outside the expected arm mask from forward kinematics); on intrusion → immediate
   `safety_hold`, resume only when clear for 1 s and the operator confirms. Show the zone in the app; test with
   synthetic "hand" objects in sim/Mock.
3. **Force/torque supervisor:** per-servo load/current thresholds calibrated during preflight (gravity-compensated
   baseline per pose); exceed → hold; repeated → torque off.
4. **Speed limits for the venue:** "demo" profile (conservative) and "trial" profile (validated), both below `RealSafety`
   caps; the active profile is shown in the app and logged per trial.

**Acceptance:** unit tests through Mock for every stop path, intrusion detection (true positive ≥ 95 %, false
positive ≤ 2 % on synthetic tests), force supervisor; documented in `docs/FINALE_RUNBOOK.md`.

---

## 8. Stage 5 — Real data, quick fine-tune and freeze (venue workflow, Mock-verified)

1. `scripts/realdata_collect.py --camera-mode <m>`: autonomous practice episodes on the real arm (planner with
   exploration + deliberate failure injection: offset grasps, early close; recoveries), **self-reset** between
   episodes, operator prompts for lighting/surface/base changes, automatic outcome labels (grasp ok/fail, place ok/fail,
   recovery, contact) from perception + touch + wrist, with a quick operator confirm/correct UI in Mission Control
   (keyboard-driven, ≤ 3 s per episode). Target 60–120 episodes; dataset card auto-updated.
2. `scripts/quick_finetune_real.py`: fine-tune (or residual-head, whichever validated better on Mock) on real episodes
   mixed with sim (configurable ratio), GPU if available, **≤ 20 min**; automatic held-out real validation (by
   episode/scene) + closed-loop check on a few real scenes; **auto-rollback** to the v4/v5 sim checkpoint if not
   better. Produce training evidence for the real model.
3. `scripts/freeze_real.py`: freezes weights + code + config + calibration into `checkpoints/frozen/real_<date>/`
   with hashes and git commit; once frozen, the trial runner refuses to load anything else and training scripts refuse
   to write while a freeze is active (freeze guard).
4. Rehearse the whole flow on Mock end to end in both modes (collect 30 Mock episodes, fine-tune, freeze, run trials).

**Acceptance:** Mock rehearsal passes end to end; timings recorded (collection per episode, fine-tune minutes).

---

## 9. Stage 6 — Finale Trial Runner ("Judge Mode")

`visor/finale/` + a **Judge Mode** workspace in Mission Control:
1. **Protocols:** `ps_official` (25 standard-scene trials + 25 changed-condition trials: layout, lighting, surface,
   base relocation, combined) and `ps_mixed` (25 mixed, v4 style); 10 **paired ablation** scenes (full vs prediction-
   disabled, same action budget, same candidate set); **no-recalibration protocol** (base moved, only automatic wiggle
   calibration); configurable counts.
2. **Scene generator:** seeded, mechanically reachable and visually solvable (IK + visibility checks on the calibrated
   real geometry); outputs (a) **printable A3/A4 placement sheets** with the cube/bin outlines at true scale and a
   trial ID + QR code, and (b) an **on-screen placement guide** that overlays target outlines on the live overhead view
   and turns green when each object is within tolerance. Condition instructions (lighting/surface/base) shown per trial.
3. **Trial execution:** freeze guard verified → operator confirms scene placed and zone clear → autonomous run (no
   operator input except stop) → automatic scoring from the final overhead image (+ wrist check) with operator
   confirmation/override logged → per-trial record (outcome, cube accuracy, time, retries, operator e-stops, safety
   holds, contacts, planning latency) + **video of both cameras + Mission Control screen** + decision logs.
4. **Live scoreboard:** running PS score estimate (autonomous 25, generalization 25 from completed trials), per-
   condition table, ablation pairs, all with honest "so far" labels.
5. **Crash-safe & resumable:** a power loss or app crash resumes at the next trial; nothing is ever double-counted.
6. **Export:** one click produces the judge pack (§11).

**Acceptance:** full protocol rehearsed on Mock (both modes) and in sim at accelerated speed; placement guide tested
with synthetic misplacements; resume-after-crash test passes.

---

## 10. Stage 7 — Stand-out features (beyond the PS)

Build in this order; each with a short demo clip and a Present-mode chapter:
1. **What-If Explorer (counterfactual replay):** in Replay/Planner, pick any past decision, choose any alternative
   candidate, and see side by side: the world model's prediction for it, and the **physics-sim rollout** of that
   alternative from the logged state (twin re-simulation). Shows *traceable effect on action choice* concretely.
2. **Imagination Theatre (audience display):** a full-screen, projector-friendly view for the finale stage — live
   arm/twin, ghost futures fanning out, the chosen path lighting up, surprise pulses, a narration line in plain
   English ("Chose to re-centre on the red cube: rim risk 0.41 → 0.03"), big readable numbers. Second-monitor support.
3. **Twin Divergence Monitor:** in real mode, the sim twin runs in lock-step with the commanded actions; per-link and
   per-cube divergence (mm) is plotted live; large divergence → surprise → replan. Great sim-to-real story.
4. **Per-trial Scorecards:** auto-generated one-page PDF per trial (scene, outcome, timeline, key decisions with
   predicted vs actual, latency, safety events, checkpoint hash, QR to the video) + a cover summary.
5. **Uncertainty heat-map:** overlay on the table showing where the world model is unsure (from ensemble disagreement
   over a grid of hypothetical cube positions) — helps explain active looks and caution.
6. **Self-check before every run ("pre-flight in the app"):** cameras, exposure lock, servos (voltage, temperature,
   torque limits), calibration age, checkpoint hash vs freeze, disk space, safety devices alive — green/red with fixes.
7. **Offline bundle:** `scripts/bundle_offline.py` builds a self-contained folder/zip (wheels, built frontend, models,
   docs, launcher) that installs on a fresh Windows laptop without internet; tested in a clean venv.

**Acceptance:** each feature works in sim and Mock; clips in `outputs/`; Playwright tests for What-If, Theatre,
Judge Mode, Pre-flight.

---

## 11. Stage 8 — Judge pack and live evidence

`scripts/make_report_v5.py` regenerates from **any** results folder (sim, Mock, or real trials):
- `report_v5.html` (self-contained, offline): PS compliance table (§4 checker output), architecture, both camera
  modes, training evidence, dataset card, held-out per-condition table **including planning latency**, ablation with
  all pairs, prediction evidence (correct + incorrect), What-If examples, safety taxonomy and events, limitations and
  failure analysis (every failed trial categorized), real-vs-sim comparison when real results exist.
- `judge_pack/` folder: report, scorecards PDF, trial videos index, logs, configs, freeze record, dataset card, model
  card, runbook — plus a single `INDEX.html`. One command; works offline.

**Acceptance:** generated from v4 sim results now, from Mock trial results, and ready for real results.

---

## 12. Stage 9 — Fine-tuning, done right

v4 showed: better prediction ≠ more sorts. Fix the selection, not just the training:
1. **Select by closed-loop success**, not by prediction loss: every candidate checkpoint is scored on the 60-scene
   validation set 1050000+ (both protocols) + disturbance validation + wrist-critical validation; ties broken by
   contacts, then time, then latency.
2. Try, each as a separate experiment with a validation table (`results/v5/finetune.csv`):
   - low-LR fine-tune of the v3/v4 world model on v4+v5 on-policy data (keep v3 init),
   - **decision-focused loss**: up-weight errors on the quantities the scorer uses (cube-to-bin distance, held,
     grasp/place/collision events) and on near-decision-boundary candidates (where top-2 scores are close),
   - ranking loss over candidates from logged decisions (predicted ordering should match executed outcome ordering),
   - ensemble refresh (replace the weakest member only),
   - per-mode models vs shared model with modality dropout.
3. **Harder wrist-critical suite** (still solvable): tighter rim placements, cubes touching bin walls, partial
   occlusion during grasp, slightly misaligned approaches, low-light wrist frames — so the two modes can actually be
   distinguished. Goal: `overhead_wrist` measurably better here; report honestly.
4. **Disturbance target:** ≥ scripted (v4: 22–23 vs 24) via recovery candidates, faster replans and contact pruning.
5. Accept a model only if it beats the v4 frozen model on validation; otherwise keep v4 (and say so).

**Acceptance:** finetune table with every experiment; chosen models (or v4 kept) justified by validation only.

---

## 13. Stage 10 — Mission Control v5 polish

1. New workspaces: **Judge Mode**, **Imagination Theatre**, **What-If**, **Real Data** (collection + labelling),
   **Pre-flight**; integrate into nav, command palette, shortcuts, help.
2. Safety UI: zone overlay, intrusion banner, stop-device status, active speed profile, taxonomy-correct counters.
3. Real-mode clarity: big state indicator (SIM / MOCK / SHADOW / SLOW / REAL), freeze status (frozen hash, locked
   padlock), camera mode, trial ID — always visible.
4. Projector readability: Theatre and Judge Mode legible at 3 m (font scale presets), high-contrast option.
5. Two UI review rounds (screenshots at 1920×1080, 1366×768, projector 1280×720), fix everything found.

**Acceptance:** Playwright e2e for every new workspace; zero console errors in a 30-minute soak per mode; v3/v4 perf
budgets still met.

---

## 14. Stage 11 — Hardware bring-up kit refresh

Update and verify (Mock) everything the team needs right after assembly:
1. `scripts/preflight.py` (CLI version of the in-app pre-flight) with fix-it hints.
2. Guided calibration wizards in the app: servo IDs & calibration (LeRobot), joint direction check, camera
   identification (overhead vs wrist), intrinsics, table ArUco, base wiggle, wrist mount check & focus, colour
   calibration, force baselines — each with pass/fail numbers and "next" button.
3. `docs/FINALE_RUNBOOK.md`: day-by-day plan (assembly → calibration → shadow → slow → normal → real data → fine-tune →
   freeze → rehearsal → finale), packing list (laptop, chargers, both cameras, spare USB cables, powered hub, 12 V
   supply, spare servo, screwdriver set, clamps, printed placement sheets, ArUco board, cubes + spares, bins, mats for
   surface condition, lamp for lighting condition, e-stop button, tape for exclusion zone, extension board), and a
   **failure playbook** (camera not detected, servo overheating, calibration drift, lighting glare, Wi-Fi absent,
   laptop sleep, USB bandwidth) with exact fixes.
4. `docs/JUDGE_GUIDE.md`: 1-page explanation for judges — what to watch, how scoring is computed, where the evidence is.

**Acceptance:** wizards run on Mock; runbook complete; preflight catches injected faults (unplugged camera, stale
calibration, wrong checkpoint, hot servo).

---

## 15. Stage 12 — Freeze and test once (sim + Mock)

1. Freeze v5 (both modes) → `results/v5/freeze.json`, per-mode manifests; seed registry checks out 1100000+,
   1150000+, 1200000+.
2. Sim test: `ps_official` protocol (25 standard + 25 changed) and 10 ablation pairs per mode; plus v4 frozen and
   scripted on the same seeds; disturbance (8 × 3) per mode; harder wrist-critical suite; no-recalibration (5) per mode;
   Mock (10) per mode; fallback (5).
3. Report everything per condition with latency and the safety taxonomy; paired statistics.

**Acceptance:** all files exist; every number from these runs; regression guards pass.

---

## 16. Stage 13 — Docs

Update `README.md` (v5 first, quick start, finale workflow), `PITCH_NOTES.md` (2-minute pitch; 30 judge Q&As incl.
leader-arm waiver, sim-to-real, two cameras, safety, what-if, why scripted proposals don't make it scripted),
`HARDWARE_TODO.md`, `DECISIONS.md`, `docs/ARCHITECTURE_V5.md`, `MODEL_CARD.md`, `DATASET_CARD.md`, `FINALE_RUNBOOK.md`,
`JUDGE_GUIDE.md`.

---

## 17. Stage 14 — Final launch (do this yourself, at the end)

1. `scripts/launch_v5.py` + `.bat` + `.sh` (flags: `--camera-mode`, `--theatre` second monitor, `--judge`).
2. Build and test the **offline bundle** in a clean venv.
3. Videos: `outputs/demo_v5_judge_mode.mp4` (Mock trial protocol run), `demo_v5_theatre.mp4`, `demo_v5_whatif.mp4`,
   `demo_v5_safety_intrusion.mp4` (synthetic hand → hold → resume), `demo_v5_operate_wrist.mp4`.
4. **Launch and leave running:** Mission Control in **Operate** (Overhead + Wrist, live random combined scene),
   Imagination Theatre on the second display if present, the MuJoCo viewer; open `outputs/report_v5.html` and
   `judge_pack/INDEX.html`.
5. **Final summary** (`FINAL_SUMMARY.md` + terminal): what was built; PS compliance checklist (software all PASS;
   physical items listed as "needs the arm"); v5 vs v4 vs scripted numbers; pause; collisions; safety features;
   fine-tuning outcome; limitations; push status; **exact steps for the team after assembly** (link to the runbook).

---

## 18. Priorities (36-hour budget)

**Must (in order):** Stage 0 → Stage 1 (PS reporting gaps + compliance checker) → Stage 4 (physical safety) →
Stage 5 (real data → quick fine-tune → freeze, Mock-verified) → Stage 6 (Judge Mode trial runner + placement guide) →
Stage 11 (bring-up kit, runbook, preflight) → Stage 8 (judge pack) → Stage 2 (pause) → Stage 3 (collisions/veto) →
Stage 12 → Stage 14.
**Then:** Stage 7 features in order (What-If, Theatre, Twin Divergence, Scorecards, Uncertainty map, Offline bundle —
move the offline bundle into "Must" if the venue Wi-Fi is uncertain), Stage 9 fine-tuning, Stage 10 polish, Stage 13 docs.
If time runs out, ship what is verified and list the rest in `FINAL_SUMMARY.md`; never leave `launch_v4` broken.

Begin now with Stage 0. Remember: no questions — decide, document, measure, critique, improve, commit, continue.
