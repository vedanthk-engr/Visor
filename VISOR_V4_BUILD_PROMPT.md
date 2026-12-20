# BUILD PROMPT — V.I.S.O.R. v4
## Camera modes (Overhead + Wrist · Overhead-only) · Accuracy fine-tuning · Mission Control polish

> Put this file in the repo root (`V:\Project\Visor`, currently on branch `v3`) and tell Claude Code (in Antigravity):
> **"Read VISOR_V4_BUILD_PROMPT.md completely and execute it end to end, autonomously, starting with Stage 0.
> Don't stop until Stage 13 is done. If you stop for any reason, continue from PROGRESS.md."**

---

## 0. Your role and how you must work

You are continuing **V.I.S.O.R. (Vision-Informed Sorting via Outcome Reasoning)** for CodeRed26 (Track 4, PS-1,
"World Model Based Robotic Sorting"). v1, v2 and v3 are complete and honestly documented in this repo. v3 is strong
(25/25 unseen test scenes) and **must not be broken**. v4 must:

1. Add a **camera-mode toggle** with two fully trained, separately evaluated systems:
   - **`overhead_wrist` (DEFAULT):** overhead camera + wrist camera, both feeding perception and planning.
   - **`overhead_only`:** overhead camera alone — exactly the v3 decision pipeline, kept intact.
2. **Fine-tune for accuracy**: fix every weak point v3 reported, and close the sim-to-real gaps that would hurt the
   real arm (above all: RGB-only perception, collision prediction, cube-on-rim).
3. **Polish Mission Control** so the two modes are first-class, the wrist camera is genuinely useful on screen, and
   the whole app feels finished.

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
   a final summary** (see Stage 13).

**Additional rules for v4:**

8. **v3 is sacred.** First commit anything outstanding on `v3`, tag it `v3-final`, push `v3` and the tag to
   `origin`. Then create branch `v4` from it. Never modify `results/v1|v2|v3/`, `checkpoints/frozen/v3/` or
   `config_v*.yaml`. v4 writes to `results/v4/`, `checkpoints/v4/`, `checkpoints/frozen/v4/`. Do not touch the
   `main` or `v2` branches.
9. **Regression guard (mandatory, permanent):** `tests/test_v3_regression.py` loads the v3 frozen checkpoint +
   v3 config with `camera_mode: overhead_only` and replays 10 validation seeds (850000–850009) in deterministic mode;
   the chosen candidate IDs, executed actions and outcomes must be **bit-identical** to a reference file you record
   from the untouched `v3-final` tag **before** making any change. This test must pass at the end of every stage.
10. **Seeds.** Never reuse a used test seed. Used for tests: 900000+ (v1), 950000+ / 970000+ (v2), 980000+ / 985000+
    (v3). Validation (reuse freely): 850000+ (14), 960000+ (disturbance), 990000–990059 (60). New validation for wrist
    scenarios: **965000+**. **v4 test seeds, used exactly once after the Stage 11 freeze: 995000+ (generalization /
    ablation / mode comparison), 997000+ (disturbance), 999000+ (wrist-critical scenarios).**
11. **Hardware safety is absolute.** Same rules as v2/v3: every real command through `RealSafety`, `--real` + typed
    confirmation, shadow → slow → normal, nothing hardware-facing in tests or training, Mock backends for everything.
12. **Measure, don't guess.** Every accuracy, latency and UI claim comes from a saved run, benchmark or screenshot in
    `results/v4/` or `docs/images/v4/`.
13. **Think, critique, improve.** After each major stage, write `results/v4/reviews/stage_N.md` (what is weak, what a
    senior robotics engineer / product designer would criticise, what you changed) and do one improvement pass.
14. Windows first (`V:\`, PowerShell, `.bat` launchers), also working on macOS/Linux.

---

## 1. Context

### 1.1 Challenge requirements (unchanged)
Learned action-conditioned world model whose predictions drive action choice; observe → candidates → predict → score →
execute short segment → re-observe → replan; order inferred from observation; 25 generalization trials (layout,
lighting, surface, base relocation, combined); 10 paired ablation scenes (full vs prediction-disabled, same action
budget); prediction evidence (correct and incorrect); training evidence; per-condition cube accuracy, full success,
time, retries, e-stops, latency; freeze before scoring; safety. The judges confirmed **no leader arm is needed**.
An optional second camera is allowed by the brief "provided all teams have equivalent access for scoring" — the
`overhead_only` mode is our answer if the judges require a single-camera protocol.

### 1.2 v3 frozen results (read `FINAL_SUMMARY.md`, `results/v3/summary.json`)
25/25 unseen scenes (scripted 24, v2 20); disturbances 22/24 (scripted 23); ablation 10 vs 0; Mock 10/10 (scripted 9).
Planner 34/38 ms mean/p95; app 60 fps; cameras 30 fps; sim 1.00× real time.

### 1.3 v3 weak points — v4 must address every one
1. **Wrist camera unused**: `render_proc.py` and `agent_bridge.py` only render/stream it; perception and planning
   ignore it. (Verify this in Stage 0 and record it.)
2. **Cube on a bin rim**: 1 of 3 sorted — v3's only test failures.
3. **Collision head miscalibrated**: none of 19 real collisions got P > 0.5 (found after the freeze).
4. **Sim and Mock perception use camera depth; the real overhead camera is RGB only** → biggest sim-to-real accuracy risk.
5. **Pause between moves** 72–81 ms p95 vs 50 ms target.
6. **Self-reset** succeeds 7/10.
7. Unwanted contact under disturbance about equal to the scripted controller.
8. Not built in v3: nudging a cube free, information-gain looks, 2-step search, distilled smaller model.
9. `main`/`v2` cannot run from a fresh clone (`visor/data/` ignored) — fixed on `v3`; leave `main`/`v2` untouched,
   document it in README ("use branch v4").

### 1.4 Real hardware being bought (model it exactly)
- **Overhead:** a fixed-focus USB webcam (Logitech C270 class: ~55° diagonal FOV, 1280×720, RGB only), on a separate
  tripod/clamp arm, pointing straight down, ~75–80 cm above the 60 × 60 cm table. Make FOV, height and resolution
  config values; intrinsics/extrinsics come from the existing calibration tools.
- **Wrist:** **innomaker U20CAM-720P** — 32 × 32 mm UVC board, 4 × M2 holes, 720p30 MJPEG/YUY2, **120° diagonal /
  102° horizontal FOV**, IR-cut, fixed focus (M12 lens), ~60 g. Mounted on the official SO-101 **one-piece wrist
  camera mount** `Optional/Wrist_Cam_Mount_32x32_UVC_Module/stl/Wrist_Cam_Mount_32x32_UVC_Module_SO101.stl`
  (TheRobotStudio/SO-ARM100), which replaces the follower's wrist-roll part. Use it at 640×480 (or 320×240 for
  perception) @ 30 fps.
- Two USB cameras on separate ports/controllers; the app must show each camera's live fps and dropped frames.

---

## 2. Target design: one system, two camera modes

```
camera_mode: overhead_wrist (default) | overhead_only        # config.yaml, CLI --camera-mode, app toggle

overhead ─► Overhead perception (RGB-only, table-plane geometry) ─┐
                                                                  ├─► State fusion ─► World model ─► Planner ─► Executor
wrist ────► Wrist perception (gripper-frame cube/bin/rim/held) ───┘      (mode-aware)
            (overhead_only: wrist branch disabled, no wrist inputs anywhere — identical to v3 path)
```

- **`overhead_only`** = the v3 pipeline. With the v3 checkpoint it must reproduce v3 exactly (rule 9). It may get
  its own v4-fine-tuned checkpoint (Stage 5) — but the v3 checkpoint stays selectable as "v3 frozen".
- **`overhead_wrist`** adds a wrist perception branch and wrist-informed decisions (Stage 3–4).
- **Model packaging:** each mode has its own frozen checkpoint set in `checkpoints/frozen/v4/<mode>/`, plus a
  `manifest.json` (mode, inputs, hashes, git commit). The planner refuses to load a checkpoint whose manifest mode
  differs from the active mode.
- **Graceful fallback:** in `overhead_wrist`, if the wrist camera disconnects, freezes, or its frames go stale for
  > 500 ms, the system switches to `overhead_only` *with its own checkpoint* at the next decision boundary, logs a
  `mode_fallback` event, shows a banner in the app, and switches back only when the operator re-enables it.
- **Switching modes** happens only between episodes (or on fallback at a decision boundary) — never mid-chunk.

---

## 3. Stage 0 — Safeguard, verify, baseline

1. Commit outstanding work on `v3`, tag `v3-final`, push `v3` + tag; create `v4`.
2. Record the v3 regression reference (rule 9) from the `v3-final` tag; write `tests/test_v3_regression.py`; confirm
   it passes.
3. Verify and document (in `results/v4/reviews/stage_0.md`): which inputs perception and planner actually consume;
   confirm the wrist camera is display-only; list every place depth is used in sim/Mock perception.
4. **Baseline, RGB-only reality check:** run the v3 frozen system on the 60-scene validation set (990000+) with
   perception forced to **RGB-only** (table-plane ray intersection at known heights, no depth) — this is what the real
   arm will see. Save `results/v4/baseline_rgb_only.json` next to the v3 depth numbers. This gap is the first thing to fix.

**Acceptance:** branch/tag pushed; regression test passes; baseline numbers saved; findings documented.
**Fallback:** if push fails (credentials), commit locally, note it, add the exact push commands to `FINAL_SUMMARY.md`.

---

## 4. Stage 1 — Camera-mode plumbing (no behaviour change yet)

1. `camera_mode` in `config.yaml` (default `overhead_wrist`), CLI flag `--camera-mode` on every script (run_demo,
   evaluate, train, collect, run_real, eval_real, launchers), and in the runtime supervisor.
2. A `CameraRig` abstraction listing active cameras per mode; render process B renders only active cameras
   (overhead_only → no wrist rendering cost); gateway advertises active cameras; `USBCamera` supports two devices with
   per-device index/resolution/exposure lock, plus a device-identification helper (`scripts/hw_cameras.py` lists
   cameras, shows a test frame from each, saves which index is overhead vs wrist to `calib/cameras.yaml`).
3. Twin/sim: model the innomaker wrist camera exactly as mounted on the official mount (position, orientation, 102° H
   FOV, 4:3 output, mild barrel distortion applied in post), and the overhead webcam per §1.4 (configurable). Update
   the SO-101 MJCF wrist-roll body to the camera-mount geometry for collision/visuals.
4. Manifest checks, fallback logic (§2), `mode_fallback` events, unit tests for both.

**Acceptance:** both modes run end-to-end in sim with the v3 checkpoint (`overhead_wrist` temporarily behaving like
`overhead_only` because the wrist branch is not built yet); regression test passes; fallback test (kill wrist stream
mid-episode in Mock) passes.

---

## 5. Stage 2 — RGB-only overhead perception everywhere (sim-to-real accuracy)

1. Make RGB-only overhead perception the **default for both modes** in sim, Mock and real (depth stays available as a
   debug option only, off by default). Cubes, bins and markers are on the known table plane at known heights →
   3-D position by ray–plane intersection; calibrated intrinsics/extrinsics; undistortion.
2. Raise accuracy: sub-pixel centroids (moments on refined masks), per-object height priors (cube on table / in bin /
   held / on rim), occlusion memory with arm-mask prediction from forward kinematics (project the twin's arm into the
   image and ignore those pixels), per-episode colour auto-calibration, and the existing learned fallback segmenter.
3. Overhead-camera realism in training renders: webcam noise, JPEG artifacts, auto-exposure drift, vignetting,
   slight lens distortion, motion blur on the arm, colour casts.
4. Retrain/fine-tune the world model where needed so the closed loop works on RGB-only inputs (perception-noise
   model refit from the RGB estimator's measured errors).

**Acceptance:** RGB-only perception error ≤ 2.5 mm mean (all conditions, validation renders), detection ≥ 99 %;
closed-loop validation with RGB-only ≥ v3's depth-based validation result (60-scene set) — report the before/after.
**Fallback:** if a condition stays worse, keep the learned segmenter as primary for that condition and report it.

---

## 6. Stage 3 — Wrist perception branch (`overhead_wrist` only)

`visor/perception/wrist_estimator.py`, running at 30 fps on wrist frames (320×240):
1. **Detections in the gripper frame:** cube(s) visible (colour, centre offset from the jaw axis in mm, yaw, distance
   estimate from apparent size + known cube size), bin rim segments, table vs bin floor.
2. **Held-cube confirmation:** cube fills the jaw region with the right colour → `held_visual` probability; fused with
   the v2 touch classifier (servo load) for a robust held state.
3. **Rim check:** before release, classify whether the cube will land inside the bin footprint, on the rim, or
   outside — directly targets v3's only failure.
4. **Occlusion filling:** when the overhead view of a cube is blocked by the arm, wrist detections update that cube's
   position (transformed via forward kinematics), with their own uncertainty.
5. Model: tiny CNN (keypoints/heatmaps + classification heads) trained on **randomized sim wrist renders** (lighting,
   textures, blur, JPEG, lens distortion matching 102° H FOV, exposure), with a `label_real.py` path for ~100 real
   wrist frames later. ONNX, single thread, ≤ 6 ms per frame.
6. Evaluate per condition on validation renders: offset error (mm), held accuracy, rim classification accuracy,
   occlusion-fill error.

**Acceptance:** gripper-frame offset error ≤ 2 mm within 10 cm; held accuracy ≥ 99 %; rim classification ≥ 97 %;
inference ≤ 6 ms.
**Fallback:** if the CNN underperforms on a head, use colour segmentation + geometry for that head and report it.

---

## 7. Stage 4 — Wrist-informed planning (`overhead_wrist` only)

1. **State fusion:** a small fusion module combining overhead and wrist estimates per cube (inverse-variance, with
   outlier rejection); world-model inputs get per-cube `wrist_visible`, `wrist_offset`, `held_visual`, fused
   uncertainty. In `overhead_only` these inputs do not exist (separate model input spec — not zero-filled hacks,
   unless you train with **modality dropout** and prove on validation that one shared model serves both modes as well
   as two separate ones; record the comparison and pick by validation).
2. **Final-approach refinement:** in the last 3–5 cm before grasping, candidates are re-centred on the wrist-measured
   cube offset (visual-servo-style correction), scored by the world model like every other candidate.
3. **Release gate:** before opening the gripper over a bin, the rim check must say "inside"; otherwise the planner
   generates re-centre candidates. Log every gate decision.
4. **Grasp verification:** after closing, `held` requires agreement of touch + wrist; disagreement → re-grasp candidate.
5. Planner explanations (reason strings) mention wrist evidence when it changed the decision.

**Acceptance:** on validation (60 + 14 + disturbance + new wrist-critical set 965000+ with rim placements, near-edge
cubes, touching cubes, occlusions), `overhead_wrist` ≥ `overhead_only` overall, and clearly better on cube-on-rim and
grasp-alignment scenes (report numbers, honestly, either way).
**Fallback:** if a wrist feature does not help on validation, switch it off (config) and keep it documented.

---

## 8. Stage 5 — Accuracy fine-tuning for BOTH modes

Apply to both modes (separate runs, same budgets, paired seeds):
1. **Collision head fix:** targeted data collection of near-collisions and real collisions (arm vs bin walls, cubes,
   table), class rebalancing/focal loss, **post-hoc calibration** (temperature or isotonic on validation), reliability
   diagrams; target AUROC ≥ 0.95 and ≥ 80 % of true collisions above the veto threshold at ≤ 5 % false vetoes.
2. **Cube-on-rim and wrong-bin**: more training episodes with rim/wrong-bin starts; nudge-free primitive (push a cube
   2–3 cm off a rim or away from a wall) as a candidate kind (not built in v3).
3. **Pause between moves ≤ 50 ms p95:** profile the chunk hand-off; pre-warm the next chunk's IK; overlap telemetry;
   make the pipelined plan's validation cheaper; measure in both modes.
4. **Self-reset ≥ 9/10:** improve un-sort grasps (approach heights, wall-aware angles, wrist confirmation in
   `overhead_wrist`).
5. **Disturbance contact:** use the calibrated collision head as a soft cost + hard veto; aim below the scripted
   controller's contact rate.
6. **Distilled student model** (not built in v3) for latency headroom — keep only if validation is equal.
7. **On-policy rounds** (DAgger) per mode, with surprise replay; up to 6 rounds per mode; accept a round only if
   validation improves and no category regresses by > 1 scene; stop after 2 rounds without improvement.
8. Mode-specific surprise thresholds (conformal, per phase) refit per mode.

**Acceptance:** per mode, a table in `results/v4/finetune_<mode>.csv` with every change and its validation effect;
collision calibration plots; pause ≤ 50 ms p95 or honestly reported.

---

## 9. Stage 6 — Mission Control: camera modes as first-class citizens

1. **Command bar:** a clear segmented control **`Overhead + Wrist` | `Overhead only`** with the active checkpoint name
   beneath it; switching is allowed only between episodes (disabled with a tooltip during a run); confirmation dialog
   in real/shadow modes. Keyboard: `M` toggles mode when idle.
2. **Status bar:** per-camera health chips (fps, dropped frames, latency, exposure-locked ✓) and a mode badge;
   fallback banner when the wrist camera drops.
3. **Wrist camera panel (overhead_wrist):** live wrist view with overlays — jaw-axis crosshair, cube offset vector in
   mm, held-confidence ring, rim-check verdict (inside / rim / outside) before release, bin-rim segments; a mini
   timeline of wrist events. In `overhead_only` the panel shows a tasteful disabled state explaining the mode, not a
   blank box.
4. **Twin:** wrist camera frustum on the arm, wrist detections drawn in 3-D (distinct style from overhead
   detections), fused estimate with uncertainty; toggle to show "what each camera sees" (frustum coverage on the table).
5. **Planner workspace:** "evidence" column per candidate showing which camera(s) informed it; highlight decisions
   changed by wrist evidence (final-approach re-centre, release gate, grasp verification).
6. **Results workspace:** **Mode comparison** page — paired results overhead_wrist vs overhead_only vs v3 frozen vs
   scripted, per condition, per disturbance, wrist-critical suite, latency, with CIs; and the RGB-only vs depth
   before/after from Stage 0/2.
7. **Present mode:** add a chapter "Two eyes vs one" that shows the same scene in both modes side by side (replay of
   paired runs), with the rim-check moment highlighted.
8. **Replay:** runs tagged with mode; filter by mode; A/B compare a paired seed across modes.

**Acceptance:** Playwright e2e covers toggling, disabled toggle during a run, fallback banner (simulated wrist drop),
both modes in every workspace, mode comparison page; screenshots in `docs/images/v4/`.

---

## 10. Stage 7 — UI polish pass (make it great)

Keep the v3 design system (`docs/DESIGN_SYSTEM.md`) and improve, don't restyle randomly:
1. **First-run experience:** a welcome sheet (what V.I.S.O.R. is, the two modes, keyboard shortcuts, where to start),
   dismissible and reopenable from the help menu.
2. **Empty / loading / error states** for every panel (no blank boxes, no raw stack traces; friendly message + action).
3. **Typography and density:** audit every page against the 8 px grid; consistent number formatting with units;
   tabular figures; truncate with tooltips, never overflow.
4. **Motion:** subtle, purposeful transitions (panel open/close, mode switch cross-fade, surprise pulse); respect
   reduced-motion.
5. **Charts:** consistent axes/colours across pages; hover crosshair synced across charts; export PNG/CSV buttons.
6. **Accessibility:** keyboard reachability of every control, focus rings, contrast ≥ 4.5:1, aria labels on icons.
7. **Settings page:** camera mode default, camera devices and resolutions, quality preset (adaptive / high / low),
   units, theme accent, layout reset, telemetry rates.
8. **Notifications centre:** history of toasts (safety events, fallbacks, surprises, run finished) with filters.
9. **About / system info:** versions, git commit, checkpoints per mode, hardware connected.
10. **UI quality loop ×3:** screenshot every page at 1920×1080, 2560×1440, 1366×768; critique
    (`results/v4/reviews/ui_round_N.md`) against the v3 checklist plus "would a robotics company ship this?"; fix.

**Acceptance:** 3 review rounds with before/after images; zero console errors in a 30-minute soak in each mode;
budgets from v3 still met (UI ≥ 58 fps, cameras ≥ 28 fps, telemetry < 50 ms).

---

## 11. Stage 8 — Performance check for both modes

Re-run `bench_runtime.py`, Playwright perf and a 30-minute soak **per mode**. `overhead_wrist` adds a second camera
stream and a CNN: show its cost (CPU %, decision latency, camera fps) next to `overhead_only` in
`results/v4/perf/MODES.md`. Budgets: decision ≤ 60 ms mean / 100 ms p95 in both modes; pause ≤ 50 ms p95; both camera
streams ≥ 28 fps in the app; RTF ≥ 0.98.
**Fallback:** if `overhead_wrist` misses a budget, run wrist perception at 15 fps or on a downscaled frame and report.

---

## 12. Stage 9 — Real-arm path for both modes (Mock-verified)

1. `run_real.py`, `collect_real.py`, `eval_real.py`, calibration wizards: all take `--camera-mode`; the Hardware
   workspace shows which cameras are required for the selected mode and refuses to start `overhead_wrist` without a
   healthy wrist stream (offers `overhead_only` instead).
2. Wrist-camera calibration wizard: intrinsics (checkerboard at close range), mount extrinsics check (FK vs observed
   marker/cube), focus check (sharpness score at 8–15 cm with guidance to twist the M12 lens), exposure/white-balance
   lock test.
3. Mock rehearsal in both modes: shadow → slow → normal, 10 Mock episodes each; fallback rehearsal (unplug the Mock
   wrist camera mid-run).
4. Update `HARDWARE_TODO.md` and `docs/REAL_EVAL_PROTOCOL.md` with both modes (and the single-camera protocol if the
   judges require equal camera access).

**Acceptance:** both modes run the real path on Mock end-to-end; fallback works; docs updated.

---

## 13. Stage 10 — Prediction evidence and training evidence per mode

Extend prediction-evidence scripts to both modes (≥ 200 decisions each, correct and incorrect examples, true vs
perceived state, wrist-informed vs overhead-only error on the same snapshots). Training evidence per mode: objective,
inputs, action representation, normalization, horizons, parameter counts, held-out errors, collision calibration.

---

## 14. Stage 11 — Freeze and evaluate (both modes, once)

1. Freeze both modes' checkpoints + configs + git commit → `results/v4/freeze.json` and per-mode manifests.
2. Test on **995000+**: 25 generalization trials (same split as v3) and 10 paired ablation scenes **per mode**, plus on
   the same seeds: v3 frozen, scripted controller. Paired mode comparison (overhead_wrist vs overhead_only) with
   bootstrap CIs and sign tests.
3. Disturbances on **997000+** (8 types × 3) per mode + scripted; **wrist-critical suite on 999000+** (rim, near-edge,
   touching, occlusion, misaligned grasp; ≥ 15 scenes) per mode.
4. Mock hardware (10 per mode); no-recalibration protocol (5 per mode); fallback test (wrist dropped mid-run, 5 scenes).
5. Report per condition and per mode: cube accuracy, full success, completion time, retries, safety holds/e-stops,
   surprises, stalls, contacts, latency. Files in `results/v4/`.

**Acceptance:** all files exist; every number from these runs; regression test still passes.
**Fallback:** none — report failures honestly.

---

## 15. Stage 12 — Reports and docs

`outputs/report_v4.html` (self-contained): v4 summary; **mode comparison** front and centre; RGB-only perception
before/after; wrist perception accuracy; collision calibration; fine-tuning tables; v1→v4 history; Mission Control
gallery; limitations stated plainly. Update `README.md` (v4 first; quick start with `--camera-mode`; note that `main`/
`v2` need `visor/data/` — use `v4`), `PITCH_NOTES.md` (add "Why two camera modes?", "What does the wrist camera
change?", "What if the judges allow one camera?"), `HARDWARE_TODO.md`, `DECISIONS.md`, `docs/ARCHITECTURE_V4.md`.

---

## 16. Stage 13 — Final launch (do this yourself, at the end)

1. `scripts/launch_v4.py` + `launch_v4.bat` + `.sh` (accept `--camera-mode`, default `overhead_wrist`).
2. Videos: `outputs/demo_v4_operate_wrist.mp4` (overhead_wrist, combined scene), `outputs/demo_v4_operate_overhead.mp4`
   (overhead_only, same seed), `outputs/demo_v4_two_eyes.mp4` (Present chapter: side-by-side, rim check),
   `outputs/demo_v4_fallback.mp4` (wrist camera drops → automatic overhead-only fallback).
3. **Launch and leave running:** Mission Control in Operate, mode **Overhead + Wrist**, live random `combined` scene;
   the MuJoCo viewer on another scene; open `outputs/report_v4.html`.
4. **Final summary** (`FINAL_SUMMARY.md` + terminal): what was built; v4 overhead_wrist vs v4 overhead_only vs v3 vs
   scripted; RGB-only accuracy; collision calibration; latency and pause; upgrades kept/dropped; fallbacks used;
   limitations; exact next steps for the physical SO-101 with both cameras; push status.

---

## 17. Priorities if time runs short

1. Stage 0 → 1 (toggle + regression guard) → 2 (RGB-only perception) → 3 (wrist perception: held, rim, offset) →
   4 (release gate + final-approach refinement) → 6 (toggle + wrist panel in the app) → 11 (freeze/eval) → 13.
2. Then Stage 5 items in order: collision calibration, rim/nudge, pause, self-reset; then UI polish (Stage 7),
   performance (8), real path (9), evidence (10), docs (12).

Begin now with Stage 0. Remember: no questions — decide, document, measure, critique, improve, commit, continue.
