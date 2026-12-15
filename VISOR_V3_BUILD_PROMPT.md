# BUILD PROMPT — V.I.S.O.R. v3
## Fix · Speed · Fine-tune · Industry-grade Mission Control

> Put this file in the repo root (`V:\Project\Visor`, branch `v2`) and tell Claude Code (in Antigravity):
> **"Read VISOR_V3_BUILD_PROMPT.md completely and execute it end to end, autonomously, starting with Stage 0.
> Don't stop until Stage 14 is done. If you stop for any reason, continue from PROGRESS.md."**

---

## 0. Your role and how you must work

You are continuing **V.I.S.O.R. (Vision-Informed Sorting via Outcome Reasoning)** for CodeRed26 (Track 4, PS-1,
"World Model Based Robotic Sorting"). v1 (SO-ARM100 sim) and v2 (SO-101 twin, real-arm path on Mock, upgrades A/C/E,
Mission Control v1) are complete and honestly documented in this repo. v3 must:

1. **Fix every known v2 weakness** (listed in §1.3) — above all, planning latency and the lag in the app.
2. **Fine-tune the system round after round** until it is as strong as we can make it, and make the world-model
   planner **at least match, ideally beat, the scripted controller** — measured honestly.
3. **Rebuild Mission Control into an industry-grade, buttery-smooth, MuJoCo-fidelity app** with deep, scroll-rich
   detail — something a robotics company would ship.
4. Keep the real-arm path ready so the physical SO-101 demo can run the moment hardware is assembled.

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

**Additional rules for v3:**

8. **Protect v1 and v2.** First commit everything outstanding on `v2` (including `assets/print/` and
   `scripts/make_task_printables.py`), tag it `v2-final`, and **push the `v2` branch and the tag to `origin`**. Then
   create branch `v3` from it. Never modify `results/v1/` or `results/v2/`; v3 writes to `results/v3/`, checkpoints to
   `checkpoints/v3/` and `checkpoints/frozen/v3/`.
9. **Seeds.** Never reuse a used test seed. Already used for tests: 900000+ (v1), 950000+ and 970000+ (v2).
   Validation: 850000+ (14 standard-mix scenes), 960000+ (disturbance validation) — reuse freely.
   Add a **larger validation set 990000+** (60 scenes: 10 per condition) to reduce noise in model selection.
   **v3 test seeds: 980000+ (generalization/ablation) and 985000+ (disturbance), used exactly once, after the Stage 12
   freeze.**
10. **Hardware safety is absolute.** Same rules as v2: every real command through `RealSafety`, `--real` + typed
    confirmation, shadow mode first, nothing hardware-facing in tests or training, Mock backends for everything.
11. **Read before you change.** Before Stage 1, read `README.md`, `FINAL_SUMMARY.md`, `DECISIONS.md`, `PROGRESS.md`,
    `HARDWARE_TODO.md`, `results/v2/summary.json`, `results/v2/upgrades.csv`, and all code under `visor/`,
    `visor/app/`, `scripts/`. Reuse what works; replace what does not.
12. **Measure, don't guess.** Every performance claim comes from a profiler or benchmark script whose output is saved in
    `results/v3/perf/`. Every UI claim comes from an automated screenshot or trace saved in `docs/images/v3/`.
13. **Think, critique, improve.** After each major stage, write a short self-review in `results/v3/reviews/stage_N.md`:
    what is weak, what a senior robotics engineer or senior product designer would criticise, and what you changed in
    response. Do at least one improvement pass driven by that review before committing the stage.
14. The machine is **Windows** (repo on `V:\`). Everything must run on Windows first (PowerShell, `.bat` launchers),
    and also work on macOS/Linux.

---

## 1. Context

### 1.1 Challenge requirements (unchanged)
Learned action-conditioned world model whose predictions drive action choice; loop observe → candidates → predict →
score → execute short segment → re-observe → replan; cube/bin order inferred from observation; 25 generalization
trials (layout, lighting, surface, base relocation, combined); 10 paired ablation scenes (full vs prediction-disabled,
same action budget); prediction evidence (correct and incorrect); training evidence; per-condition cube accuracy, full
success, completion time, retries, e-stops, planning latency; freeze before scoring; safety. Scoring: autonomous
sorting 25 (standard-scene success), generalization 25, world-model use 25 (prediction quality 10, traceable effect on
action choice 10, honest ablation 5), engineering & reproducibility 15, technical explanation 10. The judges confirmed
**no leader arm is needed** (sim-trained model transferred to the real follower).

### 1.2 v2 frozen results (numbers to beat — `results/v2/summary.json`, SO-101 twin, same 25 test scenes)
| Method | Full | Cubes |
|---|---|---|
| Scripted controller | 23/25 | 71/75 |
| Flat-MLP planner (trained on more data) | 21/25 | 69/75 |
| **v2 full system (object-centric + A/C/E)** | 17/25 | 64/75 |
| v1 method on SO-101 | 15/25 | 59/75 |
| Prediction disabled | 0/25 | 1/75 |
Per condition (v2 full): standard 4/5, layout 2/5, lighting 5/5, surface 3/5, base relocation 3/3, combined 0/2.
Ablation 22/30 vs 0/30 cubes. Disturbances 16/24 (scripted 21/24); **wrong_bin 0/3**, push_mid_grasp 1/3.
Latency **~600 ms mean, ~1080 ms p95** (target was 120/250). Mock hardware 6/10.

### 1.3 Known v2 weaknesses — every one must be addressed in v3
1. **Planning latency ~600 ms (seen up to 2.5 s in the app)** → the arm pauses between chunks; the app is laggy.
2. **Mission Control lags**: the simulation and camera do not run smoothly; the UI looks generic.
3. **Model choice is unfair/unsettled:** flat MLP (21/25) was trained on more data than the chosen object-centric
   model (17/25). Re-decide on a larger validation set with both trained on identical data.
4. World-model planner **below the scripted controller** on generalization and disturbances.
5. **wrong_bin 0/3** (no "pick out of a bin" capability), layout 2/5, combined 0/2, push_mid_grasp 1/3.
6. sysID-randomized retraining **not done**; upgrade J (IK table) cut latency but lost 2 sorts; B off; D, G, H not
   built; F (self-reset) unreliable.
7. Prediction error closed-loop +16 ≈ 14.6 mm (perception-limited).
8. Nothing run on physical hardware yet (keep the path ready; not fixable in this build).

---

## 2. Target architecture for v3 (performance-first)

```
┌──────────────────────── Process A: SIM / ROBOT RUNTIME (real-time) ─────────────────────────┐
│ physics thread: MuJoCo step at 500 Hz, real-time factor locked to 1.0 (or Robot backend)     │
│ control thread: 20 Hz chunk executor + RealSafety, never blocks on planning                   │
│ state publisher: body poses / joints / contacts at 60 Hz → shared memory ring + ZeroMQ PUB    │
└──────────────────────────────────────────────────────────────────────────────────────────────┘
┌──── Process B: RENDER / CAMERA ─────┐   ┌──── Process C: PLANNER (pipelined) ───────────────┐
│ own MjData copy synced from A       │   │ perception → candidates → batched WM → score       │
│ offscreen overhead + wrist render   │   │ plans decision k+1 WHILE chunk k executes, from    │
│ 30 fps, SIMD JPEG (simplejpeg/turbo)│   │ predicted state at +8; swaps in on arrival          │
│ latest-frame-only (drop stale)      │   │ (re-plans immediately on surprise)                  │
└─────────────────────────────────────┘   └────────────────────────────────────────────────────┘
                ▼ ZeroMQ / shared memory                     ▼
┌──────────── Process D: GATEWAY (FastAPI + binary WebSocket, msgpack) ────────────────────────┐
│ fan-out with per-client rate limits: poses 60 Hz, joints 60 Hz, decisions on change,          │
│ frames 30 fps (binary JPEG), charts decimated; backpressure: drop, never queue                │
└──────────────────────────────────────────────────────────────────────────────────────────────┘
                ▼
┌──────────── Frontend: React + TS + three.js (react-three-fiber) ─────────────────────────────┐
│ Web Worker decodes msgpack; zustand store with transient (ref) updates — no React re-render   │
│ per message; three.js reads refs in useFrame with interpolation; uPlot on ring buffers;       │
│ createImageBitmap for frames; virtualized tables; 60 fps budget                               │
└──────────────────────────────────────────────────────────────────────────────────────────────┘
```

**Performance budgets (all measured, all saved in `results/v3/perf/`):**
| Metric | Target |
|---|---|
| Planner decision latency, single process | mean ≤ 100 ms, p95 ≤ 200 ms |
| Visible pause between chunks (pipelined) | ≤ 1 control step (50 ms) at p95 |
| Sim real-time factor while app is running | ≥ 0.98 |
| Camera stream in app | ≥ 28 fps overhead, ≥ 25 fps wrist, < 100 ms glass-to-glass |
| UI frame rate (twin + all overlays, 1080p) | ≥ 58 fps median, ≥ 45 fps p5 |
| Telemetry delay (sim → screen) | < 50 ms p95 |
| Control-loop jitter | < 5 ms p95 |
| 30-minute soak | no memory growth > 10 %, no dropped connection, no console errors |

---

## 3. Stage 0 — Safeguard, branch, baseline profiling

1. Commit outstanding v2 files, tag `v2-final`, push `v2` + tag to `origin`; create `v3`.
2. Install additions: `pyzmq`, `simplejpeg` (fallback `turbojpeg`/`opencv`), `onnxruntime`, `py-spy`,
   `line_profiler`, `playwright` (+ `playwright install chromium`), `msgpack`, `numba` (optional, for IK).
   Frontend: keep Vite/React/TS/r3f; add `zustand`, `@react-three/drei`, `@react-three/postprocessing`, `uplot`,
   `@tanstack/react-virtual`, `dockview` (or `flexlayout-react`), `cmdk`, `sonner`, `lucide-react`, Tailwind +
   Radix primitives (shadcn/ui style), `framer-motion`, `msgpackr`. Pin all versions.
3. **Baseline profile** (save to `results/v3/perf/baseline/`): `py-spy record` of 3 sim episodes; per-stage timing of a
   decision (perception, candidate generation, IK, WM forward, scoring, safety, logging, telemetry publish); app
   metrics with Playwright + Chrome tracing (fps, long tasks, WS message rate, frame rate of camera views), sim
   real-time factor with the app open. Write `results/v3/perf/baseline/BOTTLENECKS.md` ranking the causes of the
   lag with evidence.

**Acceptance:** branch/tag pushed; baseline numbers and a ranked bottleneck list exist.
**Fallback:** if push fails (credentials), commit locally, record it, continue; add the push command to `FINAL_SUMMARY.md`.

---

## 4. Stage 1 — Planner speed (latency ≤ 100 ms mean)

Apply in order, measuring after each (table in `results/v3/perf/latency_steps.csv`):
1. `torch.set_num_threads(1)` + `torch.inference_mode()` in the planner process (tiny models are slower multi-threaded).
2. **Fuse the ensemble:** stack the 5 members' weights and run them as one batched model (`torch.func.stack_module_state`
   + `vmap`, or a custom batched layer); then export to **ONNX Runtime** (single-thread session, fixed batch sizes
   48/16, `ORT_ENABLE_ALL`). Verify outputs match PyTorch within 1e-4.
3. **Vectorized IK:** batch damped-least-squares across all candidates at once (NumPy/Numba), warm starts from the
   nearest cached solution. **Fix upgrade J:** use the precomputed IK table only as the *seed*, then 1–3 refinement
   iterations to full accuracy; prove on validation it no longer loses sorts.
4. **Cheap pre-filter:** reject candidates with infeasible IK, geofence violations or obvious collisions before the WM.
5. Profile again; remove remaining hot spots (Python loops in scoring, JSON logging on the hot path → move logging to
   a background writer thread, deep copies, per-call allocations).
6. **Pipelining:** while chunk *k* executes (0.4 s), plan decision *k+1* from the world model's predicted state at +8;
   when chunk *k* finishes, validate the plan against the fresh observation (surprise check) and either execute
   immediately or re-plan. Report how often the pipelined plan was used vs discarded.

**Acceptance:** mean ≤ 100 ms, p95 ≤ 200 ms single process; validation success not lower than before (14-scene set,
same seeds); visible inter-chunk pause ≤ 50 ms p95 in sim.
**Fallback:** if ONNX export breaks on attention ops, use TorchScript + fused ensemble; if still slow, reduce
candidates 48 → 32 with smarter proposals and record the accuracy impact.

---

## 5. Stage 2 — Smooth runtime: multi-process sim, cameras, gateway

Implement the §2 architecture:
1. **Runtime process (A):** physics at 500 Hz locked to wall-clock (real-time factor 1.0, with a "fast" mode for
   batch evaluation), 20 Hz control executor that never waits for the planner, state published at 60 Hz (shared memory
   ring + ZeroMQ PUB). Same interface for `MockRobot`/`SO101Robot`.
2. **Render process (B):** its own `MjModel/MjData`, synced from published `qpos/qvel`; offscreen overhead + wrist
   rendering at 30 fps; SIMD JPEG encode (quality 80); latest-frame-only queue; resolution configurable
   (default 960×720 overhead, 480×360 wrist for the UI; planner still receives its native resolution).
3. **Planner process (C):** pipelined planner from Stage 1, receives observations, publishes decisions.
4. **Gateway (D):** FastAPI + binary WebSocket (msgpack); per-topic rate limits and **drop-oldest backpressure**;
   separate channels for frames vs telemetry; MJPEG HTTP endpoint as a fallback for camera views.
5. Clean shutdown (Ctrl+C, window close), crash isolation (a planner crash never freezes the sim; the safety layer
   holds the arm), auto-reconnect in the UI.
6. Benchmark script `scripts/bench_runtime.py` (headless): real-time factor, frame rates, telemetry delay, jitter.

**Acceptance:** budgets from §2 met for real-time factor, camera fps, telemetry delay, jitter (headless benchmark +
Playwright measurement).
**Fallback:** if shared memory is problematic on Windows, use ZeroMQ only; if multiprocessing render contexts fail on
Windows, render in a dedicated thread with its own `MjData` and GL context.

---

## 6. Stage 3 — Fair model selection and stronger training

1. **Same data for both models:** retrain object-centric and flat-MLP ensembles on identical data (expert + all
   on-policy rounds), same budget per member. Also try: object-centric width 128 / 3 layers, and **ensemble
   distillation** (train a single fast student on the ensemble's mean and variance) for latency.
2. **sysID-randomized retraining (missing from v2):** regenerate data with actuator randomization ±20 % around
   `calib/sysid.yaml`, latency 0–100 ms, joint offsets ±1.5°, camera pose/intrinsics jitter, colour/exposure jitter.
3. **Perception-aware inputs (upgrade G, missing in v2):** per-cube observation age + visibility in cube tokens;
   train with a fitted perception-noise model (staleness included).
4. **Hindsight surprise replay (upgrade H, missing in v2):** up-weight large-error windows ×3.
5. Select the planner model (object-centric vs flat vs distilled student, with A/C/E) on the **60-scene validation set
   (990000+)** plus the 14-scene set; tie-break on latency. Record the full table in `results/v3/model_selection.csv`.

**Acceptance:** selection made on validation only, with a table; held-out world-model metrics (moving-cube error at
+8/+16/+32, AUROCs, uncertainty–error ρ, parameter counts) in `results/v3/world_model_eval.json`.
**Fallback:** if retraining exceeds 60 min per round on CPU, cap epochs/time per member and record it.

---

## 7. Stage 4 — Make the world-model planner beat the scripted controller (honestly)

Implement, measure on validation each (on/off), keep only what helps (`results/v3/upgrades_v3.csv`):

**P1. Expert-prior proposals.** Add the scripted controller's next chunk (and 2 perturbations of it) as candidates.
The **world model still chooses** among all candidates; the prediction-disabled baseline gets the *same* candidate set
(it picks at random), so the ablation stays fair. Report how often the expert proposal was chosen vs overridden and
*why* (score terms). Goal: never worse than the expert, better when the world model sees a risk the rule misses.

**P2. Pick-from-bin primitive.** New candidate kinds: descend into a bin, grasp a cube inside it, lift clear of the
walls (collision-aware approach heights). Fixes `wrong_bin` 0/3. The scripted controller gets the same capability for
fairness.

**P3. Approach diversity at the workspace edge.** For layout failures: approach-yaw sweep, wrist-roll alternatives,
pre-grasp "nudge" action (push a cube 2–3 cm inward when it sits at the reachable edge), feasibility-aware ordering.

**P4. Information-gain active perception (upgrade D, missing in v2).** `look` when expected uncertainty reduction
outweighs time cost; identical rule in all modes.

**P5. Value head + 2-step beam (revisit B).** Retrain the value head on the larger v3 data; 2-step beam (8×8) now
affordable thanks to Stage 1 speed. Keep only if validation improves.

**P6. Recovery after disturbance.** When surprise fires during a grasp, add "re-centre over the cube's new position"
candidates and boost P(grasp) recompute; target `push_mid_grasp`.

**P7. Self-reset (fix F).** With P2 working, make un-sort reliable in sim (pick from bins → scatter); needed for
unattended practice on hardware.

**Acceptance:** each upgrade measured; validation (60 + 14 scenes) and disturbance validation (960000+) improved over
v2's frozen configuration; target ≥ scripted on validation (report honestly if not reached).
**Fallback:** if an upgrade cannot be made to help within its time box, switch it off and document it.

---

## 8. Stage 5 — Iterative fine-tuning loop ("make it perfect")

Run `scripts/improve_round.py` rounds (extend v2's):
1. Validate on 990000+ (60), 850000+ (14), 960000+ (disturbance), Mock-hardware (10).
2. Auto failure report per round (`results/v3/rounds/round_N/failures.md`) with categories, decision logs and
   **Mission Control screenshots/clips of the critical step** (use the replay API + Playwright).
3. One hypothesis → one change (data, model, planner weights, candidate generator, perception, upgrade parameter) →
   retrain if needed (on-policy DAgger round with the current planner + surprise replay).
4. Accept only if validation improves (or equal with lower latency) and no category regresses by > 1 episode.
5. Bayesian/random sweeps allowed inside rounds (planner weights, candidate mix, CEM iterations, beam width, horizon,
   surprise alpha, value weight) — validation only, ≤ 1 h CPU per sweep.
6. **Stop** after 10 rounds, or 3 rounds without improvement, or validation ≥ 95 % full success on the 60-scene set,
   ≥ scripted on disturbances, and latency within budget.

**Acceptance:** ≥ 4 rounds logged; `results/v3/rounds/progress.png` (success, cubes, latency per round).
**Fallback:** if rounds are slow, run validation episodes in parallel in "fast" mode (no real-time lock), but report
latency only from single-process runs.

---

## 9. Stage 6 — Mission Control v3: design direction and design system

**Direction:** *aerospace mission control meets the MuJoCo viewer.* Dark, precise, information-dense but calm.
Think SpaceX/Anduril ops consoles + Foxglove Studio + the MuJoCo simulate UI. Not a generic admin dashboard.

**Design system (`visor/app/frontend/src/design/`), documented in `docs/DESIGN_SYSTEM.md`:**
- Tokens: background layers (#0A0C10 base, #11151B panels, #171C24 raised), hairline borders (#232A35), text
  (#E6EAF0 / #9AA4B2 / #5D6776), one accent (electric cyan #3BC8FF) for interaction/focus, semantic status
  (ok #3DDC97, warn #F5B942, danger #FF4D5E). **Red/green/blue are reserved for cubes/bins** (exact sim colours).
- Type: Inter (UI) + JetBrains Mono (numbers, telemetry, code), tabular figures everywhere numbers change.
- 4/8 px grid, 6 px radii, subtle 1 px inner highlights, no heavy shadows; motion 120–200 ms ease-out, no gratuitous
  animation; numbers animate with tweening only when meaningful.
- Components (shadcn/Radix style): panels with header actions, segmented controls, toggles, sliders, stat tiles,
  sparkline tiles, data tables (virtualized, sortable, sticky headers), badges, tooltips, toasts (sonner), command
  palette (cmdk, Ctrl+K), keyboard-shortcut overlay (?), context menus, status bar.
- Accessibility: contrast ≥ 4.5:1 for text, focus rings, full keyboard operation, reduced-motion support.

**Acceptance:** design system implemented and documented with a living style-guide page (`/styleguide`), screenshot
saved.

---

## 10. Stage 7 — Mission Control v3: the 3-D twin at MuJoCo fidelity

1. **Exact geometry from MuJoCo:** write `visor/app/export_scene.py` that walks `MjModel` and exports every visual geom
   (meshes, boxes, cylinders, capsules, planes) with its material/colour into **glTF (.glb)** + a body→geom mapping.
   The browser twin then shows *exactly* the MuJoCo scene (SO-101, table, bins, cubes, markers, cameras).
2. **Pose streaming:** stream `xpos/xquat` of all bodies at 60 Hz; the frontend interpolates between samples
   (render one sample behind) so motion is perfectly smooth even with jitter.
3. **Rendering quality:** physically based materials, soft shadows (PCSS or contact shadows), a reflective checker
   floor like the MuJoCo viewer, subtle ambient occlusion, tone mapping, optional bloom for highlights, MSAA/FXAA;
   adaptive quality (auto-drop effects if fps < 50).
4. **MuJoCo-viewer-style visualization flags** (toggle panel, keyboard shortcuts like MuJoCo): contact points,
   contact force arrows, body frames, joint axes, centre of mass, sites, actuator effort heat on links, collision
   geometry, transparency, wireframe, camera frustums, workspace ring, geofence volume, table-plane grid, shadows.
5. **World-model overlays:** ghost arms for the top-k imagined futures (instanced, fading by rank), imagined cube
   paths as glowing ribbons coloured by score (chosen = white), uncertainty ellipsoids, predicted vs actual "error
   rays" after each chunk, a red pulse ring on surprise, stall indicator, sorted/unsorted badges above cubes.
6. **Camera controls:** orbit/pan/zoom, presets (front, top, side, gripper-follow, overhead-camera POV, wrist POV),
   smooth camera transitions, picture-in-picture camera views, double-click to focus a body.
7. **Level-of-detail as you zoom ("details as I scroll"):** zooming in progressively reveals detail — far: arm,
   objects, futures; mid: joint angle labels and servo load bars on each joint; near: per-servo callouts (position,
   command, load, current, temperature), contact force values, frame axes, IK target markers, grasp site, jaw gap in mm.
8. **Real mode:** real arm pose solid, sim twin's expected pose as a translucent overlay, divergence heat on links.

**Acceptance:** side-by-side screenshot of the MuJoCo viewer and the app twin from the same camera angle
(`docs/images/v3/twin_vs_mujoco.png`) showing matching geometry; ≥ 58 fps median with all overlays at 1080p
(Playwright + tracing); LOD levels captured in screenshots.
**Fallback:** if glTF export of a geom type fails, generate the primitive in three.js from geom size; if performance
drops, enable adaptive quality.

---

## 11. Stage 8 — Mission Control v3: workspaces, deep scroll inspector and present mode

**App shell:** left nav rail with workspaces, top command bar (source, scenario, seed, mode, speed, run controls,
connection status, always-visible **E-STOP**), bottom status bar (sim time, RTF, fps, latency, checkpoint, git commit),
dockable panels (dockview) with saved layouts per workspace, Ctrl+K command palette, `?` shortcut sheet.

**Workspaces:**
1. **Operate** — twin (large), overhead + wrist cameras, decision summary, surprise meter, run controls.
2. **Twin** — full-screen 3-D with visualization flags and LOD (Stage 7).
3. **Planner** — decision inspector: all candidates (virtualized table), ghost-future gallery (thumbnail per top
   candidate), score-term waterfall chosen vs runner-up, reason string, expert-proposal override indicator, beam tree
   view, value estimate, history of decisions with filters.
4. **World model** — prediction vs reality per cube (+8/+16), error over time, uncertainty vs error scatter (live),
   event probabilities timeline, contact-type (touch) classifier output, conformal thresholds per phase.
5. **Telemetry** — MuJoCo-style **Joint** and **Control** sections: one row per joint with live slider-style gauges
   (position, command, velocity, effort/load, current, temperature, limits), sparkline per signal, synchronized
   uPlot charts with zoom/pan and crosshair, signal browser (search any signal, drag onto a chart).
6. **Perception** — overhead image with segmentation masks, detections, IDs, observation age, colour-calibration
   histograms, held-cube logic state, active-perception decisions.
7. **Safety** — every safety rule with status lights, recent refusals, limits, watchdog, e-stop history.
8. **Hardware & calibration** — robot connection, servo table (ID, voltage, temperature, load), calibration tools with
   step-by-step wizards and residual plots, shadow/slow/real gating state.
9. **Replay** — run browser (search/filter by condition, outcome, seed), timeline scrubber with event markers,
   playback speed 0.25×–8×, step-by-step, A/B compare two runs side by side, export clip (MP4/GIF) of a time range.
10. **Results** — v1/v2/v3 comparison tables, per-condition charts, ablation pairs, disturbance suite, upgrade table,
    improvement rounds, latency budgets — all from `results/`.
11. **Present (for judges)** — a **scroll-driven story page**: as you scroll, a pinned live 3-D twin transitions through
    the pipeline — scene → perception overlay → candidates appear → imagined futures fan out → scoring → execution →
    surprise → replan → results — each section with crisp copy, live numbers and the real logged data (scrollytelling,
    smooth, 60 fps). This is the "so much detail as I scroll" showpiece.

**Deep scroll inspector (right sidebar, every workspace):** a long, smooth-scrolling inspector like MuJoCo's side
panels, with collapsible sections: Overview · Episode · Scene objects · Joints · Actuators/Servos · Contacts ·
Perception · World model · Planner · Surprise · Safety · Calibration · Performance · Logs. Every value live, monospace,
tabular; clicking any item highlights it in the 3-D twin; sections remember their open state.

**Acceptance:** all workspaces implemented; every interaction works with mouse and keyboard; Playwright e2e suite
(`tests/e2e/`) starts a sim run, switches every workspace, scrubs replay, exports a clip, triggers e-stop — passes.
**Fallback:** if dockview causes issues, use a fixed grid layout per workspace with resizable splits.

---

## 12. Stage 9 — UI quality loop (industry grade)

Repeat **at least 3 times**:
1. Capture screenshots of every workspace at 1920×1080, 2560×1440 and 1366×768 (Playwright), plus a 20 s screen
   recording of Operate and Present.
2. Critique against this checklist and write `results/v3/reviews/ui_round_N.md`: alignment to the 8 px grid, consistent
   spacing and typography, hierarchy (is the most important thing obvious in 2 s?), information density without
   clutter, contrast, empty/loading/error states, no layout shift, no overflowing text, smooth motion, nothing generic
   or "template-looking", colour discipline (accent only for interaction; RGB only for cubes), every number has units.
3. Fix every issue found; re-measure performance (budgets must still hold).

**Acceptance:** 3 review rounds documented with before/after screenshots in `docs/images/v3/ui_rounds/`.

---

## 13. Stage 10 — Performance verification and soak test

1. Re-run `scripts/bench_runtime.py` and the Playwright performance suite; compare with the Stage 0 baseline in
   `results/v3/perf/BEFORE_AFTER.md` (table + charts).
2. **30-minute soak:** continuous random episodes with the app open (Operate workspace) → memory, fps, RTF, latency
   over time; no leaks, no disconnects, no console errors.
3. Low-end check: throttle CPU 4× in Chrome DevTools protocol; the app must stay usable (≥ 30 fps with adaptive
   quality).

**Acceptance:** every §2 budget met (or honestly reported with the reason); soak passes.
**Fallback:** if a budget cannot be met, apply adaptive degradation (lower render resolution, fewer ghost arms,
decimated charts) and report the trade-off.

---

## 14. Stage 11 — Real-arm readiness refresh (Mock-verified)

1. Port the v3 runtime (multi-process, pipelined planner) to the real path: `SO101Robot` in the runtime process,
   `USBCamera` in the render/camera process, same gateway — no code differences except the backend flag.
2. Re-run on Mock: shadow → slow → normal; collect 20 Mock episodes; fine-tune (v2's K comparison) with v3 models;
   Mock evaluation (10 episodes).
3. Update `HARDWARE_TODO.md` (first power-on → calibration wizards in the app → shadow → slow → normal → real data
   collection with self-reset → real fine-tuning → real evaluation protocol) and make every step launchable from the
   Hardware workspace.

**Acceptance:** real path runs end-to-end on Mock through the v3 runtime and app; Mock 10-episode result recorded.
**Fallback:** none for safety-related parts.

---

## 15. Stage 12 — Freeze and evaluate v3

1. Freeze checkpoints + config + git commit → `results/v3/freeze.json`. No changes after this point.
2. Test on fresh seeds **980000+**: 25 generalization trials (5 standard, 5 layout, 5 lighting, 5 surface, 3 base
   relocation, 2 combined), 10 paired ablation scenes (full vs prediction-disabled, same candidate set incl. expert
   proposals, same budget), plus scripted controller, v2 frozen system, and flat/OC alternatives on the same scenes.
3. Disturbance test on **985000+**: 8 types × 3 scenes; full vs scripted vs prediction-disabled.
4. No-recalibration protocol (5 scenes); Mock-hardware test (10 episodes).
5. Report per condition: cube accuracy, full success, completion time, retries, e-stops/safety holds, surprises,
   stalls, expert-proposal usage, planning latency (mean/p95, single-process). Paired statistics (bootstrap CIs, sign
   tests). Files: `results/v3/eval_trials.csv`, `ablation.csv`, `disturbance.csv`, `summary.json`, plots.
6. Prediction evidence v3 (≥ 200 decisions, correct and incorrect examples, true vs perceived state).

**Acceptance:** all files exist; every number comes from these runs.
**Fallback:** none — report failures honestly.

---

## 16. Stage 13 — Reports and docs

- `outputs/report_v3.html` (self-contained): v3 summary; v1 vs v2 vs v3 tables; architecture diagram of the
  multi-process runtime; latency and smoothness before/after; model selection; upgrades P1–P7 with effects;
  improvement rounds; disturbance suite; ablations with CIs; prediction evidence; training evidence (objective, action
  representation, normalization, horizons, parameter counts, held-out errors); Mission Control gallery; limitations
  stated plainly; hardware plan.
- Update `README.md` (v3 first, then v2/v1), `PITCH_NOTES.md` (2-minute pitch + 25 judge questions incl. "why does the
  expert proposal not make this a scripted system?", "how do you know predictions changed the action?", latency,
  safety, sim-to-real), `DECISIONS.md`, `PROGRESS.md`, `HARDWARE_TODO.md`, `docs/DESIGN_SYSTEM.md`,
  `docs/ARCHITECTURE_V3.md`.

---

## 17. Stage 14 — Final launch (do this yourself, at the end)

1. `scripts/launch_v3.py` + `launch_v3.bat` (Windows double-click) + `.sh`: starts runtime, render, planner and
   gateway processes, opens Mission Control as a native window (pywebview; `--browser` fallback), with clean shutdown.
2. Record demo videos (Playwright screen capture of the app, 1080p60 where possible):
   `outputs/demo_v3_operate.mp4` (combined scene, full run in Operate), `outputs/demo_v3_present.mp4` (scrolling the
   Present story), `outputs/demo_v3_disturbance.mp4` (push mid-grasp → surprise → recovery), `outputs/demo_v3_twin.mp4`
   (Twin workspace: visualization flags + LOD zoom).
3. **Launch and leave running:** Mission Control in the **Operate** workspace running a live random `combined` scene;
   the native MuJoCo viewer on another scene; open `outputs/report_v3.html`.
4. **Final summary:** print and write `FINAL_SUMMARY.md` — what was built, v3 vs v2 vs v1 numbers, latency and
   smoothness before/after, budgets met or missed, upgrades kept/dropped and why, fallbacks used, known limitations,
   and the exact next steps for the physical SO-101.

---

## 18. Priorities if time runs short

1. Stage 0 → Stage 1 (latency) → Stage 2 (smooth runtime) → Stage 7 core (MuJoCo-fidelity twin + interpolation) →
   Stage 6 design system → Stage 8 Operate + Planner + Telemetry + Replay workspaces.
2. Stage 3 (fair model selection) → Stage 4 P1, P2, P6 → Stage 5 rounds → Stage 12 freeze/eval → Stage 14 launch.
3. Then: Present mode, remaining workspaces, UI quality loop, P3–P5, P7, soak test, Stage 11.

Begin now with Stage 0. Remember: no questions — decide, document, measure, critique, improve, commit, continue.
