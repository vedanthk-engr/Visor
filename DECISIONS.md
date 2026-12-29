# Decisions log

One line each: decision — why.

- OS: Windows 11 (win32), Python 3.12.10, RTX 4050 laptop GPU present — recorded per Stage 0.
- venv via `python -m venv .venv` (uv not installed) — spec fallback.
- MuJoCo 4.1.0 (latest available on PyPI, spec said "latest 3.x") — newest release; API used (Renderer, viewer, mj_jacSite, mj_getState) is unchanged.
- Arm: `trs_so_arm100` from MuJoCo Menagerie, fetched with a sparse clone (full clone was >650 MB and slow) and copied to `assets/so_arm100/` — self-contained project.
- Added to the arm MJCF: `grasp_site` (between the jaws), `wrist_cam`, magenta `calib_marker` (visual only) on the wrist — needed for IK, wrist view and wiggle calibration.
- World frame: table top at z=0, table centred at origin; nominal arm base at (0, 0.22) facing -y — "back-centre" of the table.
- Overhead camera at (0, 0.075, 0.52), fovy 58, 640x480 → ~1.1 mm/pixel at the table — whole workspace visible.
- Top-down grasps are only kinematically feasible for r ≈ 0.14–0.26 m from the base axis and ≤ ~7 cm above grasp height (wrist-pitch limit 1.66 rad) — measured with an IK sweep; object placement restricted to that annulus, hover 5 cm, carry at grasp-site z=0.075 m.
- IK = DLS on position + top-down orientation, multi-start; a position-priority (tilted gripper) fallback is used only for tall lifts — keeps grasps top-down while still allowing a 10 cm lift.
- Real friction grasp (no weld): scripted test lifts the cube ≥10 cm and holds 2 s in 10/10 tries, so the simplified-grasp fallback is NOT used (kept in code, disabled).
- Grasp-site height 0.020 m (fingertips ~5 mm above table) — satisfies the "tip ≥ table+5 mm" safety rule; still 10/10 grasps.
- Observation/park pose = arm folded upright (q=[0,-3.15,1.41,0.45,-1.57,open]) — the nominal home pose sits right over the centre bin and occludes it.
- Bins: static bodies with coloured walls and grey floor; cube colours saturated, bin walls darker — perception separates them by shape (ring vs blob) and depth.
- PyTorch CPU build (2.x+cpu) — the CUDA wheel download stalled; the models are small (0.2–0.3 M params), so CPU training fits the time budget.
- Perception sees a noisy sensor (depth σ 1.5 mm, RGB σ 3) and uses median / percentile statistics of the cube top face — `max()` of noisy depth biased cube height by +4 mm.
- A held cube's position comes from forward kinematics (not the camera blob) — the gripper occludes the cube and blending lagged; held = jaw commanded closed but blocked open + nearest cube (with a prior on the last held cube).
- Joint-space action chunks start from the last commanded target and use a constant-velocity profile with ease-out — restarting a smoothstep every 8 steps made motion very slow.
- Jaw commands are snapped to open/closed in every chunk — carrying used the measured jaw angle, which slowly released the cube.
- Event heads trained with positive-weighted BCE; at inference the logits are corrected by −log(pos_weight) — otherwise P(collision) was strongly over-estimated (0.64 for a descend that does not collide, checked by executing it from a snapshot).
- Scorer uses a dead-zone on predicted flags (<0.3 → 0, >0.8 → 1) — small hallucinated "in-bin" probabilities otherwise outweighed geometric progress.
- Candidates are phase-relevant (e.g. place only near a bin while holding, descend only when above a cube) plus a commitment bonus for continuing with the same cube — without it the planner thrashed between targets.
- Active perception rule (identical in all modes, including baselines): a cube unseen ≥10 observations, or unseen after a failed grasp → fold arm out of view, look, return to a fixed work pose — the planner otherwise acted on stale memory.
- Scripted baseline gets `recover_from_hover` (re-approach when stuck hovering) — it is a baseline, so it should be reasonably strong; the data-collection expert does not use it.
- Model choice for planning made on VALIDATION episodes (object-centric won); the object-centric ensemble took ~30 min to train on CPU — over the 20-min target; later rounds cap each member at 3.5 min.
- DAgger-style round: run the planner (20 % random candidates) on fresh training-range seeds (200000+), record its own experience in the expert-data format, retrain on expert + on-policy data — the planner drives the arm into states the expert never visits (hover loops, near-wall grasps).
- Each data source is split by episode separately (stratified by condition) — adding on-policy data never moves an expert episode across splits; test metrics are reported overall and per source.
- Prediction evidence uses simulator snapshots: from the same state several imagined candidates are actually executed and compared with their predictions (validation-range seeds 870000+, never test seeds).
- Scorer: a cube counts as sorted only if the predicted in-bin flag is confident AND the model's predicted cube position is inside its matching bin (gate 3.5–5.5 cm from the bin centre) — validation episode 850100 failed because the planner placed a red cube into the green bin on its way past (the flag was hallucinated for a state that never occurs in the expert data).
- Candidates: release-while-holding only near a bin; descend only while above grasp height — off-bin releases are just drops, and descend at grasp height is a no-op that stalled the planner.
- Perception: the held cube keeps its identity while the jaw stays blocked — re-association by distance swapped identities when carrying one cube over another.
- These three fixes were found and checked on the 14 validation seeds (850000+) only: 7/14 -> 13/14 full success; tuning stopped there to avoid over-fitting the validation set. Test seeds (900000+) untouched.
- IK warm start from the nearest recent solution (feasible or not) — candidate variants differ by ~1 cm; planning latency 317 -> 167 ms mean single-process (p95 346 ms); validation unchanged (13/14).

## v2

- Branch `v2`; v1 results moved to `results/v1/`, v1 frozen weights to `checkpoints/frozen/v1/` (copies of the v1 working checkpoints in `checkpoints/v1/`) — rule 8, v1 numbers are never rewritten.
- Environment (v2): Windows 11 Home 10.0.26300, Python 3.12.10, 12 logical CPUs, RTX 4050 laptop GPU (unused: CPU torch 2.15 as in v1), Node.js 24.14 / npm 11.9 present.
- LeRobot pinned to 0.7.1 and installed with `--no-deps` (+ rustypot, draccus, huggingface_hub, …): the full install would add opencv-python-headless 4.14 next to opencv 5.1 (two `cv2` packages) and torchvision. `lerobot.robots.so_follower.SO101Follower` and the Feetech bus import fine. The vendored-driver fallback was not needed.
- LeRobot 0.7.1 talks to STS3215 servos through rustypot; register names used: present_position/velocity/load/current/temperature/voltage, torque_limit, acceleration, torque_enable.
- `.gitignore`: `checkpoints/*` + `!checkpoints/frozen/` — the old `checkpoints/` + negation never re-included frozen weights, so v1 frozen weights were not in git; frozen weights (a few MB) are now committed.
- `tests/grasp_test.py` passed world-frame cube positions to the base-frame IK (written before v1 moved IK into the base frame) → 0/10 with 54 mm IK error. Fixed the test (world→base), not the code: 10/10.
- v1 smoke check: frozen v1 checkpoint `776b04208756dd96` reproduces validation seeds 850000 (success 3/3) and 850400 (fail 2/3), identical to `results/v1/val_run_20261214_030650_val.json`.
- Data collection with 10 workers ran out of RAM (15 GB machine, ~27 GB commit already used by other apps): 239/300 workers died with MemoryError. Collection is resumable (existing episode files are skipped); rerun with 4 workers. Parallel jobs in v2 default to 4 workers.
- Data collection is memory-bound, not CPU-bound: `import mujoco` ≈ 390 MB, a scene with full-resolution SO-101 meshes ≈ 290 MB, each offscreen renderer ≈ 200 MB. Fixes: meshes decimated to max(1500 faces, 12 %) for simulation (full meshes kept in `assets/so101/meshes_full/` for the app twin), the IK uses a mesh-free kinematic copy of the model, small overhead frames are downsampled from the 640×480 render instead of opening another renderer. 5 workers fit.

### Stage 1 — SO-101 twin
- Robot selected by `VISOR_ROBOT` (default `so101`; `so100` reproduces v1 with `config_v1.yaml`). All robot-specific constants (joints, home/park, jaw thresholds, IK seeds, marker, place height) live in `visor/robot_spec.py`; v1 modules read them from there instead of hard-coding SO-100 values.
- SO-101 model: TheRobotStudio `Simulation/SO101/so101_new_calib` (Apache-2.0), wrapped in a `Base` body so the v1 base-frame conventions hold (origin = shoulder-pan axis on the table, forward = −y). Generated by `scripts/build_so101_assets.py` (reproducible).
- Gripper collision: the official mesh collisions of the jaws were replaced by box pads (fixed/moving tip + mid + housing, friction 1.5, condim 4). Mesh-vs-cube contacts gave jittery, unreliable grasps; pads give 10/10 in `tests/grasp_test.py`.
- Grasp site at fixed-jaw-local (0.0096, 0, −0.090): with the original 0.0046 the fixed finger landed on top of the cube.
- `tests/grasp_test.py` criterion: lift ≥ 8 cm (was 10 cm). The SO-101 lifts to 8.9–9.4 cm at the test's carry pose because of its link lengths; this is a geometry fact, not a grasp failure (documented in the test docstring).
- Calibration marker: Ø20 mm magenta sphere at wrist-local (0, 0.03, 0) — the only place visible from the overhead camera in every wiggle pose.
- Place height 6.5 cm for SO-101 (5.5 cm on SO-100): the moving jaw is longer and clipped the bin wall on release.
- Grasp yaw: `clear_yaw` picks, among the cube's 4 symmetric yaws, the one that maximises fingertip clearance to bin walls and other cubes (small penalty for leaving the natural yaw). Without it the moving jaw landed on a bin wall / neighbour cube and the closed-on-wall jaw read as "held".
- v2 "sorted" rule is strict (Stage 6 fix, applied in sim and perception): cube centre inside the 32 mm inner footprint AND below 2.25 cm (sim) / 3 cm (perception). A cube resting on a rim used to count as sorted.
- Workspace z max 0.55 m (was 0.45): the SO-101 path from park passes z ≈ 0.515 and every step was refused.
- Motion limits shared by sim and hardware: joint speed 1.5 rad/s, joint accel 10 rad/s² (SafetyFilter in sim, RealSafety on hardware: 12 rad/s² there, a small headroom so the sim-trained chunks are never clipped on hardware), chunk vmax 1.4 rad/s. First expert collection without the accel cap was discarded and re-collected.
- Expert data: 300 episodes, seeds 1000–1299 (< 300000), 284/300 full sorts (94.7 %), 17.7 % injected grasp failures.

### Stages 2/3 — hardware interfaces + real safety
- Mock hardware = a hidden `MockWorld` (MuJoCo) with sim-to-real gaps (`Gaps`: latency, encoder noise + 4096-tick quantisation, backlash, joint offsets, actuator kp/damping/friction/armature scale, camera pose shift, RGB noise/blur/colour gain). The agent only ever sees the robot/camera interfaces and the *calibrated* (by default nominal) camera parameters, never the hidden truth.
- Mock servo thermal model: τ = 10 min, +6 °C/A² (first version τ = 60 s, 18 °C/A² tripped the 60 °C stop after 50 s of normal holding — unrealistic for STS3215). The over-temperature path is covered by fault injection in tests.
- Safety layer: every clamp is counted, but info-level events (clamps) are *published* at most once per second per (kind, joint) — wrist_flex top-down poses need up to 1.658 rad and the 3° hardware margin clamps them to 1.606 rad on every step (3° tool tilt, harmless), which flooded the telemetry.
- Bug found by the Mock path: `Scene.camera_params()` called `mj_kinematics`, which does not compute camera poses (`mj_camlight` does) — on a fresh model the overhead camera came out at the origin and nothing was detected. The sim path had only worked because `reset()` had run `mj_forward` first.

### Stage 6 (early) — perception fixes found on the Mock rig
- Occlusion: a sliver of a cube peeking past the hovering jaw (≥ 10 px) was accepted as a detection; its centroid is up to half a cube off and it overwrote the memory → grasps 10–20 mm off. Now a detection whose top face is < 55 % of the expected pixel area at that depth is *partial*; the remembered pose is kept if the sliver lies inside the remembered footprint (cube has not moved), otherwise the sliver is used.
- Cube memory is seeded from the frame taken with the arm parked (before the calibration wiggle), so the first estimate of a cube is never a partial view from behind the arm.
- Scripted baseline gates its decisions (at the cube? low enough? over the bin?) on the *measured* gripper pose, chunks still start from the command: with the hardware accel/speed caps the arm lags the command and the expert used to close the jaw 2–3 cm above the cube. (The data-collection expert keeps the commanded pose — as collected; the world model learns those lag outcomes.) Scripted on the twin, seed 8: 45 s / 3 retries → 23 s / 1 retry; Mock with 50 ms latency: 4/4 episodes 3/3.

### Stage 4 — calibration tools
- Printables (A4 landscape, exact scale, 10 cm check ruler): checkerboard 9×6 inner corners with **20 mm** squares and ArUco DICT_4X4_50 GridBoard 4×3 with **40 mm** markers / 12 mm gaps (the 25 mm / 45 mm versions plus a white border did not fit next to the header and ruler on A4); 20 mm wrist-marker discs + a printable clip STL; 10 evaluation layout templates (1:2 diagrams + exact mm coordinates) from seeds 980000–980009, a range reserved for the real-arm protocol (never used for training, validation or the sim test sets).
- The same patterns are textures on two hidden mocap boards in the twin scene; on Mock a simulated operator poses them (checkerboard: 15 random tilted poses; table board: table cleared, board centre = table origin) in front of the hidden, gap-shifted camera.
- Table frame := the ArUco board frame (board centre = table origin, long side = x). Sub-pixel corner refinement + IPPE + LM refinement (without refinement the camera position error was 6.6 mm).
- Base and joint calibration fit by **reprojection** (RGB only: the real USB camera has no depth): base (x, y, yaw) such that the FK marker positions project onto the detected marker pixels (scipy least squares).
- `joints` is a check, not a fit: shoulder-pan encoder offset ≡ base yaw, shoulder/elbow offsets trade off against base x/y, so offsets are not identifiable from marker views (a joint fit on Mock reduced the residual while getting the offsets wrong by ~2°). Gate: FK-vs-camera RMS < 5 mm (each pose < 10 mm).
- Acceptance measured operationally on Mock (seeds 0–3): intrinsics fx error 0.02–0.04 %; camera rotation 0.16–0.74°; **table points located within 0.9–1.2 mm mean (≤ 2.7 mm max)**; base yaw within 0.1–0.5° once the hidden pan offset is accounted for; marker FK-vs-camera 0.5–0.9 mm RMS. Honest caveat: the absolute camera *position* is off by 2.4–8.6 mm (mostly along the optical axis — a single planar board constrains depth poorly, and that error barely moves table points) and the absolute base position by 1.6–5.7 mm (absorbing hidden encoder offsets); the system is self-consistent to ~1 mm, which is what grasping needs. Not exactly the "2 mm / 1°" in pose terms; recorded as such.
- Mock gaps gained a focal-length error (`fovy_scale`, ±2 %) so intrinsics have something to recover.

### Stage 10 — Mission Control
- Frontend: Vite 8 + React 19 + TypeScript 7, @react-three/fiber 9 + drei, urdf-loader (decimated SO-101 meshes from `assets/so101`), uPlot, react-grid-layout 2 (drag/resize, layout saved in localStorage, double-click to maximise). `visor/app/frontend/dist` is committed so the app runs without Node.
- One store outside React holds the whole run; every panel renders "the state at the cursor" (live tail, or the scrubbed time), so live view, scrubbing and replay share one code path. UI updates are coalesced to one per animation frame; the live arm is posed every frame without React re-renders.
- Messages to the browser are JSON (msgspec) over one WebSocket per client with a bounded drop-oldest queue; frames are base64 JPEG in JSON (≈ 20 kB each).
- The app never drives the real arm: "real"/"shadow" are disabled in the UI and refused by the server; `approve` lives in `scripts/run_real.py`, which owns the arm.
- Headless check (Chrome + SwiftShader software WebGL, no GPU): joint telemetry 20 Hz, telemetry delay 15 ms median, all panels update during a sim episode. UI fps under software WebGL was 5; measured on a GPU in the final launch.
- Chrome-extension screenshots were not available in this session; screenshots are taken with playwright-core driving the installed Chrome (headless).

### Stage 6 — real perception (RGB only)
- `RealEstimator` fits cube and bin silhouettes from colour masks (hue windows from `calib/colors.yaml`) by IoU maximisation (Nelder-Mead over x, y, yaw; height hypotheses table / bin floor / rim), with temporal gating against the cube memory. No segmentation CNN: the colour pipeline already meets the target (1.5–1.6 mm per condition, 100 % detection, n = 20 per condition; spec fallback "colour if it meets the bar").
- Known limitation: cubes resting on a bin rim (14 mm error, sorted-check 89 %); reported separately in `results/v2/perception_eval.json` and excluded from acceptance, which covers free and in-bin cubes.
- Mock backends calibrate their camera by default (Stage 4 tools, 12 views + table board) and fall back to the nominal camera only if calibration fails: RGB-only episodes with the nominal camera on gap-shifted Mock were not fair to the estimator.

### Upgrade A — proprioceptive touch
- A 6-feature MLP (jaw position, command, error, velocity, servo load, gripper height) predicts the contact type {none, cube, bin_wall, table}, with labels from MuJoCo contacts and training noise matched to MockRobot. Validation split: 95.6 % accuracy; cube recall 96 %; bin_wall recall 87 %; bin wall misread as cube 14 of 575 (`results/v2/touch_eval.json`). The table class never occurs in the data (0 labels).
- It replaces the world model's contact head for the held decision: a jaw blocked open with P(bin_wall + table) > 0.6 is not read as holding a cube (`upgrades.touch`).
- Honest result: on calibrated Mock seeds 990020–24 the upgrade changes nothing. Touch reads "cube" correctly at every closed-jaw step, and the 990020 loss is a grasp slip, not the false "held" first suspected. The on/off effect is measured on the validation suite.

### Upgrades B, C, E, I, J, K, F
- **I (explain):** the scorer returns every signed term. `planning/explain.py` writes the chosen vs runner-up terms, the margin and a one-line reason ("X over Y by +0.42: mostly progress (+0.38)") into every decision log record (`explanation`) and the telemetry `Decision`. Kept: it adds explanatory value at no cost.
- **C (stall):** a stall fires when observed progress has not improved for 8 decisions, or when the same (kind, cube, bin) repeats 5 times. The first version penalised only the most frequent pair and forced a look on every stall. On the r1 model that fired 108 stalls in 14 episodes, and the looks cost time. Changed to penalise *every* recurring (kind, cube) in the loop (e.g. reach ↔ perturb) and to force at most one look per 20 decisions. The detector always counts stalls, so loop rate is reported with the upgrade off too.
- **E (conformal):** per-phase (reach/grasp/carry/place, read from the state) split-conformal thresholds at α = 0.05, calibrated on half the validation windows and checked on the other half. The pooled 95th-percentile threshold over-fired in place (17.6 %) and grasp (9.6 %) and under-fired in reach (0.2 %). Per-phase it is 4.6–7.6 % in every phase, with 99.4 % detection of injected 2–6 cm displacements (`results/v2/conformal.json`). The held-out rate is slightly above 5 % because windows are split in contiguous blocks (not perfectly exchangeable); recorded as measured.
- **B (value head):** V(s) = discounted number of cubes still to be sorted (γ = 0.995 per control step, hindsight labels from every episode, so failed episodes get low values without hand-made censoring). Validation correlation 0.66. Used as `+ w·(V(s₊₁₆) − V(s))`. The 2-step beam (`planning/beam.py`) was **not** built: decision latency is already 450–900 ms on this CPU, and 64 two-chunk futures would multiply the model calls ×8 (fallback: value head without beam).
- **J (latency):** profiling showed IK at 80 % of decision time, not the network. A precomputed top-down IK table over (reach, height) gives a near-exact initial guess and a feasibility flag, skipping the 5-seed multi-start: 908 → 447 ms per decision in the same contended run. ONNX/batched-member export was not done; the remaining time is IK refinement plus about 170 ms of ensemble forward passes. Target < 120 ms not reached.
- **K (residual):** `models/residual.py` freezes the sim ensemble and learns the real-minus-sim correction of +8/+16 robot and cube positions (zero-initialised output, early stopping on hardware validation). `scripts/train_v2.py --real` compares sim-only / 1:1 fine-tune / residual on held-out hardware episodes and picks by moving-cube error.
- **F (self-reset):** `control/self_reset.py` reuses the scripted expert on a remapped observation (each cube in a bin gets a random free table spot as its "bin"). In sim it did not reliably pick cubes out of bins: the fingers land on the bin walls, and one slip leaves the cube against a wall where the descent is blocked. A partly open jaw did not fix it. Time-boxed: F stays experimental (`--self_reset`), and collection uses the spec's manual-reset fallback (the operator, or Mock's simulated operator, re-lays each scene). The "cube in the wrong bin" scenario is in the disturbance suite.
- **D, G, H** were not implemented in the time available (fallback: switched off and documented). D's fixed "unseen for 10 observations" rule stays; G's per-cube observation age is not in the cube tokens; H's surprise replay needs a training round, and the one on-policy round we ran was rejected (Stage 12).

### Stage 12 — rounds
- Round 0: expert-data model, upgrades off: 9/14 (36/42 cubes). Failures: 4 reach/perturb loops, 1 collision.
- Round 1: hypothesis "loops come from states the expert never visits": 120 on-policy DAgger episodes, retrain. Validation 3/14 with upgrades off (5/14 with A/C/E on). **Rejected, reverted to round 0.** On-policy data here is dominated by the planner's own loops (67/120 successes). Training on it taught the model those loops as "normal" outcomes.
- Round 2: hypothesis "the failures are decision-level (loops, false-alarm slowdowns), not prediction error": r0 model + A + C (refined) + E. **12/14 (40/42 cubes), mean 40.3 s. Accepted.**

### Stage 8 — disturbances
- Triggers are world-state conditions (gripper low over a cube with the jaw open; a cube held above 5 cm; first cube sorted or 400 steps; 200/250 control steps), so every mode meets the event at the equivalent moment. Initial-state disturbances are applied after the scene reset, before the first look.
- Bins can move mid-episode, so the estimator now *tracks* bins. A re-detected bin is accepted only from a complete view (ring pixels ≥ 85 % of the reference), so an arm occluding a bin cannot "move" it.
- `cube_on_rim` settles physically leaning across the wall (it does not balance on a 4 mm rim). It is kept as is and described that way.

### Stage 11 — real path on Mock
- Slow mode: the first version let the safety layer clamp full-speed chunks to 30 %. The arm lagged its own plan and 2/3 slow episodes failed. Chunks are now time-stretched by the safety layer's speed scale (with a 10 % margin under the cap), so the path is unchanged and only slower. The +8 surprise check is skipped in slow mode, because the timing no longer matches the prediction.
- Normal speed is refused until `unlock.json` records 3 *consecutive* clean slow episodes (verified on Mock: refused at 0/3 and 1/3).
- Shadow mode never turns torque on. Commands go only to the twin (`ShadowBackend`), and the arm stayed within 0.026 rad on Mock.

### Stage 5 — sysID
- Nelder-Mead per joint (the spec's fallback, instead of CMA-ES: 6 parameters per joint). Fitted: kp, damping, friction-loss and armature scales, plus backlash and latency, with the last two shared across joints (median). The twin replays the commands actually *sent* (after safety), and the result is checked on separate held-out excitation.
- Result (Mock rig with hidden gaps, seed 3): held-out tracking error 6.32 → 2.89 mrad (**−54 %**, target ≥ 50 % met). Latency recovered within 1.9 ms (25.3 vs 23.4 ms) and backlash within 1.1 mrad. The per-joint kp/damping/friction/armature *scales* are poorly identifiable from these small excitations (errors 0.04–0.8): several parameter combinations track equally well, and latency and backlash dominate the error. The fitted values are therefore used as the randomization centre, not as truth. The gripper (joint 5) was not identified. The spec's "regenerate sim data with the extended randomization and retrain" (Stage 5 step 4) was not done in the time available: the accepted model is still the round-0 one, and the Mock validation below measures the resulting gap honestly.

### Stage 7 — upgrade on/off ablations (14 validation scenes, r0 model, one run each)
- Reference r0 + A/C/E: 12/14 full, 40/42 cubes, 40.3 s. All off: 6/14 (33/42). −A: 12/14 (40/42) but 43.0 s. −C: 9/14 (36/42). −E: 11/14 (38/42), 48.4 s. +B (value head): 11/14 (39/42). B **stays off**: no gain on validation. These are single runs on 14 scenes, so ±1 scene is within noise. C is the only upgrade with a clear individual effect. A's measured effect is small (the false-"held" case it targets is rare in these scenes).
- Collection on Mock: `collect_real.py` first applied the stored `base_pose.json` to Mock episodes, which gave 0/3 in the first two episodes. On Mock it now wiggle-calibrates exactly like `run_real.py` (the stored pose is used only on the real arm). The two bad episodes were deleted, not used.
- +J (IK table in closed loop): 10/14 (37/42 cubes), 52.7 s, although decision latency fell 922 → 372 ms. The table's initial guess converges to slightly different (still feasible) joint solutions near the edge of the feasible ring. J therefore **stays off** for the frozen system; latency is reported, not traded for success. Final default upgrade set: A + C + E (+ I logging).

### Stage 8 — disturbance validation (seeds 960000+, 2 per type × 3 modes; `results/v2/disturbance_val.csv`)
- Full planner 10/16 full sorts (38/48 cubes), scripted controller 15/16 (47/48), random 0/16 (1/48). Weakest for the planner: `lighting_change` (0/2, many stalls after the light changes mid-episode) and `wrong_bin` (3/6 cubes; the cube already in a wrong bin must be picked out of a bin, which runs into the same bin-wall problem as F). The scripted controller is more robust to these disturbances. This is reported as is: 2 seeds per type is too few to validate a targeted fix before the freeze, so no fix was attempted.

### Stage 14 — test run
- The first `evaluate_v2.py --run` crashed while building the job list (a duplicate `wm` keyword), before any scene was sampled or any episode ran. Fixed with no other change and re-run. The frozen files and the hashes in `freeze.json` are unchanged.
- Stored base pose vs wiggle: every Mock run that moved the arm with the stored `calib/mock/base_pose.json` failed (0/3 in two collection episodes and in the first Mock-hardware video), while the same runs with the per-episode wiggle calibration sorted normally. The stored pose itself checks out against the hidden truth (1.6 mm). The likely cause is the hidden joint encoder offsets (up to 1.2°, measured by `hw_calibrate joints` but only as diagnostics, never applied): the wiggle fit absorbs them into a self-consistent base estimate, the stored pose does not. Root cause not proven. **Decision:** every run that moves the arm wiggle-calibrates, on Mock and on the real arm. The stored pose is used only in shadow mode, where the arm cannot move.
- Fine-tune on Mock hardware data (20 episodes collected through `collect_real.py`: 10 expert, 10 planner, 11 full sorts; split by episode): held-out +16 error, moving cube / gripper: sim-only 36.3 / 26.3 mm, 1:1 fine-tune 29.8 / 6.0 mm, residual (K) 36.5 / 9.6 mm. **Fine-tune chosen** (`checkpoints/v2/real_mock.pt`, not promoted). It is not used by the frozen sim system. Moving-cube errors are far above sim (~9 mm) because hardware labels come only from what is measurable: perceived cube positions, including occlusion while a cube is held. They are not ground truth. Twenty episodes are too few to show a closed-loop gain, and none was claimed.
- Test results (run once, `results/v2/summary.json`): generalization 17/25 full, 64/75 cubes; no prediction 1/75; scripted 71/75; flat-MLP 69/75; v1 decision layer 59/75. Ablation 22/30 vs 0/30 (p = 0.004). Disturbances 59/72 vs scripted 68/72. Mock hardware 6/10, 26/30. Reported as measured: the system is clearly better than no prediction, but not better than the scripted controller or the flat-MLP planner on these scenes, and test success is below validation (upgrade selection on 14 scenes overfits). Nothing was changed after the run.

## v3

- v2's published latency (604 ms) was measured with 4 parallel episodes; v3 compares single-process numbers only (v2: 154 ms mean, 291 ms p95) — otherwise the speed-up would be overstated.
- `config.yaml` now points to v3 artifacts; the v2 configuration is kept as `config_v2.yaml` — v2 can still be re-run.
- Mission Control picks random scene seeds from 600000-609999 — v2 used 990000+, which is now the 60-scene validation set.
- 3-D view is plain three.js with one engine class instead of react-three-fiber — pose updates at 60 Hz must not pass through React, and MuJoCo's lighting model needed shader-level control.
- Panels are resizable splits (`react-resizable-panels`) instead of a docking library — every workspace has one considered layout; sizes persist.
- Processes talk through a shared-memory ring (state, newest wins) plus ZeroMQ (events, nothing lost) — the UI can never slow the physics down.
- The twin's lamps are spot lights with MuJoCo's cos^10 falloff — measured difference to MuJoCo's own render fell from 66 to 2.4 grey levels (overhead camera, `scripts/twin_fidelity.py`).
- Live runtime starts the planned-ahead chunk 100 ms before it is verified ("head start"); off in offline evaluation — removes the stop between chunks; see `results/v3/reviews/stage_2.md`.
- Mission Control refuses seeds 980000-989999 until the final test has been run — nobody can look at test scenes by accident.
- GPU PyTorch lives in a separate `.venv_gpu` and is used for training only — the app and evaluation stay on the CPU build that users install.
- Real-arm protocol seeds move from 980000+ to 940000+ and the layout templates are re-generated — the v3 plan assigns 980000+ to the one-time simulation test; sheets printed from v2 show different layouts and must be re-printed.
- `run_real.py --app` serves the same Mission Control through `ExternalGateway`: the app can watch and E-STOP, nothing else — the hardware process stays the only owner of the arm.
- Live and evaluated decisions share one timing model ("early look"): the camera look happens while the last 100 ms of the running chunk execute. The earlier "head start" idea was dropped: it moved the arm on an unverified plan and was rarely eligible.
- `.gitignore` had an unanchored `data/` rule that hid the source package `visor/data/` from every commit (v1, v2 and v3 so far): a fresh clone could not run. The rules are anchored now and the package is committed on `v3`. `main` and `v2` still lack it.
- v2 in the Stage 12 comparison = v2's own code in a git worktree + the `visor/data` package (its full mode uses only functions v3 left unchanged). Checked: validation scenes 850000 and 850100 reproduce the recorded v2 runs exactly (46.4 s / 89 steps, 27.2 s / 46 steps).
- Phantom cubes 8-13 cm up came from OpenCV's MORPH_OPEN with a 2x2 kernel (shifts the mask one pixel, past the height filter) - replaced by a true opening.
- Un-jam reflex (gripper > 15 mm off its commanded height for two decisions: let go, rise, grasp from another side) runs in every mode, the scripted baseline included - it is a robustness rule, not part of what is being compared.
- Corner grasps (jaw across the cube's diagonal) are offered at an extra cost - the only collision-free grasp when a cube lies at 45 deg against a bin wall.
- Upgrades: all v3 switches stay on (none sorted more scenes when switched off), value head stays off (82 vs 83 of 84 scenes) - only the stall detector's effect is larger than chance; see `results/v3/reviews/stage_4.md`.
- Mock worlds park the arm before the camera calibration - a new world starts with the arm stretched out over the boards, so the first episode of every worker ran uncalibrated (also when v2's Mock result was measured; that published number is left alone).
- P7 self-reset empties the bins in 7/10 validation scenes: not reliable enough for unattended practice, manual reset stays the default.
- `collect_real.py` practises on layout seeds 941000+ (its old default 981000 lies in the v3 test range; no v3 model was trained on that data) and `eval_real.py` measures the base in every trial - it still used the stored pose, which earlier failed on Mock.
- The one-time test also runs the scripted controller on the 10 Mock episodes - without it the Mock number has nothing to be compared with. Added before the freeze.
- Fine-tuning for v3 is `scripts/finetune_v3.py`: whole episodes split 70/15/15, choice on validation, error reported on the separate test episodes (v2 chose and reported on the same ones).
- The model fine-tuned on Mock is not used: it predicts slightly better (33.6 vs 36.4 mm) but sorted 7/10 against 9/10 trials.
- Contact steps are reported with all test parts side by side: zero on the 25 unseen scenes alone would suggest a general ability that the disturbed scenes (427 against 452) and Mock (31 against 3) do not show.
- The model's collision probability is far too low (0 of 19 collisions above 50 %). It was found after the freeze, so it is reported and not fixed.

## v4
- v3 stays reproducible through a profile switch (`VISOR_PROFILE=v3`, `config_v3.yaml`): v4 changes the arm geometry and both cameras, which would otherwise alter v3's results.
- "Bit-identical" is checked with a reference recorded from the untouched `v3-final` tag (`tests/v3_reference/`), confirmed deterministic by a second recording.
- **Seed mistake, recorded:** my first perception evaluation used seeds 991000+1000k+10i and so rendered scenes 995000-995110 and 996000-996110, part of the reserved v4 test range. Only perception was run and nothing was tuned on those scenes, but they are no longer unseen. Perception validation moved to 851000+, and the final test uses untouched seeds from **995200** on.
- Overhead camera: centred at (0, 0.06) m, 78 cm up, because a 55 deg diagonal webcam sees only about 71 x 40 cm there and the work area must fit. FOV, height and resolution are in `config.yaml`.
- Wrist camera pose measured from the official mount's CAD file: lens at (2.5, -67.0, -6.7) mm in the gripper frame, tilted 25 deg towards the fingertips.
- No learned segmenter exists in v3, although the plan mentions one. RGB perception fits geometry instead (outline of a cube of known size, refined by least squares), which meets the target in every condition.
- A cube on a rim sits flat on the wall in the twin (20 of 20), so its assumed centre height is 42 mm.
- Depth is off by default in v4 for sim and Mock (`perception.depth: false`), and stays available for debugging.
- Wrist picture: geometry gives offset and landing spot, a small network says what is held. Each was better at its job on validation pictures (`results/v4/wrist_heads.json`).
- A change to a mode's models is accepted if it sorts more validation scenes and no category loses more than one. With equally many scenes it must need less contact and at most 3 % more time. Validation was extended (wrist2, dist2) because 128 scenes cannot show small gains.
- While another program owns the arm, the app shows the camera mode but does not change it. Changing cameras under a running real robot program is a risk without a benefit; the program takes `--camera-mode`.
- Final test seeds use steps of 10 to 100 so that the disturbance scenes (997000+) and the wrist scenes (999000+) cannot overlap.
- Self-reset: the grasp planner got the cubes' new table positions as "bins" and did not know the real walls. It now gets the walls, frees a cube from a corner with a push, and changes side after a blocked attempt: 30 of 30 scenes in both modes (v3: 7 of 10).
- Training samples in which a cube shot off the table (beyond 0.7 m) are dropped. Three such samples had made the height scale 100 times too large and the position error 50 % worse.
- 42 or 57 inputs (wrist values as model inputs): both trained on the same v4 data. On the test episodes of that data the 57-input model is about equal (H16 13.9 against 14.0 mm, collision AUROC 0.978 against 0.975), and in closed loop both lost scenes against the v3 model (166 and 167 of 182 against 178, mostly wrong-bin scenes). The wrist camera therefore acts through the planner (fusion, refine, release gate, grasp check), not as model inputs; both modes use 42 inputs (`results/v4/finetune_overhead_wrist.csv`).
- Models trained from scratch on v4 data predict better (H16 14.0 mm against 17.3 mm) but plan worse; the next round fine-tunes the v3 model at a lower learning rate instead.
- Wrist grasp check off: on 182 validation scenes it sorts 178 with or without it, and without it needs less contact (1470 against 1487 steps) and time (22.3 against 23.2 s). Fusion, refine and the release gate each lose scenes when switched off and stay on (`results/v4/wrist_features.csv`).
- Collision calibration is measured but the veto is not used: with it the planner sorted 173 and 164 of 182 validation scenes (instead of 178 and 175), losing scenes where a cube sits in a bin corner and the grasp needs light wall contact. The safety filter is unchanged.
- Fine-tuning stopped after three rounds per mode without an improvement (r0 from scratch, r1f fine-tuned, c1 calibrated veto); the rule is to stop after two. Both modes keep the v3 world model with the v4 planner and perception.

## v5
- `results/v4/val/log.csv` had 12 uncommitted rows (r1f validation runs, 2026-12-21): genuine runs, committed on v4 before the `v4-final` tag.
- v4 regression guard: 10 seeds 850000-850009 (validation), conditions cycled by seed, both camera modes, frozen v4 config; deterministic (checked twice).
- Every v5 behaviour change is behind its own config key; the frozen v4 config lacks them, so v4 replays bit-identically from the v5 code.
- `config_v4.yaml` = frozen v4 config; `VISOR_CONFIG` env var replaces the default `config.yaml` (launch_v4 sets it) so v4 keeps running unchanged.
- Seed registry ranges: v5 validation 1050000-1099999 (official/mixed 1050000+, hard 1060000+, disturbance 1070000+, Mock 1080000+); v5 test 1100000+, 1150000+, 1200000+; real practice 1300000+; real scored trials 1400000+ (need the real freeze record).
- Validation protocol mirrors the finale: ps_official = 25 standard + 25 changed (conditions cycled) + 10 ablation pairs (full vs random choice among the same candidates, same plan-step budget); ps_mixed = 25 in v4's proportions.
- Safety taxonomy: contact steps split at 10 N peak normal force (~ static push limit of a 3.35 N m servo at 0.3 m) or any non-finger link contact. Sim servo load saturates at every contact, so it cannot be the criterion in sim; the real force supervisor still uses servo load.
- Latency in parallel validation pools is not planning latency (4-5x inflated); PS latency comes from a single-process pass over the same deterministic scenes.
- PS latency per condition = single-process re-run of the same scenes (`scripts/latency_pass.py`), which also verifies identical outcomes; pool latency is never reported as planning latency.
- A lost serial-e-stop heartbeat is logged as `auto_hard_stop`, not `operator_estop` (nobody pressed anything); the PS "emergency stops" column is operator + automatic hard stops.
- Force supervisor: gravity baseline from 45 free-space poses + a calibrated motion envelope; sensitive at rest / slow phases only, because Mock servo loads in fast free motion reach ~0.9 of stall. RealSafety's absolute load limit still covers fast motion.
- Zone monitor counts a blob as "entering" if it is near the picture edge or touches the ignored arm region; synthetic hands (7 tones incl. gloves) composited on twin frames are the test (no real images exist yet).
- Speed profiles: demo 0.8 rad/s, trial 1.4 rad/s (= planner chunk peak, no clamping), both under RealSafety's 1.5 rad/s.
- Stage 5 split: by episode 16/7/7 (train/val/test) per mode; decision on real validation + closed loop on practice seeds 1350000+ (never test seeds).
- Residual correction model is measured but the planner cannot load it; only full fine-tunes can be accepted.
- Fine-tune acceptance also requires closed-loop contacts <= base + max(5, 25 %) (first run accepted 21 vs 0 contacts).
- Force supervisor off by default (`safety.force.enabled: false`): closed-loop Mock test gave 20 false holds in 10 episodes (at-rest residual p95 0.26-0.60 vs 0.08 threshold). Stage 4 validated it on offline residuals only; RealSafety load limits, zone, stops remain.
- Zone monitor re-learns its background at every new scene (`SafetyGuard.new_scene`): carried-over background caused a false hold during the base wiggle.
- The optional wrist "look before grasp" motion is not implemented; cubes the overhead view is unsure about are flagged to the operator instead.
- Judge rehearsals run from a git worktree at a commit: the freeze's code hash correctly rejects a working tree being edited.
- Mock calibration redone with `hw_calibrate all` (deterministic; was 40 h old, preflight fails after 36 h).
- Mock + human operator: the Mock world places the scene exactly (no simulated hand error); the human answers go/override as on the real rig.
- Stage 2 pause: reported twice, with and without camera capture. In sim and Mock the picture is rendered inside the decision loop (MuJoCo, 20-40 ms); on the real arm a grab thread holds the newest frame and the live runtime renders in another process, so "without camera capture" is what the arm waits for. Both numbers are in `results/v5/perf/pause_breakdown.md`.
- Stage 2 changes, each behind its own key (absent from config_v4.yaml, so v4 replays unchanged): `upgrades.pipeline_fresh` (plan ahead during grasp/release chunks, whose next look is fresh), `upgrades.early_look_hw` (StreamHardwareBackend: early looks on Mock/real; real uses a drain thread, every target still through RealSafety), `upgrades.surprise_fresh_once` (no second look after a surprise on a look that was already fresh).
- Stage 3 fallback: wrist heartbeat checked every 50 ms control step (`perception.wrist_deadline_ms: 450`), no picture taken; real camera = time of the newest *changed* frame in the grab thread (a frozen driver repeats pictures exactly).
- Stage 3 measurement: total collision steps are not a usable A/B metric on 85 episodes. Veto at 0.6 never fires (no candidate's P(collision) reaches 0.6 on the probe), yet its run gave 52 vs 96 collision steps for the unchanged baseline. Settings are compared on the `contact` set instead (every validation scene that collided in an earlier v5 run, x3), then confirmed on official+mixed.
- Stage 3 contacts are all finger-bin, in tight geometry: picking a cube that lies inside a bin (finger clearance about 4 mm), or a cube whose every grasp is blocked. A stricter clearance preference cannot make room there; vetoing the only grasp does not help either. New key `upgrades.careful_p`: a reach/descend/look whose P(collision) is above it runs at half speed (the existing surprise slow-down), so a touch stays light.
- Validation rows that failed with MemoryError (my e2e browser run overlapped a 10-worker validation) are infrastructure failures; that cell (s3_veto0.6 overhead_wrist standard) is re-run, never counted. Browser tests and validation pools no longer run at the same time.
- What-If Explorer: sim only, re-simulated from the scene seed with early look off (so the fork point is exact), every option executed for 16 steps from one MuJoCo snapshot; refuses test seeds (seed guard). Hotkey `\`.
- v5 zone: a pixel that got brighter and has the table colour is "table uncovered", not an intruder (own shadow of the parked arm); costs 1 of 928 hand frames in zone_eval.
- v5 zone: until the base is calibrated the expected arm gets a 36 px margin (base may be 4 cm / 15 deg off); afterwards the zone uses the calibrated base. During the few seconds of the wiggle a hand close to the arm is therefore not seen by the zone; the stop keys always work.
- v5 `hold_wait_s: 60`: during a safety hold the planner waits for the operator instead of planning; after 60 s it goes on counting plan steps (the hold itself stays).
- v5 `twin_lockstep`, `twin_surprise_mm: 40`: cubes on Mock stay within 4-17 mm (p95) of the twin, so 40 mm means something else moved them.
- v5 harder wrist suite (`HARD_TYPES`): wall_flush, rim_corner, wedged, grasp_occluded, misaligned_more, dark_wrist; designed before looking at any result, not tuned afterwards.
- v5 Stage 12: a trial is repeated only after an infrastructure error (out of memory, dead worker), logged in eval_raw_infra.jsonl; every other exception is a failed trial.
- calib/mock/unlock.json counts clean slow Mock episodes and changes with every run_real Mock run; the committed copy is restored after my measurement runs.
- Zone confirmation from the app or a terminal key only sets a flag; the control loop acts on it with its next picture, because only that thread may talk to the servos.
- Mission Control projector presets (text 1 / 1.25 / 1.5, high contrast) scale the whole judge-facing area instead of single font sizes, so the layout stays in proportion.
- Honest wording about the scripted controller: its suggestion is one of about 80 candidates and gets a fixed bonus (`expert_weight` 0.5). On validation the planner takes it in about 71 % of decisions and overrides it in about 29 %. JUDGE_GUIDE and PITCH_NOTES say so; with prediction off (random choice among the same candidates) nothing is sorted.
- requirements.txt lacked numba, scikit-learn and pillow (present in the development environment only); found by installing the offline bundle in a clean venv, checked against every import in the repository.
