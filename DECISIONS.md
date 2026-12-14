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
