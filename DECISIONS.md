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
