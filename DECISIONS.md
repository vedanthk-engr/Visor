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
