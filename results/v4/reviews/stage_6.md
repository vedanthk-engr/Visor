# Stage 6 review: Mission Control camera modes

Pictures: `docs/images/v4/operate_overhead_wrist.png`, `operate_overhead_only.png`, `fallback_banner.png`,
`hardware_wrist_unplugged.png`, `wrist_overlay.png`; 16 browser tests in `tests/e2e/test_app.py` pass (last run before the freeze; rerun in Stage 7).

| Requirement | Where | Checked by |
|---|---|---|
| Mode switch in the top bar, only between episodes | top bar; gateway refuses during a run | e2e `test_camera_mode_is_locked_during_a_run`, live: "The camera mode changes between episodes. Stop the episode first." |
| Wrist picture with offset, landing and held overlays | Operate, Perception, Twin inset | `wrist_overlay.png` |
| Wrist panel explains itself in Overhead only | Operate | `operate_overhead_only.png` |
| Automatic fallback is visible | banner with switch time, status bar "Overhead only (fallback)", event, toast | `fallback_banner.png`, e2e `test_wrist_camera_drop_falls_back_and_tells` |
| Hardware shows the cameras this mode needs, with commands for that mode | Hardware | `hardware_wrist_unplugged.png`, e2e |
| Episode with both cameras does not start while the wrist camera is unplugged | gateway | e2e `test_hardware_page_refuses_two_cameras_without_the_wrist_stream` |
| Replays and results labelled by mode | Replay "Cameras" column and filter, Results "v4: camera modes" | round 2 screenshots |

**Weak points**
* The fallback switch takes 0.7-0.8 s after the last wrist picture (678 ms in the screenshot, 800 ms in the rehearsal), not
  0.5 s: staleness is checked once per decision. Reported as measured.
* While the wrist camera was unplugged, the wrist panel offered "Use both cameras"; fixed in round 2 (it now says the camera is unplugged).
