# Stage 1 review: camera modes

**Done.** `camera_mode` (`overhead_wrist` default, `overhead_only`) in `config.yaml`, `--camera-mode` on every v4 script and the app,
`CameraRig` lists the active cameras, only those are rendered, opened and streamed. Each mode has its own model folder with a
manifest; `visor/modes.py` refuses a folder of the other mode or with changed files. `scripts/hw_cameras.py` assigns the two USB
cameras, `scripts/hw_calibrate.py wrist` calibrates the second one (focus, lens, tilt; arm limp).

| Check | Result |
|---|---|
| both modes, live runtime, v3 models | 3/3 cubes, 1.00x real time, 30 fps per active camera |
| wrist stream unplugged mid-episode (Mock, live) | fallback 0.39 s after the last picture, 3/3 cubes |
| wrist stream frozen mid-episode (Mock, live) | detected after 0.53 s, 3/3 cubes |
| Mock calibration of both cameras | table 0.3 mm, fingertip 0.55 mm mean error against the hidden truth |
| tests | 61 passed, v3 regression bit-identical |

**What a senior engineer would criticise**
* The fallback keeps the wiggle calibration and cube memory of the episode, so the first decision after it is a normal one. Right
  choice, but it means a *wrongly calibrated* wrist camera is not caught by the stream check, only a dead one. The release gate and
  the fusion both reject contradictions larger than 4 sigma, which limits the damage.
* A freeze can only be seen when the picture repeats exactly. A driver that re-encodes the same image with new noise would pass.
* The first test of the freeze fault reported "no picture": the fault was active before the first frame. Fixed, and the benchmark
  now breaks the camera after the 8th decision.
* Pictures of the old v3 calibration size are refused on the real arm instead of silently rescaled.
