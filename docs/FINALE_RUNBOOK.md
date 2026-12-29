# Finale runbook (CodeRed26, 28-29 December 2026, BMSIT&M)

The complete plan from assembly to the scored trials. Every command below was rehearsed on the Mock backend
(`--backend mock`); on the rig drop that flag (real is the default for the hardware scripts) and add `--real` where shown.
Nothing moves the arm without `--real` and a typed confirmation.

Contents: day plan, packing list, bring-up order, trials, physical safety, failure playbook.

## Day plan

| When | What | Done when |
|---|---|---|
| Before 28 Dec | print placement sheets (`judge_mode.py --sheets A3`), ArUco board, cards; pack (list below); run `preflight.py` on Mock on the finale laptop; `scripts/bundle_offline.py` copy on a USB stick | laptop passes Mock preflight |
| 28 Dec, morning | assembly, servo IDs + LeRobot calibration, cameras mounted, tape for the exclusion zone | wizard steps 1-3 green |
| 28 Dec, midday | calibration wizard: directions, cameras, intrinsics, table, base, joints, wrist, colours; `preflight.py --save-ref` | `preflight.py --real` all green |
| 28 Dec, afternoon | shadow -> slow -> normal (`run_real.py`), 3 clean slow episodes unlock normal speed | 3/3 slow episodes sorted, 0 holds |
| 28 Dec, evening | real data (`collect_real.py`, 30 per mode, ~20 min each), quick fine-tune (<= 20 min per mode), freeze | `freeze_real.py --status` VERIFIED |
| 28 Dec, late | rehearsal: `judge_mode.py --backend real --real --freeze active --base-seed 1300000 --max-units 6` | 6 units done, scoreboard sane |
| 29 Dec | preflight, then scored trials `judge_mode.py --backend real --real --freeze active` (seeds 1400000+) | session complete, judge pack generated |

Rule of thumb: if a step is stuck for 45 minutes, take the fallback in the failure playbook and move on.

## Packing list

- Laptop (RTX 4050) + charger, mouse; second charger if available
- Both cameras (overhead + wrist), their mounts, **spare USB cables** (2 x USB-A, 1 x USB-C), **powered USB hub**
- SO-101 arm, **12 V supply** (+ spare if possible), **spare servo** (STS3215), servo horn screws
- **Screwdriver set**, hex keys, **clamps** (2) for the base and the overhead mount, zip ties, double-sided tape
- **Printed placement sheets** (A3, all trials + 5 spare), **ArUco board** (flat, on card), ruler
- **Cubes** (3 colours + spares), **bins** (3), **mats** for the surface condition, **lamp** for the lighting condition
- **E-stop button** (serial board + cable) and/or USB foot pedal
- **Tape** for the exclusion zone (coloured, ~3 m), **extension board** (4+ sockets)
- USB stick with the offline bundle and a copy of `checkpoints/frozen/` and `calib/`

## Bring-up order (Mission Control -> Hardware -> Bring-up wizard, or the CLI)

```
python scripts/hw_cameras.py --check                       # which index is overhead, which is wrist
python scripts/hw_calibrate.py touch --real                # robot base by hand: arm limp, 12 touches on marker corners of the taped board
python scripts/hw_calibrate.py intrinsics --real           # lens (checkerboard)
python scripts/hw_calibrate.py table --real                # board exactly where it was for touch, then take it away
python scripts/hw_calibrate.py colors --real               # first an EMPTY table, then all 3 cubes + 3 bins; all six must be "seen" (calib/colors_check.png)
python scripts/hw_calibrate.py wrist --real
python scripts/hw_calibrate.py directions --real           # MOVES THE ARM: each joint moves the right way (5 deg nudge)
python scripts/preflight.py --real --save-ref              # stores the camera reference picture
python scripts/preflight.py --real                         # must end "READY" (exit code 0)
python scripts/run_real.py --shadow                        # planner on real pictures, arm still
python scripts/run_real.py --real --slow --profile demo --episodes 3
python scripts/run_real.py --real --profile trial
```

**Wrist camera DOWN.** When the gripper points at the table the camera is on the arm's side, the moving jaw LEFT and the fixed
finger RIGHT, seen from behind the arm (`config.yaml` `wrist_camera_side: opposite`). Down there the camera would hit the arm if it
grasped close to the base, so **cube centres stay at least 16 cm and bin centres at least 13.5 cm from the axis the base turns on**.
Real scenes and the printed layouts keep to this, and the safety layer refuses a target that brings the camera within 6 mm of the arm.

**`board` instead of a perfect `touch`:** `python scripts/hw_calibrate.py board --real` MOVES THE ARM slowly above the taped board and
finds the base, the joint zeros and the wrist camera (lens and mount, so `wrist` is not needed) from its own pictures. It needs one
earlier `touch`, also a failed one, as a rough start. One hand at the power switch; any key stops the arm and it holds still.

**No wrist marker.** `touch` replaces `base` and `joints` (do not run those or `all` on the real arm: they look for the magenta
marker, and at its designed place it hits the forearm in the park pose). Runs then use the saved base. Repeat `touch` when the
base moved or after `lerobot-calibrate`. Corners and leaning: `docs/calibration_guide/touch_points.png`. Scenes that move the base are not
possible this way: `judge_mode.py --fixed-base` leaves them out.

### First look, before any camera is calibrated: watch the arm in Mission Control

Plug in USB and the servo supply, start `python scripts/launch_v5.py`, choose **Real arm (watch)** as source, press Start.
The twin follows the measured joints at 50 Hz and the world model plans from the arm's pose, among **virtual** cubes. Move
the arm by hand (torque off): every joint must turn the same way on screen. Closing the jaw on a virtual cube picks it up.
The link can only read (`visor/hw/arm_reader.py`), so it never moves the arm and never changes torque: E-STOP in the app
does not act on the arm here, the power switch does. Choose another source and press Start before `run_real.py`: both need the
serial port. Once `scripts/hw_cameras.py` has saved which camera is which, the camera panels show the **real** pictures (title "(real)"; without a
fresh picture they fall back to the twin's, "(virtual)"). The model still works on the virtual cubes. The cameras are released when
another source is started. Without hardware: set `VISOR_ARM=demo` to rehearse on an emulated servo bus.

## Real data, fine-tune, freeze

```
python scripts/collect_real.py --camera-mode overhead_wrist --n 30 --seed 1300000 --out data/real/overhead_wrist
python scripts/collect_real.py --camera-mode overhead_only  --n 30 --seed 1310000 --out data/real/overhead_only
python scripts/quick_finetune_real.py --camera-mode overhead_wrist --data data/real/overhead_wrist --minutes 12   # and overhead_only
python scripts/freeze_real.py --packs checkpoints/real/<stamp>                          # then --status
```
The fine-tune keeps the base model unless the candidate is better on real validation **and** not worse in the
closed-loop check (success, cubes, contacts). A rollback is a normal outcome, not a failure. After the freeze,
training is refused until `freeze_real.py --release "reason"`.

## Scored trials

```
python scripts/preflight.py --real
python scripts/judge_mode.py --backend real --real --freeze active --operator human --app --screen
```
Mission Control -> Judge (`-`) shows the scoreboard and asks the operator: placement OK (with the guide picture),
zone clear, score confirm/correct (a correction needs a reason and is shown as an override). If anything crashes,
rerun with `--resume <session>`: the interrupted trial is voided and repeated, nothing is lost.

## Physical safety

### Stop mechanisms (all lead to: hold the measured pose, then torque off)

| Device | How | Logged as |
|---|---|---|
| Keyboard | Space or Esc in the `run_real` / `finale_run` terminal | `operator_estop` |
| Mission Control | the red E-STOP button (top bar), or Space in the app | `operator_estop` |
| USB foot pedal / big USB button | any device that types F9, Pause or Scroll Lock (`config.yaml -> safety.stop.hid_keys`); read system-wide, works whichever window has focus | `operator_estop` |
| Serial e-stop | ESP32 / Arduino with a normally-closed mushroom button (`hardware/estop/estop.ino`), port in `safety.stop.serial_port`; it sends `OK` every 100 ms and `STOP` when pressed | `operator_estop` |
| Serial heartbeat lost | cable pulled or board crashed: no line for 300 ms | `auto_hard_stop` |
| Power switch of the 12 V supply | always within reach of the operator; the last resort | (not logged) |

After a stop the arm is torque-off. Clear the cause, then restart the run (torque is turned on only after the typed `MOVE`).

### Exclusion zone

The overhead camera watches the whole table. A hand, arm or object coming in from outside (or anything palm-sized
appearing) puts the arm on **hold** immediately (`safety_hold`). The arm moves again only when the zone has been clear
for 1 second **and** the operator presses **C** (terminal or app) or **Workspace is clear** in the red banner. If nobody
confirms within 60 s the trial ends and is logged as such. Mark the zone on the table with tape
(the camera's view, ~71 x 40 cm) and keep spectators behind it.

Measured on synthetic intrusions in the twin (`scripts/zone_eval.py`, `results/v5/safety/zone_eval.json`, 24 episodes):
227 of 232 intrusions and 93.4 % of hand frames detected (target 95 %, missed; weakest: black gloves 85 %, very light skin
87 %), and none of the 24 hand-free episodes was stopped by a false alarm. Five hands were **not** seen: the zone is a
second line of defence, never the reason to reach in. Reach in only when the arm is stopped or torque is off.

### Force supervisor

**Off by default** (`safety.force.enabled: false`). A closed-loop test on Mock gave 20 false holds in 10 episodes, so it
is not trusted in trials; RealSafety's absolute load limit, the zone and the stop devices remain. Turn it on only if
the at-rest residuals on the real servos are clearly below the threshold (`preflight.py --force-calibrate` prints them).

`scripts/preflight.py --force-calibrate` holds the arm still in 45 free-space poses (wrist and fingertips >= 10 cm above
the table) and fits each servo's load as a function of pose (gravity), then moves between them at the active speed
profile to learn how much motion alone loads the servos. During runs, load above that envelope for 0.1 s puts the arm on
hold (`safety_hold`); it resumes by itself after 1 s below. Three holds within 30 s switch torque off (`auto_hard_stop`).
It is most sensitive at rest and in the slow phases (descend, grasp, place), where contacts happen; fast free moves are
covered by RealSafety's absolute load limit (85 % for 150 ms).

### Speed profiles

| Profile | Arm joints | Acceleration | Gripper | Use |
|---|---|---|---|---|
| `demo` | 0.8 rad/s | 6 rad/s^2 | 2.5 rad/s | first runs after assembly, visitors, rehearsals in a crowd |
| `medium` | 1.1 rad/s | 8 rad/s^2 | 3.0 rad/s | **Medium** in Mission Control |
| `trial` | 1.4 rad/s | 10 rad/s^2 | 3.5 rad/s | scored trials (the planner's own chunk speed: nothing clamped) |

RealSafety caps (never exceeded): 1.5 rad/s, 12 rad/s^2, gripper 4 rad/s; `--slow` multiplies by 0.3. The active profile
is printed at start, shown in the app and written into every trial record.

```
python scripts/run_real.py --real --slow --profile demo     # after shadow mode
python scripts/run_real.py --real --profile trial           # after 3 clean slow episodes
```


## Failure playbook

| Symptom | Check | Fix |
|---|---|---|
| Camera not detected | Hardware page, **Arm and cameras**; `hw_cameras.py --check`; Device Manager | replug directly into the laptop (not the hub); other port; close other apps using the camera; then `hw_cameras.py --overhead N --wrist M` (writes `calib/cameras.yaml`) |
| Both cameras show the same picture | preflight `wrist` check "same device" | `hw_cameras.py --overhead N --wrist M` with the indices swapped; the wrist camera is the one that sees the gripper |
| Camera picture black / frozen | preflight `overhead` | remove lens cap; replug; lower resolution to 640x480; one camera per USB controller |
| USB bandwidth ("could not start stream") | two cameras on one hub | overhead on a laptop port, wrist on the powered hub; MJPG format; 640x480 |
| Servo overheating (preflight warn 50 C, fail 60 C) | `preflight.py --real` servo table | torque off, wait 10 min, demo profile; check nothing is pushing the arm; swap the spare servo if one stays hot |
| Servo not answering | preflight `servos` | 12 V supply on? daisy-chain cable seated; ID clash -> LeRobot setup for that ID |
| Voltage low | preflight `servos` (+-12 % of 12 V) | other supply or socket; shorter power cable |
| Calibration drift (cubes picked off-centre, cam_moved fails) | preflight `cam_moved` > 3 px; `calibration` age | re-clamp the overhead mount, `hw_calibrate.py table --real` and `base --real`, then `preflight.py --save-ref` |
| Lighting glare / venue lights | colour detection misses a cube | angle the lamp away, matte mat, `hw_calibrate.py colors --real` |
| Wi-Fi absent | nothing needed | everything runs offline (no CDN, no downloads); the offline bundle is on the USB stick |
| Laptop sleeps / screen off | power settings | plug in the charger, Power mode "Best performance", sleep "Never" when plugged in; the trial runner is crash-safe (`--resume`) |
| Laptop crashes mid-trial | session folder in `results/v5/trials/` | `judge_mode.py --resume <session>`: interrupted unit is voided and repeated |
| Freeze check fails ("code changed") | `freeze_real.py --status` | `git status`: undo the edit, or release and re-freeze (only before the scored trials) |
| Arm on hold, will not resume | app banner / terminal | clear the zone, wait 1 s, press C in the terminal or **Workspace is clear** in the app; repeated holds -> check for something touching the arm |
| Text too small on the projector | Settings | text size 1.25 or 1.5, high contrast; the Theatre page has its own size buttons (S to XL) |
| Wrist camera fails during a run | app shows "overhead_only fallback" | keep going: the run switches to the overhead-only model automatically; fix between trials |

## Practice with objects anywhere (`--any-layout`)

`scripts/run_real.py --real --slow --camera-mode overhead_only --any-layout` opens a live window instead of asking for a printed layout.
Green = the arm can reach it, red = move it as the note says. ENTER starts only when all six objects are fine and nothing else lies on the table.

- Hand, tool or moved camera during the run: the arm freezes. It goes on only after 1 s without movement and key C.
- Moved camera: C measures its position again from the wood grain (works up to about 4 cm / 4 degrees). If it is not sure, it stays frozen: put the camera back.

## Everything from one window (`Start_VISOR.bat`)

Double-click `Start_VISOR.bat` (or `python scripts/mission_control.py`). Mission Control and MuJoCo's window open. With the arm plugged in it connects
to the arm, else it plays the simulation and says why. Change at the top: **Simulation**, **Rehearsal** (the same program on a simulated rig), **Real arm**.

**A run**

1. 12 V on, USB in, **Real arm** chosen. The arm is limp. Lay the objects anywhere, follow the arrows until the bar says **Ready**.
2. **Start the arm**, choose the speed, **Move the arm**. Hands off within 3 seconds.
3. The arm sorts, folds down and goes limp. Take the cubes out of the bins for the next run.

**Scored trials** (Judge page)

1. **New or continue**, choose the numbers and the speed, **Begin the trials**. The first session freezes models, code and calibration.
2. Put every object on its outline until all say OK, **Start the trial**, **Move the arm**.
3. Confirm the automatic score, or correct it with a reason. The next trial appears by itself.

- **Pause the session** between two trials; **Continue** picks it up later, also after a crash or power loss.
- A trial that you stop counts as the cubes lie. A lost camera, a lost arm or a closed program makes the attempt void, and it runs again.
- After a change to `visor/`, `scripts/`, the calibration tools or the config: tick **Freeze again**.
- Scenes that move the arm's base are left out (clamped base, no marker). Tell the judges; the session record says so.
- Every real session uses new scenes; a scored scene is never used twice.

**When something changes**

| What | Do |
|---|---|
| Other lamp, cubes not found | **Fit to the light** once, on the wooden table |
| Other table top or lamp on purpose | **Changed table or light** on (trials with such a condition do it by themselves). Look for forgotten objects yourself |
| Hand in the picture during a run | The arm holds. Clear the table, **Workspace is clear** (or C) |
| A joint is overloaded | The arm rests half a second and goes on; the fourth time the run ends |
| Overhead camera out during a run | The arm holds up to 20 s and goes on when the picture is back |
| Wrong COM port or camera | Hardware page, **Arm and cameras**: choose it, **Save and connect**. **Automatic** goes back to recognition |
| Camera or base moved, new cubes | Hardware page, **Tools for the real arm** |

- **Stop**: the arm folds down, then goes limp. **E-STOP** or Space: limp at once, it drops.
- Medium is 1.1 rad/s, Full 1.4 rad/s. Both are open now (`hw.station_all_speeds: true`). With `false` they unlock after 3 clean slow runs in a row. Do one slow run after every change to the rig.
- Pre-flight page: checks the connected rig. Judge page: **Make the report** builds the report and the judge pack.
- A change between Simulation, Rehearsal and Real arm takes a few seconds: the next engine waits in the background, loaded (about 400 MB of memory, never loading during a run).
- Servo readings late (busy laptop): the arm stays where it is and goes on; no answer for 4 s ends the run. Close other heavy programs.
- Closing the window ends the run and the program. Port in use: another Mission Control is still open.
