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
python scripts/hw_calibrate.py directions --real           # each joint moves the right way (5 deg nudge)
python scripts/hw_calibrate.py all --real                  # intrinsics, table, base wiggle, joints, wrist, colours
python scripts/preflight.py --real --save-ref              # stores the camera reference picture
python scripts/preflight.py --real                         # must end "READY" (exit code 0)
python scripts/run_real.py --shadow                        # planner on real pictures, arm still
python scripts/run_real.py --real --slow --profile demo --episodes 3
python scripts/run_real.py --real --profile trial
```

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
| Camera not detected | `hw_cameras.py --check`; Device Manager | replug directly into the laptop (not the hub); other port; close other apps using the camera; then `hw_cameras.py --overhead N --wrist M` (writes `calib/cameras.yaml`) |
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
