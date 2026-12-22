# Finale runbook (CodeRed26, 28-29 December 2026, BMSIT&M)

The complete plan from assembly to the scored trials. Sections are filled in as v5 is built; this one is current for
the physical-safety part. Everything below was rehearsed on Mock hardware.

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
for 1 second **and** the operator presses **C** (terminal) or **Resume** (app). Mark the zone on the table with tape
(the camera's view, ~71 x 40 cm) and keep spectators behind it.

Measured on synthetic intrusions in the twin (`scripts/zone_eval.py`, `results/v5/safety/zone_eval.json`): 97.4 % of
hand frames and 116 of 116 intrusions detected, 0 false alarms in 672 frames of normal sorting (all six conditions,
light to very dark skin, blue and black gloves), 11 ms per frame.

### Force supervisor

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
