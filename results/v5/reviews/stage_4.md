# Stage 4 — Physical safety (Mock-verified)

## Built
- `visor/safety/stop.py` StopBridge: keyboard (Space/Esc), app button, HID pedal/button (system-wide GetAsyncKeyState,
  no extra package), serial e-stop with heartbeat (`hardware/estop/estop.ino`). Latched: a held pedal counts once.
- `visor/safety/zone.py` ZoneMonitor: expected-arm mask from FK (same projection as perception), running background with
  global light compensation, chromaticity + brightness foreground, "entering from outside" blobs.
- `visor/safety/force.py` ForceSupervisor: gravity baseline per pose (15 trig features of the pitch chain, ridge) +
  motion envelope (LP over free-motion residuals); hold after 0.1 s, torque off after 3 holds in 30 s.
- `visor/safety/profiles.py` demo / trial below the RealSafety caps; `visor/safety/guard.py` ties all to RealSafety and
  the HardwareBackend (`backend.guard`), `from_config` + terminal keys; `run_real.py --profile`, guard on by default.

## Tests (all through Mock): 15 passed
`tests/test_safety_stop.py` (6: keyboard, app, HID incl. polling thread, serial button, heartbeat loss, cable pulled
in a thread, stopped arm ignores commands), `test_safety_force.py` (4), `test_safety_profiles.py` (3),
`test_safety_zone.py` (3, incl. the guard holding the Mock arm and the 1 s + confirm resume).

## Measurements
- Zone (`results/v5/safety/zone_eval.json`, 12 episodes, 1148 frames, 116 intrusion events): TP 97.4 % of hand
  frames, 116/116 events, FP 0/672. Acceptance TP >= 95 %, FP <= 2 %: **passed**.
- Force baseline on Mock: held-out residual std 0.009-0.017 of stall at rest (after restricting calibration to free
  space). In fast motion the Mock servos reach ~0.9 of stall from dynamics alone: the supervisor is sensitive at rest and
  in slow phases only. Documented, not hidden.
- Guarded `run_real --real --slow --backend mock`: sorted 3/3, 0 holds (no false intrusion while sorting).

## Critique -> improvement pass
1. First force fit: residual 0.07-0.11 -> found calibration poses touching the table/bins (tracking error 0.05 rad).
   **Fixed:** free-space filter (>= 10 cm), longer hold, averaged loads -> 0.01-0.017.
2. First drive test tripped holds in fast free motion -> **fixed:** calibrated motion envelope (kv, ka) instead of a fixed
   speed margin.
3. Zone missed 3/42 first-frame hands in dim light: a forearm hidden under the arm mask (from the top) and a black glove
   losing contrast at a dark table edge -> **fixed:** border band 10 px and "touches the ignored arm region" count as
   entering; palm-sized blobs count anywhere. TP 89 % -> 97.4 %, FP still 0.
4. Open: the zone relies on the overhead camera; something entering under the wrist camera only is not seen. The
   physical tape line and the operator's stop remain the primary protection; stated in the runbook.
