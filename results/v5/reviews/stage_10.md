# Stage 10 — Mission Control v5 polish

## Built
- New pages: Judge, Imagination Theatre, What-If, Real Data, Pre-flight; all in the rail, the command palette, the shortcuts and the help.
- Safety: red hold banner on every page except the story (reason, button, key C), detected region drawn on the overhead picture, stop devices,
  speed profile, three separate counters, list of guard events. A confirmation is only a request; the control loop acts on it.
- Run state always visible (SIM / MOCK / SHADOW / SLOW / REAL), padlock for the freeze, camera mode, trial id.
- Projector: Judge text at 100 / 125 / 150 %, high contrast, Theatre with its own sizes.
- Results page opens with v5 (read from `results/v5/summary.json`); the story has two new chapters (What-If and Theatre; hand detection and twin).

## Review round 1 (1920x1080, 1366x768, 1280x720; 16 pages, live run)
| Found | Fixed |
|---|---|
| 1366: "Running" hidden behind E-STOP | shorter seed field; below 1330 px the speed selector goes away |
| Safety page said "No safety events" during a hold | guard events are listed |
| Theatre: message covered the headline | messages at the top in full-screen views |
| Judge: last scoreboard column cut off, freeze name broke into two lines | wider panel, name shortened, hash always visible |
| Real Data: card values ran over the edge | wider cards, long names shortened |
| Settings, Perception at 1280: last column cut off | tighter tables on narrow screens |
| Results: camera switch stretched over the whole width | natural width |

No page error and no console error at any size.

## Review round 2 (same three sizes, 16 pages, live run)
| Found | Fixed |
|---|---|
| Theatre at 1280: the imagined futures were cut to the same text ("carry blue to th…"), so the choice could not be followed | wider list, shorter bars, long names wrap |
| Judge: after a session the main panel only said "Session complete" | shows trials sorted, cubes, mean time and prediction on / off |
| Hardware wizard: "Skip" was the highlighted button | "Run on Mock" is highlighted until the step has passed, then "Next" |
| Operate: "Press Start" although a run was going | says that the robot is looking at the table |
| Operate at 1280: panel subtitles cut off, two sentences joined | shorter subtitles, separator |

No page error and no console error at any size.

## Soak: 30 minutes per camera mode, a different page every minute, 1920x1080

| | Two cameras | One camera | Budget |
|---|---|---|---|
| Console errors, restarts, lost connections | 0 | 0 | 0 |
| Episodes | 76 | 71 | |
| Display rate, slowest 5 % | 59.5 fps | 59.5 fps | 45 fps |
| Age of the shown data, 95 % | 37 ms | 37 ms | |
| Real-time factor, lowest minute | 1.0 | 1.0 | 1.0 |
| Memory of the page / the app at the end | 15 MB / 604 MB | 15 MB / 509 MB | no growth |
| Camera pictures, slowest camera, worst minute | **20.8 fps** | **27.5 fps** | 28 fps |

**Camera rate: budget missed.** With two cameras, 17 of 30 minutes were below 28 fps, mostly on the 3D pages and the story; with one camera, 1.
v4's worst minute was 24.4 fps in its own soak. This concerns the simulated cameras, which this laptop renders on the same graphics chip as the 3D page.
Decisions kept their pace (one-minute means up to 104 ms). Real cameras are not rendered, so this load does not exist on the arm; that is not measured yet.

## Tests
`tests/e2e/test_app.py`: 23 tests, every v5 page included. All pass, again after round 2 (161 s).
