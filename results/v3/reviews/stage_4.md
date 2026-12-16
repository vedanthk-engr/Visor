# Stage 4 review: planner upgrades

84 validation scenes per row, same seeds, one switch changed (`results/v3/upgrades_v3.csv`).

| Change against the v3 configuration | Scenes | Cubes (252) | Collision steps | Stalls | p |
|---|---|---|---|---|---|
| none (v3) | 83 | 251 | 287 | 65 | |
| expert proposals off (P1) | 83 | 251 | 315 | 60 | 1.0 |
| expert score prior off (P1) | 80 | 247 | 513 | 95 | 0.25 |
| touch classifier off | 83 | 251 | 216 | 62 | 1.0 |
| per-phase surprise limits off | 82 | 250 | 498 | 61 | 1.0 |
| stall detector off | 77 | 239 | 132 | 196 | 0.03 |
| stalled-cube rule off | 83 | 251 | 193 | 59 | 1.0 |
| un-jam reflex off | 83 | 251 | 271 | 70 | 1.0 |
| early look off | 82 | 250 | 536 | 47 | 1.0 |
| value head on (P5) | 82 | 250 | 619 | 61 | 1.0 |

**What this shows.** Only the stall detector has an effect that these 84 scenes can separate from chance. The expert prior
probably helps. The others neither help nor hurt measurably; collision steps swing by hundreds because of one or two
scenes. Switching an upgrade off never sorted more scenes, so all stay on. The value head did not help and stays off.

**The honest weak point.** Without the 0.5 prior for the scripted controller's proposal the planner sorts 80 scenes instead
of 83. Scoring by the world model alone is slightly worse than trusting the script a little. The planner ties with the
scripted controller on validation (97/98 each); it does not beat it.

**Built:** P1 expert proposals, P2 grasping out of a bin, part of P3 (several grasp directions, corner grasps), P6 recovery
after a disturbance.
**Not built:** the P3 nudge, P4 information-gain look (a fixed rule decides when to look), the 2-step beam of P5.
**P7 self-reset:** checked here for the first time in v3. The bins were emptied in 7 of 10 sorted scenes, 23 of 30 cubes
(`results/v3/self_reset.json`). That beats v2, where it did not work, but it is not reliable enough to leave an arm alone.
Manual reset stays the default.

**Changed because of this review:** the value head is documented as dropped, and the stall test covers the v3 rule that
puts a stalled cube aside.
