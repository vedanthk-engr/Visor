# Stage 3 review: wrist camera perception

| Goal | Result | Source |
|---|---|---|
| Offset error at most 2 mm within 10 cm | 0.87 mm mean, 1.97 mm 95th percentile | `results/v4/wrist_geometry.json` |
| Held at least 99 % | 100 % (network; geometry 89 %, 100 % when the gripper is above the cube) | `results/v4/wrist_heads.json` |
| Landing check at least 97 % | 99.3 % (geometry), 99.0 % (network) | same |
| At most 6 ms per picture | 5.6 ms median for geometry, 1.3 ms more when the network is asked; 95th percentile 7.5 ms | same |
| Cube hidden from above | found in 94 %, error 22.3 mm before, 3.1 mm after | `wrist_geometry.json`, `occlusion_fill` |

**What was chosen.** Geometry measures the offset and the landing spot, the network decides what is held. Each was better at its
job on 864 validation pictures. The network alone would miss the offset goal at the 95th percentile (3.3 mm).

**Critique**
- The 95th percentile of the time is above 6 ms. The median is below it, and the picture rate of 30 per second leaves 33 ms.
- "Held" by geometry failed when the gripper was low over a cube that it had not closed on yet: the picture is the same. The
  network learned the difference from the jaw. Touch must still agree before the planner believes it.
- After an occlusion most of the remaining 3.1 mm comes from the arm (encoder errors of up to 1 degree per joint). Relative to the
  gripper, which is what a grasp needs, the error is 1.0 mm.
- All numbers come from simulated pictures. `scripts/label_real.py` takes about 100 real ones, with suggested labels;
  its path was rehearsed on simulated pictures only.

**Improvement made after the review.** The cube fit stops as soon as a whole cube is explained (6.7 ms to 5.6 ms).
