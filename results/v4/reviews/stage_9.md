# Stage 9 review: the real-arm path, rehearsed on Mock in both modes

`scripts/run_real.py --backend mock` (the same code and safety layer as the real arm, Mock hardware with hidden offsets and
noise), results in `results/v4/real/2026122112*.json`, log of the run: `/tmp/stage9.sh` (commands below).
Two files of a run interrupted by a memory shortage (caused by another job, not by this code) are kept in `results/v4/real/aborted/`.

| Step | Overhead + Wrist | Overhead only |
|---|---|---|
| Shadow (torque off, 12 decisions) | 152 commands withheld, arm moved 0.026 rad (sag of a torque-off arm) | the same |
| Slow, 30 % speed, 3 episodes | 3/3 sorted; normal speed unlocked | 3/3 sorted; unlocked |
| Normal speed, 10 episodes | **10/10 sorted** | **10/10 sorted** |
| Wrist camera unplugged after 8 s, 2 episodes | 2/2 finished on the overhead camera, reason recorded | |

Before the arm may move with two cameras, `run_real.py` checks the wrist stream (rate, frozen, black) and exits with the advice to
use `--camera-mode overhead_only` if it is unhealthy ("wrist camera: live" in all runs here). In the unplug rehearsal the recorded
age of the last wrist picture was 3.6 s: on Mock an unplugged camera keeps returning its last picture, and that picture had been
read 3.6 s before the check that switched. The switch delay itself is measured in Stage 8 (0.43-0.8 s).

Commands:
```
python scripts/run_real.py --backend mock --camera-mode <mode> --shadow
python scripts/run_real.py --backend mock --camera-mode <mode> --real --slow --episodes 3
python scripts/run_real.py --backend mock --camera-mode <mode> --real --episodes 10 --seed 940100
python scripts/run_real.py --backend mock --camera-mode overhead_wrist --real --episodes 2 --seed 940200 --wrist_fault 8
```

Docs for the real arm, both modes: `HARDWARE_TODO.md`, `docs/REAL_EVAL_PROTOCOL.md`; wrist calibration and labelling:
`scripts/label_real.py` (rehearsed in Stage 3).

**Weak points**
* Mock is a second simulation. Real servo backlash, a loose wrist-camera cable and real exposure are not in it.
* The unlock counter is shared by both modes on Mock (it counts clean slow episodes of the rig, 8-13 of 3 here).
