# Stage 14 review: final launch

| Item | Result |
|---|---|
| Tests on the final code | 23 browser tests, 106 other tests, v3 and v4 regression guards: all pass. Two report tests failed first: they looked for a heading that Stage 12 had renamed. The tests were updated |
| PS compliance | 25 of 25 software items pass, 4 need the arm |
| Videos | `outputs/demo_v5_{judge_mode,theatre,whatif,safety_intrusion,operate_wrist}.mp4` |
| Report and judge pack | rebuilt from the final results, no missing input |
| Offline bundle | rebuilt from commit `2898102`, 949 MB with the judge pack; installed and tested in a clean environment without internet in 347 s (`results/v5/bundle_test.json`). Later commits changed only line endings and documents |
| `scripts/launch_v5.py` | started without options: Mission Control on a live combined scene with both cameras, MuJoCo viewer with its display window, report and judge pack in the browser. New scenes follow by themselves. No Theatre window, because only one display is connected. `launch_v4.py` was started once more as well and still works (one added line selects `config_v4.yaml`) |

## Improvement pass

The compliance check fell to 22 of 25 when it was run again: it expected the layout of the older baseline file, while the one-time test stores its tables
under another name. It now reads the test results. Its per-condition check had also looked at the last camera mode only; it now needs both.
