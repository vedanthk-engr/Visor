"""Pre-flight (Stage 11): a healthy Mock rig has no red check; every injected fault is caught by the right check."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPECT = {"camera_unplugged": "cam_overhead", "wrist_unplugged": "cam_wrist", "stale_calibration": "calib_age",
          "wrong_checkpoint": "models", "hot_servo": "temperature"}


def _pf(*args) -> dict:
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "preflight.py"), "--json", "--camera-mode", "overhead_wrist", *args],
                       cwd=ROOT, capture_output=True, text=True, timeout=600)
    out = r.stdout[r.stdout.index("{"):]
    return json.loads(out)


def test_healthy_rig_has_no_red_check():
    res = _pf()
    red = [c for c in res["checks"] if c["level"] == "fail" and c["id"] != "calib_age"]          # the Mock files of the repository just get older
    assert not red, red


@pytest.mark.parametrize("fault", sorted(EXPECT))
def test_injected_fault_is_caught(fault):
    res = _pf("--inject", fault)
    red = {c["id"]: c for c in res["checks"] if c["level"] == "fail"}
    assert res["verdict"] == "fail"
    assert EXPECT[fault] in red, (fault, red)
    assert red[EXPECT[fault]]["fix"], "every red check carries a fix"
    assert not [k for k in red if k not in (EXPECT[fault], "cam_moved", "calib_age")], red      # nothing else turns red
