"""Permanent guard: the frozen v4 system (both camera modes) must behave bit-identically to the ``v4-final`` tag."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "tests" / "v4_reference"


def test_v4_bit_identical(tmp_path):
    out = tmp_path / "now.json"
    r = subprocess.run([sys.executable, "-W", "ignore", str(REF / "replay.py"), str(out)], cwd=ROOT, capture_output=True,
                       text=True, env=dict(os.environ, VISOR_PROFILE="v4"))
    assert r.returncode == 0, r.stderr[-3000:]
    ref, now = json.loads((REF / "reference.json").read_text()), json.loads(out.read_text())
    assert ref.keys() == now.keys()
    for s in ref:
        for k in ref[s]:                       # chosen candidates, every executed action (hash), outcomes
            assert ref[s][k] == now[s][k], f"{s}: {k} differs from v4-final"
