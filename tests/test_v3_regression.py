"""Permanent guard: the frozen v3 system (``overhead_only``) must behave bit-identically to the ``v3-final`` tag."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "tests" / "v3_reference"


def test_v3_bit_identical(tmp_path):
    out = tmp_path / "now.json"
    r = subprocess.run([sys.executable, "-W", "ignore", str(REF / "replay.py"), str(out)], cwd=ROOT, capture_output=True,
                       text=True, env=dict(os.environ, VISOR_PROFILE="v3"))
    assert r.returncode == 0, r.stderr[-3000:]
    ref, now = json.loads((REF / "reference.json").read_text()), json.loads(out.read_text())
    assert ref.keys() == now.keys()
    for s in ref:
        for k in ref[s]:                       # candidate ids, every executed action (hash), outcomes
            assert ref[s][k] == now[s][k], f"seed {s}: {k} differs from v3-final"
