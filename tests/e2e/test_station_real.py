"""The real arm's code path of the robot station, end to end, on an emulated arm (tests/emulated_arm.py): locked speeds, live
scene check, camera and servo bus pulled out in a run, one scored trial under the freeze. Nothing physical is opened.

    python -m pytest tests/e2e/test_station_real.py -q          (about 4 minutes)
"""
from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


class Rig:
    def __init__(self, folder: Path):
        while True:
            with socket.socket() as a, socket.socket() as b:
                a.bind(("127.0.0.1", 0))
                self.port = a.getsockname()[1]
                try:
                    b.bind(("127.0.0.1", self.port + 1))                   # Windows keeps some ports for itself
                    break
                except (OSError, OverflowError):
                    continue
        self.folder = folder
        self.p = subprocess.Popen([sys.executable, "tests/emulated_arm.py", "--folder", str(folder), "--port", str(self.port)], cwd=ROOT)
        self.until(lambda s: s["station"]["ready"], 120)

    def rq(self, port, path, body=None):
        r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", None if body is None else json.dumps(body).encode(), {"content-type": "application/json"})
        return json.load(urllib.request.urlopen(r, timeout=20))

    def cmd(self, **b): return self.rq(self.port, "/api/control", b)
    def hand(self, **b): return self.rq(self.port + 1, "/", b)

    def until(self, f, timeout=30):
        t0, s = time.time(), {}
        while time.time() - t0 < timeout:
            try:
                s = self.rq(self.port, "/api/status")
                if s.get("station") and f(s):
                    return s
            except (OSError, urllib.error.URLError):
                pass
            time.sleep(0.05)
        raise AssertionError("timed out: " + json.dumps({k: s.get(k) for k in ("state", "message", "station")}))


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    r = Rig(tmp_path_factory.mktemp("arm"))
    yield r
    r.p.kill()
    r.p.wait(10)


phase = lambda p: lambda s: s["station"]["phase"] == p
running = lambda s: s["state"] == "running"


def test_gates_and_a_pulled_camera(rig):
    assert "locked" in rig.cmd(cmd="start", speed="full", confirm="MOVE")["error"]
    rig.hand(bus=False)
    s = rig.until(lambda s: not s["station"]["ready"], 10)
    assert "12 V" in s["station"]["hint"] and not rig.cmd(cmd="start", confirm="MOVE")["ok"]
    rig.hand(bus=True)
    rig.until(lambda s: s["station"]["ready"], 30)
    assert rig.cmd(cmd="start", confirm="MOVE")["ok"]
    rig.until(running, 30)
    time.sleep(4)
    rig.hand(camera=False)
    rig.until(lambda s: "holds" in s["message"], 6)
    time.sleep(0.5)
    a = rig.hand()["q"]
    time.sleep(1.5)
    b = rig.hand()
    assert b["torque"] and max(abs(x - y) for x, y in zip(a, b["q"])) < 2.0                # it stands still and does not drop
    rig.hand(camera=True)
    s = rig.until(phase("placing"), 180)
    assert s["state"] == "done" and s["success"], s["message"]
    assert not rig.hand()["torque"] and s["station"]["clean"] == 1 and " in 1" not in s["message"][:14]
    q = rig.hand()["q"]
    assert q[1] < -90 and q[3] < -85, q                                                     # folded down before the torque went off
    assert not rig.until(lambda s: "every cube" in s["station"]["hint"], 10)["station"]["ready"]


def test_a_scored_trial(rig):
    assert rig.cmd(cmd="trials", protocol="ps_official", n_standard=1, n_changed=0, n_ablation=0, speed="slow")["ok"]
    s = rig.until(lambda s: s["station"]["trial"] and phase("placing")(s) and s["station"]["hint"], 60)
    assert not rig.cmd(cmd="start", confirm="MOVE")["ok"]                                   # nothing is on its outline yet
    rig.hand(place="ask")
    rig.until(lambda s: s["station"]["ready"], 30)
    rig.hand(push=[0, 0.0, -0.016])                                                         # 16 mm off: not accepted ...
    s = rig.until(lambda s: not s["station"]["ready"], 10)
    assert "red cube" in s["station"]["hint"]
    rig.hand(push=[0, 0.0, 0.016])
    rig.until(lambda s: s["station"]["ready"], 30)
    # the servo cable comes out in the run: void, the same trial again
    assert rig.cmd(cmd="start", confirm="MOVE")["ok"]
    rig.until(running, 30)
    time.sleep(3)
    rig.hand(bus=False)
    s = rig.until(lambda s: phase("placing")(s) and s["station"]["trial"]["note"], 20)
    assert "does not count" in s["station"]["trial"]["note"]
    rig.hand(bus=True, place="ask")
    rig.until(lambda s: s["station"]["ready"], 40)
    assert rig.cmd(cmd="start", confirm="MOVE")["ok"]
    rig.until(lambda s: phase("scoring")(s) and s["station"]["hint"] == "confirm the score", 200)
    d = next((rig.folder / "trials").glob("*_real_*"))
    ask = json.loads((d / "pending.json").read_text(encoding="utf-8"))
    auto, n = ask["payload"]["auto"], rig.hand()["sorted"]                               # the operator looks
    assert auto["n_sorted"] == n or (auto["uncertain"] and "look yourself" in auto["detail"])      # a cube on the rim of its own colour
    (d / "answer.json").write_text(json.dumps(dict(id=ask["id"], n_sorted=n, reason="on the rim")), encoding="utf-8")
    rig.until(lambda s: s["station"]["trial"] is None and "session complete" in s["message"], 30)
    u = json.loads((d / "session.json").read_text(encoding="utf-8"))["units"][0]
    r = json.loads((d / u["record"]).read_text(encoding="utf-8"))
    assert u["state"] == "done" and len(u["void"]) == 1 and r["cubes_correct"] == n
    assert 20 < r["sim_time_s"] < 200 and r["freeze"]["name"].startswith("real_station_")   # seconds of the run, not the time of day
    assert not (ROOT / "checkpoints" / "frozen" / r["freeze"]["name"]).exists()
