"""Touch calibration (visor/hw/touch.py): base and joint zeros from hand-guided touches, and who uses the result."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from visor.control.ik import IKSolver
from visor.hw import touch


@pytest.mark.parametrize("seed", range(4))
def test_finds_base_and_joint_zeros(seed):
    r = touch.simulate(seed)
    assert r["ok"], r["error"]
    t = r["truth_check"]
    assert t["base_err_mm"] < 4 and t["yaw_err_deg"] < 1 and t["zero_err_deg"] < 2


def _touches(monkeypatch):
    got = {}
    real = touch.solve
    monkeypatch.setattr(touch, "solve", lambda ik, Q, plan=touch.PLAN: got.setdefault("r", real(got.setdefault("ik", ik), got.setdefault("Q", Q), plan)))
    touch.simulate(1)
    monkeypatch.undo()
    return got["ik"], got["Q"]


def test_one_wrong_dot_is_left_out_and_a_turned_board_is_refused(monkeypatch):
    ik, Q = _touches(monkeypatch)
    bad = list(Q)
    bad[3] = bad[3] + np.radians([12, 0, 0, 0, 0])
    r = touch.solve(ik, bad)
    assert r["ok"] and r["residuals"]["left_out"] == [4]
    monkeypatch.setattr(touch, "DOTS", -touch.DOTS + touch.ARUCO["marker_m"])                  # the board turned by 180 degrees
    r = touch.solve(ik, Q)
    assert not r["ok"] and "TITLE" in r["error"]


def test_collect_repeats_a_shaky_touch_and_refuses_a_powered_arm():
    n = [0]

    def read(torque=False):
        n[0] += 1
        return SimpleNamespace(q=np.radians([n[0] % 2 * (5 if n[0] < 40 else 0)] * 6), torque_enabled=torque)
    said = []
    reader = SimpleNamespace(read_once=lambda: (__import__("time").sleep(0.02), read())[1])
    Q = touch.collect(reader, ask=lambda _: "", say=said.append, plan=touch.PLAN[:2])
    assert len(Q) == 2 and any("moved" in s for s in said)
    with pytest.raises(RuntimeError, match="torque"):
        touch.collect(SimpleNamespace(read_once=lambda: read(True)), ask=lambda _: "", say=said.append)


def test_saved_base_only_from_touch_and_only_for_this_calibration(tmp_path, monkeypatch):
    monkeypatch.setattr(touch, "lerobot_offsets", lambda rid: {"shoulder_pan": 5})
    assert touch.saved_base(tmp_path, "x") is None
    f = tmp_path / "base_pose.json"
    f.write_text(json.dumps(dict(base=[0, 0.22, 0])))                # measured with the marker: runs wiggle as before
    assert touch.saved_base(tmp_path, "x") is None
    f.write_text(json.dumps(dict(base=[0, 0.22, 0], method="touch", measured_with={"shoulder_pan": 5})))
    assert touch.saved_base(tmp_path, "x") == [0, 0.22, 0]
    monkeypatch.setattr(touch, "lerobot_offsets", lambda rid: {"shoulder_pan": 6})
    with pytest.raises(touch.StaleBase):
        touch.saved_base(tmp_path, "x")


def test_zeros_are_added_to_the_joint_map_and_void_after_a_new_calibration(tmp_path, monkeypatch):
    from visor.hw.joint_map import JointMap
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"a": {"homing_offset": 1}}))
    monkeypatch.setattr(touch, "lerobot_offsets", lambda rid: {"a": 1})
    p = tmp_path / "joint_map.yaml"
    touch.save_zeros(JointMap(offset_rad=np.radians([0, 0, 0, -14.0, 0])), [1.0, 2.0, 3.0], "x", p)
    p.write_text(p.read_text().replace("~/.cache/huggingface/lerobot/calibration/robots/so_follower/x.json", cal.as_posix()))
    assert np.allclose(np.degrees(JointMap.load(p).offset_rad), [0, 1, 2, -11, 0])
    cal.write_text(json.dumps({"a": {"homing_offset": 2}}))
    assert np.allclose(JointMap.load(p).offset_rad, 0)


def test_wrong_lean_is_refused_and_single_touches_can_be_repeated(monkeypatch):
    ik, Q = _touches(monkeypatch)
    for k in range(len(Q)):
        assert not touch.lean_error(touch.PLAN, Q, k, Q[k]), k
    wrong = Q[0] - np.radians([0, 0, 0, 20, 0])                      # leaned towards the arm where AWAY is asked
    assert "WRONG" in touch.lean_error(touch.PLAN, Q, 6, wrong) and "only" in touch.lean_error(touch.PLAN, Q, 6, Q[0])
    bad = list(Q)
    for k in (2, 5, 9):
        bad[k] = bad[k] + np.radians([4, 0, 0, 0, 0])
    assert not touch.solve(ik, bad)["ok"]
    now = [None]
    reader = SimpleNamespace(read_once=lambda: (__import__("time").sleep(0.02), SimpleNamespace(q=np.r_[Q[now[0]], 0], torque_enabled=False))[1])
    ask = lambda s: now.__setitem__(0, int(s[1:].split("/")[0]) - 1) or ""
    again = touch.collect(reader, ask=ask, say=lambda s: None, Q=bad, redo=[2, 5, 9])
    assert touch.solve(ik, [q[:5] for q in again])["ok"]
