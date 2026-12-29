"""Small parts of the robot station: rest after an overload, fitting to another light, scored scenes used once, saving while the
window reads."""
from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from visor.app.station import LOAD_TRIES, Abort, Station


def station(loads):
    st = object.__new__(Station)
    it = iter(loads)
    sf = NS(state="hold", cfg=NS(load_limit=0.85))
    sf.release_hold = lambda: setattr(sf, "state", "ok")
    st.be = NS(safety=sf, dt=0.05, robot=NS(wait_tick=lambda dt: None, read_state=lambda: NS(load=np.array([next(it), 0.0]))))
    sf.counts, sf.clock = {}, time.time
    st.guard, st.gw, st.abort, st._blocked, st._late = None, NS(push_status=lambda **k: None), "", 0, 0
    return st


def test_rest_after_an_overload():
    st = station([0.9] * 5 + [0.2] * 200)
    st._rest()
    assert st.be.safety.state == "ok" and st._blocked == 1
    for _ in range(LOAD_TRIES - 1):
        st.be.safety.state = "hold"
        st._rest()
    st.be.safety.state = "hold"
    with pytest.raises(Abort, match="load"):
        st._rest()


def test_the_load_never_goes_away():
    with pytest.raises(Abort, match="load"):
        station([0.95] * 500)._rest()


def test_a_late_command_is_not_an_overload():
    st = station([0.1] * 10)
    st.be.safety.counts["watchdog_hold"] = 1
    st._rest()
    assert st.be.safety.state == "ok" and st._blocked == 0


def test_a_short_stall_of_the_servo_bus_only_pauses():
    st = station([0.0])
    st.be.world, t0 = None, time.time()
    st.be.robot.read_state = lambda: NS(t=t0 - 0.5 if time.time() - t0 < 0.8 else time.time())      # 1.3 s without an answer, then fine
    st._answer()
    assert 0.7 < time.time() - t0 < 1.2
    st.be.robot.read_state = lambda: NS(t=time.time() - 4.1)
    with pytest.raises(Abort, match="bus"):
        st._answer()


def test_a_guard_hold_waits_for_the_operator():
    st = station([0.0] * 100)
    st.guard = NS(holding={"zone"}, stop=NS(latched=False))
    st._rest()
    assert st.be.safety.state == "hold"


@pytest.mark.parametrize("light", [0.25, 0.6, 2.0, (0.8, 1.0, 1.2), (1.3, 1.0, 0.6)])
def test_fit_light(light):
    from visor.hw.placing import fit_light
    rng = np.random.default_rng(0)
    cam = dict(w=320, h=180, fx=300.0, fy=300.0, cx=160.0, cy=90.0, R=np.diag([1.0, -1.0, -1.0]), pos=np.array([0, 0, 0.7]), dist=np.zeros(5))
    table = np.clip(rng.normal([150, 105, 70], 8, (180, 320, 3)), 0, 255)
    check = NS(empty=table[::4, ::4].astype(np.uint8), ref_cam=cam)

    class Cam:
        exposure, soft, locked_settings = -4.0, None, {}
        def set_exposure(self, v): self.exposure = v
        def read(self):
            p = np.clip(table * light * 2 ** (self.exposure + 4), 0, 255)
            return NS(rgb=np.clip(p if self.soft is None else p * self.soft, 0, 255).astype(np.uint8))
    c = Cam()
    fit_light(c, check, cam, wait=0)
    assert np.abs(c.read().rgb.reshape(-1, 3).mean(0) / table.reshape(-1, 3).mean(0) - 1).max() < 0.1


def test_fit_light_leaves_a_good_picture_alone():
    from visor.hw.placing import fit_light                                   # a lamp shines on part of the calibrated table
    cam = dict(w=320, h=180, fx=300.0, fy=300.0, cx=160.0, cy=90.0, R=np.diag([1.0, -1.0, -1.0]), pos=np.array([0, 0, 0.7]), dist=np.zeros(5))
    table = np.full((180, 320, 3), (150, 105, 70), np.uint8)
    table[:60, :60] = 255
    c = NS(exposure=-4.0, soft=None, locked_settings={}, read=lambda: NS(rgb=table))
    c.set_exposure = lambda v: setattr(c, "exposure", v)
    fit_light(c, NS(empty=table[::4, ::4], ref_cam=cam), cam, wait=0)
    assert c.exposure == -4.0 and c.soft is None


def test_scored_scenes_are_used_once(tmp_path):
    from visor.seeds import SeedError, claim_real_trials, in_checked_out
    reg, active = tmp_path / "seeds.json", tmp_path / "active.json"
    with pytest.raises(SeedError):
        claim_real_trials("test", tmp_path, reg, active=active)              # no freeze yet
    active.write_text("{}")
    for k in range(3):
        b = claim_real_trials("test", tmp_path, reg, active=active)
        assert b == 1400000 + 5000 * k
        in_checked_out([b, b + 4240], "real_trials", reg)
        (tmp_path / f"s{k}").mkdir()
        (tmp_path / f"s{k}" / "session.json").write_text(json.dumps(dict(backend="real", base_seed=b)))


def test_what_the_live_picture_notices():
    import cv2
    from visor.hw.placing import _small, changed, moved
    im = cv2.imread(str(__import__("pathlib").Path(__file__).parents[1] / "calib" / "camera_ref.png"))
    if im is None:
        pytest.skip("no picture of the real table on this computer")
    rng = np.random.default_rng(0)

    def shot(dx=0.0, turn=0.0, cube=None, hand=False):
        M = cv2.getRotationMatrix2D((480, 270), turn, 1)
        M[0, 2] += dx
        p = cv2.warpAffine(im, M, (960, 540), borderMode=cv2.BORDER_REFLECT)
        if cube is not None:
            cv2.rectangle(p, (cube, 300), (cube + 28, 328), (30, 30, 200), -1)
        if hand:
            cv2.rectangle(p, (700, 0), (860, 260), (120, 150, 200), -1)
        return _small(np.clip(p + rng.normal(0, 4, p.shape), 0, 255).astype(np.uint8))
    a = shot(cube=400)
    assert not changed(a, shot(cube=400)) and not moved(a, shot(cube=400))
    assert changed(a, shot(cube=402)) and not moved(a, shot(cube=402))
    assert changed(a, shot(cube=400, hand=True)) and not moved(a, shot(cube=400, hand=True))
    assert moved(a, shot(dx=1.5, cube=400)) and moved(a, shot(turn=0.3, cube=400))


def test_cameras_open_side_by_side(monkeypatch):
    from visor.hw import factory
    n = []

    class Cam:
        def __init__(self, k): self.k = k
        def connect(self):
            n.append(self.k)
            time.sleep(0.4)
            if self.k == "wrist" and n.count("wrist") == 1:
                raise RuntimeError("busy")
    monkeypatch.setattr(factory, "open_usb_camera", lambda cfg, k: Cam(k))
    t0 = time.time()
    o = factory.Opening({}, ["overhead", "wrist"])
    assert o.get("overhead").k == "overhead" and time.time() - t0 < 0.7
    assert o.get("wrist").k == "wrist" and n.count("wrist") == 2                # the second try


def test_saving_while_the_window_reads(tmp_path):
    from visor.finale.runner import _atomic
    from visor.app.judge_api import _read
    p, end, bad = tmp_path / "session.json", time.time() + 1.5, []
    _atomic(p, dict(n=0))

    def window():
        while time.time() < end:
            if _read(p) is None:
                bad.append(1)
    th = [threading.Thread(target=window) for _ in range(2)]
    [t.start() for t in th]
    n = 0
    while time.time() < end:
        n += 1
        _atomic(p, dict(n=n))
    [t.join() for t in th]
    assert n > 20 and not bad


def test_a_camera_is_found_by_its_name(monkeypatch):
    from visor.hw import dshow
    monkeypatch.setattr(dshow, "names", lambda: ["GENERAL WEBCAM", "Innomaker-U20CAM-720P  ", "HP Wide Vision HD Camera"])
    assert dshow.find("GENERAL WEBCAM", 2) == 0 and dshow.find("innomaker-u20cam-720p", 1) == 1 and dshow.find(None, 2) == 2
    with pytest.raises(RuntimeError, match="not plugged in"):
        dshow.find("Logitech", 0)
