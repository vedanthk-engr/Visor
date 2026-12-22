"""v4 camera modes: model sets cannot be mixed up, and a lost wrist camera never stops the robot."""
import shutil

import numpy as np
import pytest

from visor.cameras import MODES, CameraRig, mode_of
from visor.hw.camera import Frame, StreamFault
from visor.modes import V3, ManifestError, ModeMismatch, find_pack, load_pack, write_manifest
from visor.paths import load_config
from visor.perception.wrist_health import StreamHealth

FILES = ("visor_wm.pt", "touch.pt", "conformal.json", "surprise_threshold.json")


@pytest.fixture()
def pack(tmp_path):
    for n in FILES:
        shutil.copyfile(V3 / n, tmp_path / n)
    write_manifest(tmp_path, "overhead_wrist", {"planner.weights.collision": 4.0})
    return tmp_path


def test_default_mode_and_rig():
    assert mode_of(load_config()) == "overhead_wrist"
    assert mode_of({}) == "overhead_only"                       # v1-v3 configurations
    assert CameraRig("overhead_wrist").active == ["overhead", "wrist"]
    assert CameraRig("overhead_only").active == ["overhead"]
    with pytest.raises(ValueError):
        mode_of(dict(camera_mode="both"))


def test_pack_is_refused_in_the_other_mode(pack):
    p = load_pack(pack, "overhead_wrist")
    c = p.config(load_config())
    assert c["camera_mode"] == "overhead_wrist" and c["planner"]["weights"]["collision"] == 4.0
    with pytest.raises(ModeMismatch):
        load_pack(pack, "overhead_only")
    with pytest.raises(ModeMismatch):
        load_pack(V3, "overhead_wrist")
    assert load_pack(V3, "overhead_only").name == "v3 frozen"


def test_changed_or_missing_files_are_refused(pack):
    with open(pack / "touch.pt", "ab") as f:
        f.write(b"x")
    with pytest.raises(ManifestError):
        load_pack(pack, "overhead_wrist")
    (pack / "touch.pt").unlink()
    with pytest.raises(ManifestError):
        load_pack(pack, "overhead_wrist")


def _frame(t, seed):
    return Frame(rgb=np.random.default_rng(seed).integers(0, 255, (24, 32, 3), np.uint8), t=t)


def test_stream_health():
    h = StreamHealth(0.5)
    assert all(h.update(0.1 * k, _frame(0.1 * k, k)) for k in range(10))
    last = _frame(0.9, 9)
    assert h.update(1.3, last)                                  # 400 ms old: still fine
    assert not h.update(1.5, last)                              # 600 ms old: lost
    h.reset()
    f = _frame(0.0, 1)
    assert h.update(0.0, f) and h.update(0.4, Frame(rgb=f.rgb, t=0.4))
    assert not h.update(0.6, Frame(rgb=f.rgb, t=0.6)) and h.reason == "picture frozen"
    assert not h.update(0.7, None) and h.reason == "no picture"


@pytest.mark.parametrize("kind,backend", [("drop", "sim"), ("freeze", "mock"), ("drop", "mock")])
def test_wrist_lost_mid_episode(kind, backend):
    """The episode goes on in overhead_only with that mode's own models, and still sorts the scene."""
    from visor.eval import run_eval
    cfg = load_config()
    a, b = find_pack(cfg, "overhead_wrist", "working"), find_pack(cfg, "overhead_only", "working")
    run_eval._init_worker(a.config(cfg), dict(default=a.wm, fallback=b.wm), dict(default=a.config(cfg), fallback=b.config(cfg)))
    r = run_eval.run_job(dict(seed=850000, condition="standard", mode="full", run_id="test_v4", episode_id=0, backend=backend, gaps_level=1.0,
                              wrist_fault=(kind, 14.0)))
    ev = [e for e in r["events"] if e["kind"] == "mode_fallback"]
    assert len(ev) == 1 and ev[0]["to"] == "overhead_only" and 14.0 < ev[0]["t"] < 16.5
    assert ev[0]["checkpoint"] == b.manifest["files"]["visor_wm.pt"]
    assert r["camera_mode"] == "overhead_wrist" and r["fallback"]["reason"] in ("picture old", "picture frozen")
    assert r["cubes_correct"] >= 2
    run_eval._STATE["scene"].close()
    run_eval._STATE.clear()


def test_modes_are_complete():
    assert set(MODES) == {"overhead_wrist", "overhead_only"}
