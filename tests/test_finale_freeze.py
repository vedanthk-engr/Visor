"""Freeze guard: frozen files and code are verified; training is refused while a freeze is active."""
import shutil
from pathlib import Path

import pytest

from visor.finale import freeze as fz
from visor.modes import V3, write_manifest

FILES = ("visor_wm.pt", "touch.pt", "conformal.json", "surprise_threshold.json")


@pytest.fixture()
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "visor" / "x").mkdir(parents=True)
    (root / "scripts").mkdir()
    (root / "visor" / "x" / "a.py").write_text("A = 1\n")
    (root / "scripts" / "s.py").write_text("print(1)\n")
    pack = tmp_path / "pack"
    pack.mkdir()
    for n in FILES:
        shutil.copyfile(V3 / n, pack / n)
    write_manifest(pack, "overhead_only")
    cfg = tmp_path / "config.yaml"
    cfg.write_text("camera_mode: overhead_only\n")
    calib = tmp_path / "calib"
    calib.mkdir()
    (calib / "camera.yaml").write_text("fx: 1\n")
    return root, pack, cfg, calib


def test_freeze_verify_and_detect_changes(repo):
    root, pack, cfg, calib = repo
    act = root / "checkpoints" / "frozen" / "real_active.json"
    rec = fz.freeze("real_test", {"overhead_only": pack}, cfg, calib, root=root, active=act)
    assert rec["files"]["overhead_only/visor_wm.pt"] and "calib/camera.yaml" in rec["files"]
    g = fz.FreezeGuard(root, act)
    assert g.frozen and g.verify()["name"] == "real_test"
    assert g.pack("overhead_only").mode == "overhead_only"
    with pytest.raises(FileExistsError):
        fz.freeze("real_test", {"overhead_only": pack}, cfg, calib, root=root, active=act)
    # code edited after the freeze
    (root / "visor" / "x" / "a.py").write_text("A = 2\n")
    with pytest.raises(fz.FreezeViolation, match="code changed"):
        g.verify()
    (root / "visor" / "x" / "a.py").write_text("A = 1\n")
    g.verify()
    # a frozen weight file touched
    with open(g.folder / "overhead_only" / "touch.pt", "ab") as f:
        f.write(b"x")
    with pytest.raises(fz.FreezeViolation, match="touch.pt"):
        g.verify()


def test_training_refused_while_frozen_and_release(repo):
    root, pack, cfg, calib = repo
    act = root / "checkpoints" / "frozen" / "real_active.json"
    fz.assert_can_train(root=root, active=act)                # nothing frozen yet
    fz.freeze("real_b", {"overhead_only": pack}, cfg, calib, root=root, active=act)
    with pytest.raises(fz.FreezeActive):
        fz.assert_can_train("quick fine-tune", root=root, active=act)
    g = fz.FreezeGuard(root, act)
    with pytest.raises(ValueError):
        g.release("")
    g.release("finale over")
    fz.assert_can_train(root=root, active=act)
    assert not fz.FreezeGuard(root, act).frozen
    assert not act.exists()
