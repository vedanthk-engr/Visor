"""Judge Mode (Stage 6): crash-safe resume, scene generator, placement sheets, placement guide (synthetic misplacement)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def _judge(out: Path, *args, crash: str | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ, VISOR_QUIET="1")
    env.pop("VISOR_JUDGE_CRASH", None)
    if crash:
        env["VISOR_JUDGE_CRASH"] = crash
    cmd = [sys.executable, str(ROOT / "scripts" / "judge_mode.py"), "--out", str(out), *args]
    return subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)


def test_resume_after_crash(tmp_path):
    """Power loss while a unit runs -> that attempt is void and re-run; a crash after the record was written ->
    completed from the record, never re-run; every unit is counted exactly once."""
    base = ["--backend", "sim", "--camera-mode", "overhead_only", "--protocol", "ps_official", "--n-standard", "2",
            "--n-changed", "1", "--n-ablation", "0", "--sheets", "none", "--no-video", "--session", "s"]
    r = _judge(tmp_path, *base, crash="TS02_full:running")
    assert r.returncode == 3, r.stdout + r.stderr
    sess = tmp_path / "s"
    d = json.loads((sess / "session.json").read_text())
    st = {u["uid"]: u["state"] for u in d["units"]}
    assert st == {"TS01_full": "done", "TS02_full": "running", "TC01_full": "pending"}
    # resume, crash again right after TC01's record is written (before it is marked done)
    r = _judge(tmp_path, "--resume", str(sess), crash="TC01_full:recorded")
    assert r.returncode == 3, r.stdout + r.stderr
    r = _judge(tmp_path, "--resume", str(sess))
    assert r.returncode == 0, r.stdout + r.stderr
    d = json.loads((sess / "session.json").read_text())
    u = {x["uid"]: x for x in d["units"]}
    assert all(x["state"] == "done" for x in u.values())
    assert u["TS01_full"]["attempts"] == 1
    assert u["TS02_full"]["attempts"] == 2 and len(u["TS02_full"]["void"]) == 1        # void + re-run
    assert u["TC01_full"]["attempts"] == 1                                              # completed from its record
    sb = json.loads((sess / "scoreboard.json").read_text())
    assert sb["progress"] == dict(done=3, total=3, per_block={"standard": "2/2", "changed": "1/1"}) or \
        (sb["progress"]["done"] == 3 and sb["progress"]["total"] == 3)
    assert sb["blocks"]["standard"]["n"] == 2 and sb["blocks"]["changed"]["n"] == 1     # nothing double-counted
    assert sb["void_attempts"] == 1
    ev = [json.loads(x)["event"] for x in (sess / "journal.jsonl").read_text().splitlines()]
    assert ev.count("void") == 1 and "session_finished" in ev


def test_scenes_match_sim_test_and_sheets(tmp_path):
    """Nominal geometry: the generator gives exactly the sim test's scenes. A shifted calibrated base: scenes move
    with it and stay reachable + visible. Sheets: cover + true-scale tiles per trial."""
    from visor.finale.protocol import make_trials
    from visor.finale.scenegen import Geometry, generate_all
    from visor.finale.sheets import write_sheets
    from visor.sim.randomize import sample_scene
    from visor.sim.scene import Scene, make_reach_check
    trials = make_trials("ps_official", 1300000, n_standard=3, n_changed=5, n_ablation=0)
    g = Geometry.nominal()
    scenes = generate_all(trials, g)
    sc = Scene()
    chk = make_reach_check(sc)
    for t, s in zip(trials, scenes):
        assert s.cfg == sample_scene(t.seed, t.condition, chk).to_dict()
    g2 = Geometry(cam=g.cam, base=(0.02, 0.205, 0.10), source="shifted")
    moved = generate_all(trials, g2)
    for s in moved:
        assert s.checks["reachable"] and s.checks["visible"]["ok"]
        assert abs(s.base_before[2] - 0.10) < 1e-9
    pages = write_sheets(moved, tmp_path / "sheets.pdf", session="t", paper="A3")
    assert (tmp_path / "sheets.pdf").stat().st_size > 10_000
    assert all(p["pages"] >= 2 for p in pages.values())
    assert pages["TC04"]["payload"].startswith("VISOR|t|TC04|")


def test_placement_guide_synthetic_misplacement():
    """Mock rig: in-tolerance placements pass, out-of-tolerance / turned / swapped / missing objects are flagged."""
    from types import SimpleNamespace

    from run_real import _build_backend
    from visor.control.primitives import PARK_Q
    from visor.finale import guide
    from visor.finale.protocol import make_trials
    from visor.finale.scenegen import Geometry, generate_all
    from visor.modes import apply_mode
    from visor.paths import load_config
    from visor.sim.randomize import SceneConfig
    cfg = apply_mode(load_config("config.yaml"), "overhead_only")
    be, calib = _build_backend(SimpleNamespace(backend="mock", mock_seed=0, slow=False), cfg)
    geom = Geometry.from_calib(calib)
    scenes = generate_all(make_trials("ps_official", 1300100, n_standard=2, n_changed=2, n_ablation=0), geom)
    rng = np.random.default_rng(3)
    wrong = []
    for ts in scenes:
        t = ts.cfg
        cases = [(t, True), (guide.perturbed(t, rng, "cube", 0, 4, 5), True), (guide.perturbed(t, rng, "bin", 2, 7), True),
                 (guide.perturbed(t, rng, "cube", 1, 22), False), (guide.perturbed(t, rng, "cube", 2, 0, 35), False),
                 (guide.perturbed(t, rng, "bin", 0, 30), False), (guide.swapped(t, 0, 2), False)]
        for placed, want in cases:
            be.reset_episode(SceneConfig.from_dict(placed), PARK_Q)
            st = guide.compare(t, guide.measure(be, base=ts.base_after, frames=1))
            if st["placed"] != want:
                wrong.append((ts.trial_id, want, st))
    assert not wrong, wrong
