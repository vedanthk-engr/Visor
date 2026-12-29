"""Judge Mode: run a finale trial protocol (ps_official / ps_mixed / no_recal) with placement sheets, the on-screen
placement guide, automatic scoring + operator confirmation, per-trial records + video, a live scoreboard and
crash-safe resume.

Rehearsal (nothing physical moves):
    python scripts/judge_mode.py --backend sim  --camera-mode overhead_only --protocol ps_official --freeze working
    python scripts/judge_mode.py --backend mock --camera-mode overhead_wrist --protocol ps_official --freeze working
Real finale trials (arm moves; typed confirmation; models only from the active freeze; trial speed profile):
    python scripts/freeze_real.py --packs checkpoints/real/<stamp>         # once, after the venue fine-tune
    python scripts/judge_mode.py --backend real --real --camera-mode overhead_wrist --protocol ps_official --app
Resume after a crash / power loss (continues at the next unit, the interrupted one is void and re-run):
    python scripts/judge_mode.py --resume results/v5/trials/<session>

Seeds: sim/Mock rehearsals use the practice range (1300000+); real trials the real_trials range (1400000+, needs the
active real freeze). Neither is a test range.
"""
from __future__ import annotations

import argparse
import json
import zlib
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from visor.modes import MODES, add_mode_arg, apply_mode  # noqa: E402
from visor.paths import load_config  # noqa: E402


def load_models(guard, mode: str) -> dict:
    """Config, world model and wrist fallback - only from the verified freeze."""
    from visor.models.ensemble import WorldModelEnsemble
    base_cfg = apply_mode(guard.config(), mode)
    pack = guard.pack(mode)
    cfg = pack.config(base_cfg)
    fb = None
    if mode == "overhead_wrist" and "overhead_only" in guard.record["modes"]:
        o = guard.pack("overhead_only")
        fb = (o.config(apply_mode(guard.config(), "overhead_only")), WorldModelEnsemble.load(o.wm))
    return dict(cfg=cfg, wm=WorldModelEnsemble.load(pack.wm), fallback=fb, pack=str(pack.root))


def rehearsal_freeze(folder: Path, cfg_path: str, calib: Path | None, modes: list[str]):
    """Freeze the working model sets into the session folder (rehearsals only; does not block training)."""
    from visor.finale.freeze import FreezeGuard, freeze
    from visor.modes import find_pack
    cfg = load_config(cfg_path)
    packs = {m: find_pack(apply_mode(dict(cfg), m), m, "working").root for m in modes}
    act = folder / "freeze_active.json"
    if not act.exists():
        freeze(f"rehearsal_{folder.name}", packs, Path(cfg_path), calib, root=ROOT, active=act,
               note="rehearsal freeze (session folder); not the real-trial freeze", dest=folder / "freeze")
    return FreezeGuard(ROOT, act)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["sim", "mock", "real"], default="sim")
    ap.add_argument("--real", action="store_true", help="required with --backend real: the arm moves")
    ap.add_argument("--protocol", choices=["ps_official", "ps_mixed", "no_recal"], default="ps_official")
    ap.add_argument("--base-seed", type=int, default=None)
    ap.add_argument("--n-standard", type=int, default=25)
    ap.add_argument("--n-changed", type=int, default=25)
    ap.add_argument("--n-ablation", type=int, default=10)
    ap.add_argument("--n-mixed", type=int, default=25)
    ap.add_argument("--n-norecal", type=int, default=5)
    ap.add_argument("--freeze", default=None, help="'active' (real trials: checkpoints/frozen/real_active.json) or "
                                                    "'working' (rehearsal: freeze the working sets into the session)")
    ap.add_argument("--session", default=None, help="session folder name (default: time stamp)")
    ap.add_argument("--resume", default=None, help="session folder to resume")
    ap.add_argument("--out", default=None, help="parent folder of the session (default results/v5/trials)")
    ap.add_argument("--operator", choices=["mock", "human"], default=None)
    ap.add_argument("--misplace", type=float, default=0.25, help="mock operator: chance an object is placed out of tolerance")
    ap.add_argument("--sheets", choices=["A3", "A4", "none"], default="A3")
    ap.add_argument("--render-check", action="store_true", help="scene generator: twin-render detection check")
    ap.add_argument("--max-units", type=int, default=None)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--screen", action="store_true", help="also record the Mission Control screen (real trials)")
    ap.add_argument("--profile", choices=["demo", "medium", "trial"], default="trial")
    ap.add_argument("--mock_seed", type=int, default=0)
    ap.add_argument("--app", action="store_true", help="serve Mission Control with Judge Mode")
    ap.add_argument("--realtime", action="store_true", help="Mock/simulation with --app: no faster than the clock (for an audience)")
    ap.add_argument("--port", type=int, default=8765, help="port of Mission Control with --app")
    ap.add_argument("--fixed-base", action="store_true", help="base clamped (touch calibration): leave out the scenes that move the base")
    ap.add_argument("--config", default="config.yaml")
    add_mode_arg(ap)
    a = ap.parse_args()

    from visor.finale.runner import RESULTS, HumanOperator, MockOperator, Runner, Session, trials_for
    from visor.finale.scenegen import Geometry, generate_all

    if a.resume:
        folder = Path(a.resume)
        sess = Session(folder)
        d = sess.data
        a.backend, a.camera_mode, a.protocol = d["backend"], d["camera_mode"], d["protocol"]
        print(f"[judge] resuming {folder} ({a.protocol}, {a.backend}, {a.camera_mode})")
    else:
        sess = None
    if a.backend == "real" and not a.real:
        sys.exit("--backend real moves the arm: add --real (and expect a typed confirmation).")
    cfg_live = apply_mode(load_config(a.config), a.camera_mode)
    mode = cfg_live["camera_mode"]
    hw = cfg_live.get("hw", {})
    calib = Path(hw.get("calib_dir", "calib")) / ("mock" if a.backend == "mock" else "")

    # ---------------- freeze (models come only from here)
    from visor.finale.freeze import FreezeGuard
    stamp = a.session or time.strftime("%Y%m%d_%H%M%S") + f"_{a.backend}_{mode}_{a.protocol}"
    folder = Path(a.resume) if a.resume else Path(a.out or RESULTS) / stamp
    which = a.freeze or ("active" if a.backend == "real" else "working")
    if a.backend == "real" and which != "active":
        sys.exit("real trials use only the active real freeze (scripts/freeze_real.py).")
    if which == "active":
        guard_f = FreezeGuard(ROOT)
    else:
        folder.mkdir(parents=True, exist_ok=True)
        modes = [mode] + (["overhead_only"] if mode == "overhead_wrist" else [])
        guard_f = rehearsal_freeze(folder, a.config, calib if a.backend != "sim" else None, modes)
    fz = guard_f.verify()
    print(f"[judge] freeze {fz['name']} verified (code {fz['code_hash']}, models {fz['wm']})")
    models = load_models(guard_f, mode)

    # ---------------- real-arm gates (same as run_real.py)
    if a.backend == "real":
        from run_real import UNLOCK_N, confirm, read_unlock
        u = read_unlock(calib)
        if not u.get("unlocked"):
            sys.exit(f"Normal speed is locked ({u.get('clean_slow_episodes', 0)}/{UNLOCK_N} clean slow episodes): "
                     "run scripts/run_real.py --real --slow first.")
        confirm("TRIAL", "Finale trials: the arm WILL MOVE at the trial speed profile through the safety layer.\n"
                         "Check: workspace clear, stop button in reach, camera fixed and calibrated, freeze verified.")

    # ---------------- backend
    truth = None
    guard = None
    if a.backend == "sim":
        from visor.sim.scene import Scene
        be = Scene()
        truth = lambda: int(be.sorted_mask().sum())            # noqa: E731
        geom = Geometry.nominal(be)
    else:
        from run_real import build_backend
        ns = argparse.Namespace(backend=a.backend, mock_seed=a.mock_seed, slow=False, wrist_fault=None)
        be, calib = build_backend(ns, cfg_live)
        geom = Geometry.from_calib(calib)
        if a.backend == "mock":
            truth = lambda: int(be.gt_sorted().sum())         # noqa: E731  the hidden Mock world (the operator's eyes)
        be.safety.connect()
        from visor.safety.guard import from_config
        guard = from_config(be, cfg_live, calib, a.profile, on_event=lambda e: print(f"[safety] {e}"),
                            start_devices=a.backend == "real")
        if a.backend == "real":
            from visor.safety.guard import start_terminal_keys
            start_terminal_keys(guard)

    # ---------------- session
    if sess is None:
        from visor.seeds import claim_real_trials, guard_validation, in_checked_out
        base = claim_real_trials("judge_mode", folder.parent) if a.backend == "real" else 1300000
        base = a.base_seed if a.base_seed is not None else base
        counts = dict(n_standard=a.n_standard, n_changed=a.n_changed, n_ablation=a.n_ablation, n_mixed=a.n_mixed,
                      n_norecal=a.n_norecal)
        trials = trials_for(a.protocol, base, counts)
        moved = [t.trial_id for t in trials if t.condition in ("base_relocation", "combined")]
        if a.fixed_base:
            trials = [t for t in trials if t.trial_id not in moved]
            print(f"[judge] fixed base: {len(moved)} scenes that move the base are LEFT OUT: {', '.join(moved)}")
        elif moved and getattr(be, "fixed_base", None) is not None:
            sys.exit(f"{len(moved)} scenes move the base, but the base was measured by touch and cannot be found again without the "
                     "wrist marker. Add --fixed-base to leave them out (the protocol is then incomplete: tell the judges).")
        seeds = [t.seed for t in trials]
        in_checked_out(seeds, "real_trials") if a.backend == "real" else guard_validation(seeds)
        from visor.hw.camera_guard import camera_down
        t0 = time.time()
        scenes = generate_all(trials, geom, render_check=a.render_check,
                              camera_down=camera_down(cfg_live.get("hw", {}), a.backend == "real"))
        print(f"[judge] {len(trials)} trials, scenes checked in {time.time() - t0:.1f} s on {geom.source}")
        sess = Session.create(folder, a.protocol, base, a.backend, mode, scenes, trials, fz, geom.to_dict(), counts)
        if a.sheets != "none":
            from visor.finale.sheets import write_sheets
            pages = write_sheets(scenes, folder / "sheets.pdf", session=sess.data["id"], paper=a.sheets)
            print(f"[judge] placement sheets: {folder / 'sheets.pdf'} ({sum(p['pages'] for p in pages.values())} pages)")
    op_kind = a.operator or ("human" if a.backend == "real" else "mock")
    op = MockOperator(seed=zlib.crc32(sess.data["id"].encode()), misplace=a.misplace) if op_kind == "mock" else HumanOperator(sess.dir)

    gw = live = None
    if a.app:
        from run_real import serve_app
        from visor.telemetry.bus import Bus
        from visor.finale.liveview import LiveView
        bus = Bus()
        gw = serve_app(a.config, bus, getattr(be, "safety", None), cfg_live, a.port)
        gw.guard = guard
        live = LiveView(gw, bus, a.backend, sess.data["id"], a.realtime)
        (ROOT / "results" / "v5" / "trials" / "current.json").write_text(json.dumps(dict(session=str(sess.dir))))
        gw.push_status(drive="trial", profile=a.profile, trial_session=sess.data["id"],
                       freeze=dict(name=fz.get("name"), code_hash=fz.get("code_hash"), wm=fz.get("wm")) if isinstance(fz, dict) else None)

    runner = Runner(sess, be, models, guard_f, op, guard=guard, video=not a.no_video, screen=a.screen, truth=truth,
                    on_event=lambda e: None, live=live)
    try:
        sb = runner.run(max_units=a.max_units)
    finally:
        if getattr(be, "safety", None) is not None:
            be.safety.stop(True, "judge_mode exit")
        if guard is not None:
            guard.close()
    sc = sb.get("score_estimate", {})
    print(f"[judge] {sb['progress']['done']}/{sb['progress']['total']} units done · score so far {sc} · "
          f"overrides {sb['overrides']} · void attempts {sb['void_attempts']}")
    if "ablation" in sb:
        ab = sb["ablation"]
        print(f"[judge] ablation full {ab['full']} vs prediction-off {ab['off']} of {len(ab['pairs'])} pairs, p={ab['p_mcnemar']}")
    print(f"[judge] session folder: {sess.dir}")


if __name__ == "__main__":
    main()
