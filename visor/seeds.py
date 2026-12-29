"""Seed registry: every scene-seed range with its purpose, and a check-out rule for test ranges.

v4 slipped once (a perception check rendered scenes from the reserved test range). v5 prevents that structurally:

* every range is registered in ``results/seed_registry.json`` with ``kind`` = test | validation | practice | app;
* a script that evaluates on a **test** range must call :func:`checkout`, which refuses a range that was already used
  and refuses any use before the range's freeze record exists (``requires_freeze``);
* every other script that picks seeds calls :func:`guard_validation`, which refuses any seed inside a test range.

    from visor.seeds import checkout, guard_validation
    guard_validation(seeds)                              # validation / training / app: never a test seed
    rng = checkout("v5_test_official", by="scripts/evaluate_v5.py")   # once, after the freeze
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
REAL_BLOCK = 5000                         # seeds of one real trial session (visor.finale.protocol uses base .. base + 4240)
REGISTRY = ROOT / "results" / "seed_registry.json"


class SeedError(RuntimeError):
    """A seed range was about to be used against the rules."""


@dataclass
class SeedRange:
    name: str
    start: int
    stop: int                 # exclusive
    kind: str                 # test | validation | practice | app
    purpose: str
    used: bool = False
    used_at: str = ""
    used_by: str = ""
    requires_freeze: str = ""  # path (relative to the repo) that must exist before a test range is checked out

    def __contains__(self, seed: int) -> bool:
        return self.start <= int(seed) < self.stop


# The history up to v4 (all test ranges already used) and the v5 plan. Ranges may overlap in history; that is harmless
# because every historical test range is "used".
DEFAULT: list[SeedRange] = [
    SeedRange("v1_test", 900000, 910000, "test", "v1 one-time test", True, "v1", "v1"),
    SeedRange("v3_real_protocol", 940000, 950000, "practice", "real-arm protocol layouts and practice (941000+)"),
    SeedRange("v2_test", 950000, 960000, "test", "v2 one-time test", True, "v2", "v2"),
    SeedRange("v2_v3_val_disturb", 960000, 965000, "validation", "disturbance validation (8 types)"),
    SeedRange("v3_v4_val_wrist_mock", 965000, 970000, "validation", "wrist-critical and Mock validation"),
    SeedRange("v2_test_b", 970000, 980000, "test", "v2 test (disturbance / Mock)", True, "v2", "v2"),
    SeedRange("v3_test", 980000, 985000, "test", "v3 one-time test", True, "v3", "v3"),
    SeedRange("v3_test_b", 985000, 990000, "test", "v3 test (disturbance / Mock)", True, "v3", "v3"),
    SeedRange("v3_v4_val60", 990000, 990060, "validation", "60-scene validation (990000+1000*c+10*k up to 995090)"),
    SeedRange("v4_seed_slip", 995000, 996111, "test", "v4 perception check slip (995000-995110, 996000-996110)", True, "v4", "v4"),
    SeedRange("v4_test", 995200, 997000, "test", "v4 one-time test (unseen scenes)", True, "v4", "v4"),
    SeedRange("v4_test_disturb", 997000, 999000, "test", "v4 disturbance test", True, "v4", "v4"),
    SeedRange("v4_test_wrist", 999000, 1000000, "test", "v4 wrist-critical test", True, "v4", "v4"),
    SeedRange("val_std14", 850000, 851000, "validation", "14 v1/v2 scenes + regression guards"),
    SeedRange("val_perception", 851000, 860000, "validation", "perception validation (v4)"),
    SeedRange("app_random", 600000, 610000, "app", "Mission Control random scenes"),
    SeedRange("app_launch", 700000, 710000, "app", "launcher live scenes (launch_v4 / launch_v5)"),
    SeedRange("v5_val", 1050000, 1100000, "validation", "v5 finale-mirror validation (25 std + 25 changed + 10 ablation; mixed 25)"),
    SeedRange("v5_val_hard", 1060000, 1070000, "validation", "v5 harder wrist-critical validation"),
    SeedRange("v5_val_disturb", 1070000, 1080000, "validation", "v5 disturbance validation"),
    SeedRange("v5_test_official", 1100000, 1150000, "test", "v5 one-time test: ps_official 25+25, 10 ablation pairs, mixed, no-recal, Mock, fallback",
              requires_freeze="results/v5/freeze.json"),
    SeedRange("v5_test_disturb", 1150000, 1200000, "test", "v5 one-time disturbance test", requires_freeze="results/v5/freeze.json"),
    SeedRange("v5_test_wrist", 1200000, 1250000, "test", "v5 one-time harder wrist-critical test", requires_freeze="results/v5/freeze.json"),
    SeedRange("real_practice", 1300000, 1400000, "practice", "real-arm data collection and practice scenes (venue)"),
    SeedRange("real_trials", 1400000, 1500000, "test", "real-arm scored trials (finale)", requires_freeze="checkpoints/frozen/real_active.json"),
]


def _path(path: str | Path | None) -> Path:
    return Path(path or os.environ.get("VISOR_SEED_REGISTRY") or REGISTRY)


def load(path: str | Path | None = None) -> dict[str, SeedRange]:
    """The registry; created with :data:`DEFAULT` when missing, and new default ranges are added to an old file."""
    p = _path(path)
    have: dict[str, SeedRange] = {}
    if p.exists():
        for d in json.loads(p.read_text(encoding="utf-8"))["ranges"]:
            have[d["name"]] = SeedRange(**d)
    changed = not p.exists()
    for r in DEFAULT:
        if r.name not in have:
            have[r.name] = SeedRange(**asdict(r))
            changed = True
    if changed:
        save(have, p)
    return have


def save(reg: dict[str, SeedRange], path: str | Path | None = None) -> None:
    p = _path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    body = dict(note="Seed ranges and their use. Test ranges are checked out once through visor.seeds.checkout.",
                ranges=[asdict(r) for r in sorted(reg.values(), key=lambda r: (r.start, r.name))])
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(body, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def test_ranges_of(seed: int, reg: dict[str, SeedRange] | None = None) -> list[SeedRange]:
    reg = reg if reg is not None else load()
    return [r for r in reg.values() if r.kind == "test" and seed in r]


def guard_validation(seeds: Iterable[int], path: str | Path | None = None) -> None:
    """Raise :class:`SeedError` if any seed lies inside a test range (used or not)."""
    reg = load(path)
    bad = {}
    for s in seeds:
        for r in test_ranges_of(int(s), reg):
            bad.setdefault(r.name, []).append(int(s))
    if bad:
        raise SeedError("test seeds outside a checked-out test: " + ", ".join(f"{k} ({v[:3]}...)" for k, v in bad.items()))


def checkout(name: str, by: str, path: str | Path | None = None, root: Path = ROOT) -> SeedRange:
    """Check out a test range for its one use; refuses reuse and use before its freeze record exists."""
    reg = load(path)
    if name not in reg:
        raise SeedError(f"unknown seed range {name!r}")
    r = reg[name]
    if r.kind != "test":
        raise SeedError(f"{name} is a {r.kind} range; only test ranges are checked out")
    if r.used:
        raise SeedError(f"{name} was already used ({r.used_at}, {r.used_by}); test seeds are used once")
    if r.requires_freeze and not (root / r.requires_freeze).exists():
        raise SeedError(f"{name} needs the freeze record {r.requires_freeze} first")
    r.used, r.used_at, r.used_by = True, time.strftime("%Y-%m-%d %H:%M:%S"), by
    save(reg, path)
    return r


def claim_real_trials(by: str, sessions: Path, path: str | Path | None = None, root: Path = ROOT, active: Path | None = None) -> int:
    """Base seed of a new block of scored real-arm scenes. The freeze must be active, the range is checked out at the first
    session, and every session gets scenes that no session in ``sessions`` has used: scored scenes are never seen twice."""
    r = load(path)["real_trials"]
    if not (active or root / r.requires_freeze).exists():
        raise SeedError(f"real_trials needs the active freeze {r.requires_freeze} first")
    if not r.used:
        reg = load(path)
        r = reg["real_trials"]
        r.used, r.used_at, r.used_by = True, time.strftime("%Y-%m-%d %H:%M:%S"), by
        save(reg, path)
    taken = set()
    for p in Path(sessions).glob("*/session.json"):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("backend") == "real":
            taken.add((int(d["base_seed"]) - r.start) // REAL_BLOCK)
    k = max(taken, default=-1) + 1
    if r.start + (k + 1) * REAL_BLOCK > r.stop:
        raise SeedError("every scored scene of the real_trials range has been used")
    return r.start + k * REAL_BLOCK


def in_checked_out(seeds: Iterable[int], name: str, path: str | Path | None = None) -> None:
    """Raise unless every seed lies inside the (already checked-out) test range ``name``."""
    r = load(path)[name]
    if not r.used:
        raise SeedError(f"{name} has not been checked out")
    out = [s for s in seeds if s not in r]
    if out:
        raise SeedError(f"seeds outside {name}: {out[:5]}")
