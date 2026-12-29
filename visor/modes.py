"""Camera modes and their model sets.

Every mode has its own folder of models (world model, touch classifier, surprise thresholds, wrist networks) with a
``manifest.json`` that names the mode, the inputs and the hash of every file. :func:`load_pack` refuses a folder whose
manifest belongs to another mode, or whose files were changed after the manifest was written.

    checkpoints/v4/<mode>/          working set (training, validation)
    checkpoints/frozen/v4/<mode>/   frozen for the one-time test; used by default as soon as it exists
    checkpoints/frozen/v3           the v3 system: no manifest, always ``overhead_only``
"""
from __future__ import annotations

import copy
import json
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from visor.cameras import MODES, mode_of

ROOT = Path(__file__).resolve().parents[1]
WM = "visor_wm.pt"
REQUIRED = (WM, "touch.pt", "conformal.json", "surprise_threshold.json")
OPTIONAL = ("wrist.onnx", "wrist.json", "events.json", "student.pt", "residual.pt")
V3 = ROOT / "checkpoints" / "frozen" / "v3"


class ModeMismatch(RuntimeError):
    """A model set of one camera mode was about to be used in the other."""


class ManifestError(RuntimeError):
    """A model set is incomplete or was changed after its manifest was written."""


@dataclass
class ModePack:
    """One verified model set."""
    mode: str
    root: Path
    name: str
    manifest: dict = field(default_factory=dict)

    @property
    def wm(self) -> str:
        return str(self.root / WM)

    def file(self, name: str) -> Path | None:
        p = self.root / name
        return p if p.exists() else None

    def config(self, cfg: dict) -> dict:
        """``cfg`` for this pack: the mode, its files and the planner settings it was validated with."""
        c = copy.deepcopy(cfg)
        c["camera_mode"] = self.mode
        c["pack"] = str(self.root)
        up = c.setdefault("upgrades", {})
        up["touch_ckpt"] = str(self.root / "touch.pt")
        for k, v in (self.manifest.get("settings") or {}).items():       # e.g. {"planner.weights.collision": 4.0}
            d = c
            *head, last = k.split(".")
            for h in head:
                d = d.setdefault(h, {})
            d[last] = v
        return c


def _hash(p: Path) -> str:
    from visor.models.ensemble import file_hash
    return file_hash(str(p))


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def write_manifest(root: Path, mode: str, settings: dict | None = None, note: str = "") -> dict:
    root = Path(root)
    files = {n: _hash(root / n) for n in REQUIRED + OPTIONAL if (root / n).exists()}
    missing = [n for n in REQUIRED if n not in files]
    if missing:
        raise ManifestError(f"{root}: missing {missing}")
    inputs = ["overhead RGB", "joint encoders", "gripper load"] + (["wrist RGB"] if mode == "overhead_wrist" else [])
    m = dict(mode=mode, inputs=inputs, files=files, settings=settings or {}, git_commit=git_commit(),
             created=time.strftime("%Y-%m-%d %H:%M:%S"), note=note)
    (root / "manifest.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    return m


def load_pack(root: str | Path, mode: str) -> ModePack:
    """Open a model set for ``mode``; raises :class:`ModeMismatch` / :class:`ManifestError`."""
    if mode not in MODES:
        raise ValueError(mode)
    root = Path(root)
    root = root if root.is_absolute() else ROOT / root
    if root.resolve() == V3.resolve():
        if mode != "overhead_only":
            raise ModeMismatch("the v3 model set was trained for overhead_only")
        return ModePack(mode, root, "v3 frozen")
    p = root / "manifest.json"
    if not p.exists():
        raise ManifestError(f"{root}: no manifest.json")
    m = json.loads(p.read_text(encoding="utf-8"))
    if m.get("mode") != mode:
        raise ModeMismatch(f"{root.name}: models for {m.get('mode')!r}, active camera mode is {mode!r}")
    for n, h in m["files"].items():
        if not (root / n).exists():
            raise ManifestError(f"{root}: {n} is missing")
        if _hash(root / n) != h:
            raise ManifestError(f"{root}: {n} was changed after the manifest was written")
    return ModePack(mode, root, _label(root) + m["files"][WM][:8], m)


def _label(root: Path) -> str:
    """"v5 frozen " etc.: the version is in the folder's name (checkpoints/frozen/v5/..., checkpoints/v4/...)."""
    ver = next((p for p in reversed(root.parts) if p[:1] == "v" and p[1:].isdigit()), "v5")
    return f"{ver} frozen " if "frozen" in root.parts else f"{ver} "


def find_pack(cfg: dict, mode: str | None = None, which: str = "auto") -> ModePack:
    """``which``: auto (frozen if it exists, else working set), frozen, working, v3, or a folder."""
    mode = mode or mode_of(cfg)
    P = cfg.get("paths", {})
    frozen, work = ROOT / P.get("frozen", "checkpoints/frozen/v4") / mode, ROOT / P.get("checkpoints", "checkpoints/v4") / mode
    if which == "v3":
        return load_pack(V3, mode)
    if which == "frozen" or (which == "auto" and (frozen / "manifest.json").exists()):
        return load_pack(frozen, mode)
    if which in ("auto", "working"):
        return load_pack(work, mode)
    return load_pack(which, mode)


def update_pack(cfg: dict, mode: str, files: dict[str, str | Path], settings: dict | None = None, note: str = "") -> ModePack:
    """Copy ``files`` ({name in the pack: source}) into the working set of ``mode`` and rewrite its manifest."""
    root = ROOT / cfg["paths"]["checkpoints"] / mode
    root.mkdir(parents=True, exist_ok=True)
    old = {}
    if (root / "manifest.json").exists():
        old = json.loads((root / "manifest.json").read_text(encoding="utf-8")).get("settings", {})
    for n, src in files.items():
        if Path(src).resolve() != (root / n).resolve():
            shutil.copyfile(src, root / n)
    write_manifest(root, mode, {**old, **(settings or {})}, note)
    return load_pack(root, mode)


def load_mode(cfg: dict, which: str = "auto", ckpt: str | None = None, models: bool = True):
    """Everything an agent needs in the configured mode: ``(pack, cfg, world model, fallback)``.

    ``fallback`` is the ``(cfg, world model)`` pair of overhead_only that takes over when the wrist camera fails;
    None in overhead_only. Use as ``ag = VisorAgent(be, cfg, wm, ...); ag.fallback = fallback``."""
    from visor.models.ensemble import WorldModelEnsemble
    pack = find_pack(cfg, None, which)
    load = lambda p: WorldModelEnsemble.load(p) if models else None
    fb = None
    if pack.mode == "overhead_wrist":
        o = find_pack(cfg, "overhead_only", which if which in ("auto", "frozen", "working") else "auto")
        fb = (o.config(cfg), load(o.wm))
    return pack, pack.config(cfg), load(ckpt or pack.wm), fb


# ---------------------------------------------------------------------- command line
def add_mode_arg(ap) -> None:
    ap.add_argument("--camera-mode", "--camera_mode", dest="camera_mode", choices=MODES, default=None,
                    help="overhead_wrist (default) or overhead_only")


def apply_mode(cfg: dict, mode: str | None) -> dict:
    """Set the camera mode from the command line (None keeps the configured one)."""
    if mode:
        cfg["camera_mode"] = mode
    mode_of(cfg)
    return cfg
