"""Freeze record and guard for the scored trials.

``freeze()`` copies the model packs, config and calibration into ``checkpoints/frozen/<name>/`` and writes
``freeze.json``: SHA-256 of every copied file, a hash of all code (``visor/**/*.py``, ``scripts/*.py``), the git commit
and whether the tree was clean. ``checkpoints/frozen/real_active.json`` (or the ``active`` file given) points to it.

While a freeze is active:
* :class:`FreezeGuard` ``.verify()`` must pass before every trial (frozen files unchanged, code unchanged since the
  freeze); the trial runner loads models only from the freeze folder;
* :func:`assert_can_train` refuses any training / fine-tuning write (``FreezeActive``).
Releasing a freeze (after the finale) needs a typed reason and is logged in the record.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ACTIVE = ROOT / "checkpoints" / "frozen" / "real_active.json"


class FreezeActive(RuntimeError):
    """Training or writing models while the trial freeze is active."""


class FreezeViolation(RuntimeError):
    """Frozen files or code changed after the freeze."""


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def code_files(root: Path = ROOT) -> list[Path]:
    out = [p for p in (root / "visor").rglob("*.py") if "__pycache__" not in p.parts]
    out += [p for p in (root / "scripts").glob("*.py")]
    return sorted(out)


def code_hash(root: Path = ROOT) -> str:
    h = hashlib.sha256()
    for p in code_files(root):
        h.update(str(p.relative_to(root)).replace("\\", "/").encode())
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def _git(*a, root: Path = ROOT) -> str:
    try:
        return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def freeze(name: str, packs: dict[str, Path], config: Path, calib: Path | None, root: Path = ROOT, active: Path | None = None,
           note: str = "", dest: Path | None = None) -> dict:
    """Copy ``packs`` ({camera_mode: folder}), ``config`` and ``calib`` into checkpoints/frozen/<name> (or ``dest``,
    e.g. a rehearsal session folder) and activate it through ``active``."""
    dst = Path(dest).resolve() if dest is not None else root / "checkpoints" / "frozen" / name
    if dst.exists():
        raise FileExistsError(f"{dst} exists: a freeze is never overwritten; use a new name")
    dst.mkdir(parents=True)
    for mode, src in packs.items():
        shutil.copytree(src, dst / mode, ignore=shutil.ignore_patterns("*.tmp"))
    shutil.copyfile(config, dst / "config.yaml")
    if calib is not None and Path(calib).exists():
        shutil.copytree(calib, dst / "calib", ignore=shutil.ignore_patterns("camera_tests", "*.tmp", "*.png", "*.jpg"))
    files = {str(p.relative_to(dst)).replace("\\", "/"): sha256(p) for p in sorted(dst.rglob("*")) if p.is_file()}
    try:
        rel = str(dst.relative_to(Path(root).resolve())).replace("\\", "/")
    except ValueError:                     # a folder outside the repository (e.g. a test's temporary session)
        rel = str(dst).replace("\\", "/")
    rec = dict(name=name, path=rel, modes=sorted(packs), files=files,
               code_hash=code_hash(root), n_code_files=len(code_files(root)), git_commit=_git("rev-parse", "HEAD", root=root),
               git_clean=_git("status", "--porcelain", "--", "visor", "scripts", "config.yaml", root=root) == "",
               frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"), note=note, active=True, released=None)
    (dst / "freeze.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    act = active or root / "checkpoints" / "frozen" / "real_active.json"
    act.parent.mkdir(parents=True, exist_ok=True)
    act.write_text(json.dumps(dict(name=name, path=rec["path"], frozen_at=rec["frozen_at"]), indent=1), encoding="utf-8")
    return rec


def active_record(root: Path = ROOT, active: Path | None = None) -> dict | None:
    act = active or root / "checkpoints" / "frozen" / "real_active.json"
    if not act.exists():
        return None
    a = json.loads(act.read_text(encoding="utf-8"))
    p = root / a["path"] / "freeze.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text(encoding="utf-8"))
    return r if r.get("active") else None


class FreezeGuard:
    """Verifies the active freeze; the only way the trial runner gets its models."""

    def __init__(self, root: Path = ROOT, active: Path | None = None):
        self.root = root
        self.active = active
        self.record = active_record(root, active)

    @property
    def frozen(self) -> bool:
        return self.record is not None

    @property
    def folder(self) -> Path:
        return self.root / self.record["path"]

    def problems(self) -> list[str]:
        if self.record is None:
            return ["no active freeze: run scripts/freeze_real.py first"]
        out = []
        for rel, h in self.record["files"].items():
            p = self.folder / rel
            if not p.exists():
                out.append(f"missing frozen file {rel}")
            elif sha256(p) != h:
                out.append(f"frozen file changed: {rel}")
        now = code_hash(self.root)
        if now != self.record["code_hash"]:
            out.append("code changed since the freeze (visor/ or scripts/)")
        return out

    def verify(self) -> dict:
        p = self.problems()
        if p:
            raise FreezeViolation("; ".join(p))
        return dict(name=self.record["name"], code_hash=self.record["code_hash"][:12], git_commit=self.record["git_commit"][:10],
                    frozen_at=self.record["frozen_at"], wm={m: self.record["files"].get(f"{m}/visor_wm.pt", "")[:12] for m in self.record["modes"]})

    def pack(self, mode: str):
        """The frozen model set of ``mode`` (verified)."""
        from visor.modes import load_pack
        self.verify()
        return load_pack(self.folder / mode, mode)

    def config(self) -> dict:
        import yaml
        self.verify()
        return yaml.safe_load((self.folder / "config.yaml").read_text(encoding="utf-8"))

    def calib_dir(self) -> Path | None:
        p = self.folder / "calib"
        return p if p.exists() else None

    def release(self, reason: str) -> None:
        if not reason.strip():
            raise ValueError("a reason is needed to release the freeze")
        r = self.record
        r["active"], r["released"] = False, dict(at=time.strftime("%Y-%m-%d %H:%M:%S"), reason=reason)
        (self.folder / "freeze.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
        act = self.active or self.root / "checkpoints" / "frozen" / "real_active.json"
        if act.exists():
            os.remove(act)


def assert_can_train(what: str = "training", root: Path = ROOT, active: Path | None = None) -> None:
    r = active_record(root, active)
    if r is not None:
        raise FreezeActive(f"{what} refused: the trial freeze '{r['name']}' ({r['frozen_at']}) is active. Models must not change "
                           "during the scored trials. After the finale: python scripts/freeze_real.py --release \"reason\"")
