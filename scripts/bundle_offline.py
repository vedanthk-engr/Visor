"""Offline bundle: everything the finale laptop needs, with no internet on the day.

    python scripts/bundle_offline.py build [--out dist/visor_v5_offline] [--no-wheels]
    python scripts/bundle_offline.py test  [--bundle dist/visor_v5_offline.zip] [--keep]

``build`` writes a folder and a zip with
  * the code at HEAD (``git archive``: tracked files only, so nothing half-edited slips in),
  * the model packs the config points at (working + frozen, both camera modes) and the real-rig freeze records,
  * the built Mission Control frontend (already tracked in visor/app/frontend/dist; no CDN at run time),
  * wheels for requirements.txt (``pip download``, needs the internet once, at build time) and the LeRobot set,
  * install.bat / install.sh (offline: ``pip install --no-index --find-links wheels``) and BUNDLE.json (hashes).

``test`` unpacks the zip into an empty temporary folder, makes a clean venv there, installs with ``--no-index``
(so a missing wheel fails the test), then runs: imports, the Mock pre-flight, one short sim episode and Mission Control
(headless, /api/status and the page). Writes results/v5/bundle_test.json.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEROBOT = ["lerobot==0.7.1", "rustypot", "draccus", "mergedeep", "typing-inspect", "mypy_extensions", "toml", "termcolor", "huggingface_hub"]
EXTRA_DIRS = ["checkpoints/v5", "checkpoints/frozen/v5", "checkpoints/real"]       # untracked model packs, if present
WIN = os.name == "nt"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def run(cmd, **kw):
    print("  $", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(cmd, check=True, **kw)


def build(out: Path, wheels: bool = True) -> Path:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    print(f"[bundle] code at {head[:10]}" + (" (working tree has uncommitted edits: they are NOT in the bundle)" if dirty else ""))
    tar = subprocess.run(["git", "archive", "--format=tar", "HEAD"], cwd=ROOT, capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(out / "visor", filter="data")
    for d in EXTRA_DIRS:
        src = ROOT / d
        if src.exists():
            shutil.copytree(src, out / "visor" / d, dirs_exist_ok=True, ignore=shutil.ignore_patterns("cand", "__pycache__"))
            print(f"[bundle] + {d}")
    if wheels:
        w = out / "wheels"
        run([sys.executable, "-m", "pip", "download", "-r", str(ROOT / "requirements.txt"), "-d", str(w), "--only-binary=:all:"])
        run([sys.executable, "-m", "pip", "download", "--no-deps", *LEROBOT, "-d", str(w)])
        run([sys.executable, "-m", "pip", "download", "playwright", "-d", str(w), "--only-binary=:all:"])
    (out / "install.bat").write_text(
        "@echo off\r\nREM Offline install: no internet needed. Python 3.12 must be installed.\r\n"
        "cd /d %~dp0visor\r\npy -3.12 -m venv .venv || python -m venv .venv\r\n"
        ".venv\\Scripts\\python -m pip install --no-index --find-links ..\\wheels -r requirements.txt || exit /b 1\r\n"
        ".venv\\Scripts\\python -m pip install --no-index --find-links ..\\wheels --no-deps " + " ".join(LEROBOT) + "\r\n"
        "echo Installed. Start with: scripts\\launch_v5.bat (in the visor folder)\r\n")
    (out / "install.sh").write_text(
        "#!/usr/bin/env sh\n# Offline install: no internet needed. Python 3.12 must be installed.\nset -e\ncd \"$(dirname \"$0\")/visor\"\n"
        "python3.12 -m venv .venv || python3 -m venv .venv\n.venv/bin/python -m pip install --no-index --find-links ../wheels -r requirements.txt\n"
        ".venv/bin/python -m pip install --no-index --find-links ../wheels --no-deps " + " ".join(LEROBOT) + " || true\n"
        "echo 'Installed. Start with: sh scripts/launch_v5.sh (in the visor folder)'\n")
    files = {str(p.relative_to(out)).replace("\\", "/"): sha(p) for p in sorted(out.rglob("*"))
             if p.is_file() and (p.suffix in (".pt", ".onnx", ".whl", ".json", ".npz") and "node_modules" not in p.parts)}
    (out / "BUNDLE.json").write_text(json.dumps(dict(git_commit=head, dirty_tree_excluded=bool(dirty), built=time.strftime("%F %T"),
                                                     python=sys.version.split()[0], files=files), indent=1))
    z = out.with_suffix(".zip")
    if z.exists():
        z.unlink()
    print(f"[bundle] zipping -> {z}")
    shutil.make_archive(str(out), "zip", out.parent, out.name)
    print(f"[bundle] {z} {z.stat().st_size / 1e6:.0f} MB")
    return z


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test(bundle: Path, keep: bool = False) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="visor_bundle_"))
    rep = dict(bundle=str(bundle), at=time.strftime("%F %T"), steps={}, ok=False)
    t0 = time.time()
    try:
        with zipfile.ZipFile(bundle) as z:
            z.extractall(tmp)
        top = next(p for p in tmp.iterdir() if p.is_dir())
        code = top / "visor"
        py = code / ".venv" / ("Scripts/python.exe" if WIN else "bin/python")
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
        env["PIP_NO_INDEX"] = "1"                         # a missing wheel must fail, not download
        step = lambda name, f: rep["steps"].__setitem__(name, f())
        step("venv", lambda: run([sys.executable, "-m", "venv", str(code / ".venv")]).returncode == 0)
        step("install", lambda: run([str(py), "-m", "pip", "install", "-q", "--no-index", "--find-links", str(top / "wheels"), "-r",
                                     str(code / "requirements.txt")], env=env).returncode == 0)
        step("imports", lambda: run([str(py), "-c", "import mujoco, onnxruntime, cv2, fastapi, visor.planning.mpc, visor.app.server; print('ok')"],
                                    cwd=code, env=env).returncode == 0)
        pf = subprocess.run([str(py), "scripts/preflight.py", "--json", "--camera-mode", "overhead_wrist"], cwd=code, env=env,
                            capture_output=True, text=True, timeout=600)
        k = pf.stdout.find("{\n")
        verdict = json.loads(pf.stdout[k:]).get("verdict") if k >= 0 else f"no output: {pf.stderr[-300:]}"
        rep["steps"]["preflight_mock"] = verdict
        ep = subprocess.run([str(py), "scripts/whatif.py", "--seed", "1300003", "--step", "2", "--json"], cwd=code, env=env,
                            capture_output=True, text=True, timeout=600)
        rep["steps"]["sim_decision"] = ep.returncode == 0
        port = _free_port()
        app = subprocess.Popen([str(py), "-m", "visor.app", "--headless", "--port", str(port)], cwd=code, env=env,
                               creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if WIN else 0)
        try:
            st, page = None, ""
            for _ in range(180):
                try:
                    st = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=2)).get("state")
                    if st and st != "booting":
                        page = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5).read().decode("utf-8", "replace")
                        break
                except OSError:
                    pass
                time.sleep(1)
            rep["steps"]["app_state"] = st
            rep["steps"]["app_page"] = "<div id=\"root\">" in page or "id=root" in page
            rep["steps"]["no_cdn"] = not any(h in page for h in ("https://cdn", "unpkg.com", "jsdelivr", "googleapis"))
        finally:
            if WIN:
                subprocess.run(["taskkill", "/PID", str(app.pid), "/T", "/F"], capture_output=True)
            else:
                app.kill()
        s = rep["steps"]
        rep["ok"] = bool(s.get("install") and s.get("imports") and s.get("sim_decision") and s.get("app_state") not in (None, "booting")
                         and s.get("app_page") and s.get("no_cdn") and s.get("preflight_mock") in ("pass", "warn"))
    except Exception as e:                                   # the report says what failed
        rep["error"] = repr(e)
    finally:
        rep["seconds"] = round(time.time() - t0)
        if not keep:
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            rep["folder"] = str(tmp)
    out = ROOT / "results" / "v5" / "bundle_test.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", default=str(ROOT / "dist" / "visor_v5_offline"))
    b.add_argument("--no-wheels", action="store_true")
    t = sub.add_parser("test")
    t.add_argument("--bundle", default=str(ROOT / "dist" / "visor_v5_offline.zip"))
    t.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    if a.cmd == "build":
        build(Path(a.out), not a.no_wheels)
    else:
        sys.exit(0 if test(Path(a.bundle), a.keep)["ok"] else 1)


if __name__ == "__main__":
    main()
