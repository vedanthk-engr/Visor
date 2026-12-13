"""One-command launcher.

  python scripts/launch_all.py            open the report and start the live interactive viewer (needs a checkpoint)
  python scripts/launch_all.py --rebuild  run the whole pipeline first: data -> training -> calibration ->
                                          frozen evaluation -> prediction evidence -> videos -> report
"""
import argparse
import subprocess
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(*args):
    print(">>", " ".join(args), flush=True)
    subprocess.run([PY, "-u", *args], cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--no-viewer", action="store_true")
    a = ap.parse_args()
    if a.rebuild:
        run("scripts/collect_data.py")
        run("scripts/train.py")
        run("scripts/collect_onpolicy.py", "--n", "120")
        run("scripts/train.py")
        run("scripts/calibrate_surprise.py")
        run("scripts/evaluate.py")
        run("scripts/prediction_evidence.py")
        run("scripts/run_demo.py", "--condition", "combined", "--out", "outputs/demo_dashboard.mp4")
        run("scripts/run_demo.py", "--perturb", "--condition", "standard", "--out", "outputs/demo_surprise.mp4")
    if not (ROOT / "outputs/report.html").exists() or a.rebuild:
        run("scripts/make_report.py")
    webbrowser.open((ROOT / "outputs/report.html").as_uri())
    if not a.no_viewer:
        run("scripts/run_demo.py", "--viewer")


if __name__ == "__main__":
    main()
