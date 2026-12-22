"""make_report_v5 builds from validation runs and from Judge sessions, and the judge pack has its index."""
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("mr5", Path(__file__).resolve().parents[1] / "scripts/make_report_v5.py")
mr5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr5)


def test_failure_categories():
    assert mr5.failure_category({"safety": {"operator_estop": 1}}).startswith("stopped")
    assert mr5.failure_category({"calib": {"trans_err_mm": 14.0, "yaw_err_deg": 5.8}}).startswith("base calibration")
    assert mr5.failure_category({"end": {"perceived_sorted": [True] * 3, "gt_sorted": [True, False, True]}}).startswith("perception")
    assert mr5.failure_category({"stalls": 2}).startswith("stalled")


@pytest.mark.parametrize("src", ["results/v5/val/baseline_v4_overhead_wrist.json", "results/v5/trials/ui_human_test"])
def test_report_and_pack(tmp_path, src):
    if not Path(src).exists():
        pytest.skip(f"{src} not present")
    runs = mr5.discover([src])
    assert runs and all(r["rows"] for r in runs)
    out = mr5.build(runs, tmp_path / "r.html", "t")
    text = out.read_text(encoding="utf-8")
    for h in ("One-time test after the freeze", "Judge Mode sessions and runs", "Per condition, with planning latency", "Limitations and failure analysis", "Real vs simulation"):
        assert h in text
    d = mr5.judge_pack(runs, out, tmp_path / "pack", videos=0)
    assert (d / "INDEX.html").exists() and (d / "scorecards.pdf").stat().st_size > 1000 and (d / "videos.html").exists()
