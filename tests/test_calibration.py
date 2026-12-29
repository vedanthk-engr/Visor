"""Stage 4 acceptance on the Mock rig: every calibration sub-command produces its file and recovers the hidden
camera / base pose. Operational criteria (see DECISIONS.md): table points located within 2 mm, base yaw within 1 deg
(shoulder-pan encoder offset is indistinguishable from base yaw and is accounted for), marker FK-vs-camera < 5 mm."""
import json

import pytest

from visor.hw.calibrate import run_all_mock


@pytest.mark.parametrize("seed", [5])
def test_mock_calibration_chain(tmp_path, seed):
    res = run_all_mock(seed=seed, out_dir=tmp_path)
    assert all(r["ok"] for r in res.values()), {k: r.get("error") for k, r in res.items()}
    for f in ("camera.yaml", "table.yaml", "base_pose.json", "joints.json", "colors.yaml"):
        assert (tmp_path / f).exists(), f
    assert res["intrinsics"]["truth_check"]["fx_err_pct"] < 0.5
    t = res["table"]["truth_check"]
    assert t["table_point_err_mm_mean"] < 2.0 and t["cam_rot_err_deg"] < 1.0, t
    b = res["base"]["truth_check"]
    assert b["base_yaw_err_deg_pan_offset_adjusted"] < 1.0, b
    assert res["base"]["residuals"]["rms_mm"] < 2.0
    assert res["joints"]["residuals"]["rms_mm"] < 5.0
    json.loads((tmp_path / "base_pose.json").read_text())


def test_checker_shots_refuse_a_moving_or_bent_board(tmp_path):
    """A hand-held board on the real camera: each picture is checked before it is used."""
    from types import SimpleNamespace

    import cv2
    import numpy as np

    from visor.hw import calibrate as C
    from visor.hw.calib_targets import checker_image, checker_object_points
    objp = checker_object_points()
    flat = cv2.cvtColor(np.pad(checker_image(px_per_mm=2), 120, constant_values=255), cv2.COLOR_GRAY2RGB)
    y, x = np.mgrid[:flat.shape[0], :flat.shape[1]].astype(np.float32)
    bent = cv2.remap(flat, x, y + 8 * np.sin(np.pi * x / flat.shape[1] * 2), cv2.INTER_LINEAR, borderValue=(255,) * 3)

    def cam(pics):
        n = iter(range(99))
        return SimpleNamespace(read=lambda: SimpleNamespace(rgb=pics[next(n) % len(pics)]))
    assert C.checker_shot(cam([flat]), objp)[0] is not None
    assert "moved" in C.checker_shot(cam([flat, np.roll(flat, 12, 1)]), objp)[1]
    assert "not flat" in C.checker_shot(cam([bent]), objp)[1]
    assert "not visible" in C.checker_shot(cam([np.full_like(flat, 200)]), objp)[1]
