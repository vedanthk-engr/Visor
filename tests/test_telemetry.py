"""Stage 9: record -> replay gives the identical message sequence; throughput >= 50 Hz joints + 15 Hz frames, no drops."""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.telemetry import schema as S  # noqa: E402
from visor.telemetry.bus import Bus, Recorder  # noqa: E402
from visor.telemetry.replay import Replay  # noqa: E402


def _jpeg(seed: int) -> bytes:
    img = np.random.default_rng(seed).integers(0, 255, (120, 160, 3), dtype=np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


def test_record_replay_identical(tmp_path):
    bus = Bus()
    bus.set_header(source="mock", run_id="t1", checkpoint_id="abc")
    seen = []
    bus.subscribe(seen.append)
    rec = Recorder(bus, "t1", root=str(tmp_path))
    for k in range(30):
        bus.publish(S.JointState(t=k * 0.05, q=[0.1 * k] * 6, load=[0.01] * 6, step=k // 8))
        if k % 3 == 0:
            bus.publish(S.Frame(t=k * 0.05, jpeg=_jpeg(k), w=160, h=120, overlay={"dets": [[1, 2]]}))
        if k % 8 == 0:
            bus.publish(S.Decision(t=k * 0.05, step=k // 8, candidates=[S.Candidate(id=0, kind="reach", score=1.5,
                                                                                         terms={"progress": 1.2})],
                                   chosen=0, reason="highest predicted progress"))
    bus.publish(S.Outcome(t=1.6, step=3, prediction_error_m=0.031, threshold_m=0.012, surprise=True))
    rec.close()
    rp = Replay(tmp_path / "t1")
    assert len(rp) == len(seen)
    for a, b in zip(seen, rp.messages):
        assert S.to_json(a) == S.to_json(b)          # bit-identical, frames included
    assert rp.seek(step=2) > 0 and len(rp.markers()) == 1
    st = rp.state_at(rp.seek(step=3))
    assert "decision" in st and "joint_state" in st


def test_throughput(tmp_path):
    """Publish 2 s of 50 Hz joints + 15 Hz 640x480 frames as fast as possible: must sustain >> real time, no drops."""
    bus = Bus()
    q = bus.queue(maxsize=100000)
    rec = Recorder(bus, "tp", root=str(tmp_path))
    img = cv2.imencode(".jpg", np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8),
                       [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
    n_j, n_f = 100, 30
    t0 = time.perf_counter()
    for k in range(n_j):
        bus.publish(S.JointState(t=k / 50, q=[0.0] * 6, qd=[0.0] * 6, q_cmd=[0.0] * 6, load=[0.0] * 6,
                                 current=[0.0] * 6, temperature=[30.0] * 6, voltage=[12.0] * 6))
        if k % 3 == 0 and k // 3 < n_f:
            bus.publish(S.Frame(t=k / 50, jpeg=img, w=640, h=480))
    dt = time.perf_counter() - t0
    rec.close()
    assert q.qsize() == n_j + n_f                       # nothing dropped
    assert dt < 2.0, f"2 s of telemetry took {dt:.2f} s to publish+record"
    assert len(Replay(tmp_path / "tp", load_frames=False)) == n_j + n_f
