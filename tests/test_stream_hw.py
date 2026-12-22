"""StreamHardwareBackend (v5 Stage 2): early looks on the hardware path, Mock-verified. Nothing here touches hardware."""
import numpy as np
import pytest

from visor.hw.backend import StreamHardwareBackend
from visor.hw.wizard import mock_backend


@pytest.fixture(scope="module")
def be():
    b, _, _ = mock_backend("overhead_only")
    b.safety.connect()
    yield b
    b.safety.stop(True, "test done")


def _rec(inner):
    sent = []
    orig = inner.step

    def step(t):
        sent.append(np.asarray(t, float).copy())
        return orig(t)
    inner.step = step
    return sent, orig


def _targets(q0, n=10):
    return [q0 + np.r_[0.002 * (k + 1), 0, 0, 0, 0, 0] for k in range(n)]


@pytest.mark.parametrize("threaded", [False, True])
def test_queue_and_early_look(be, threaded):
    sent, orig = _rec(be)
    try:
        s = StreamHardwareBackend(be, threaded=threaded)
        q0 = be.joints().copy()
        tg = _targets(q0)
        for t in tg:
            s.step(t)
        assert len(sent) == 8 and np.allclose(s.ctrl, tg[-1])           # the last 2 still queued
        snap = s.look_early()
        assert np.allclose(snap, tg[7])                                   # the command the arm follows at the look
        s.joints(), s.observe_camera()                                    # a look never waits for the queue
        s.look_done()
        s.step(tg[-1])                                                    # the next chunk starts: queue executed first
        s.joints()                                                        # outside a look: everything executed
        assert len(sent) == 11
        assert all(np.allclose(a, b) for a, b in zip(sent[:10], tg))      # in order, nothing lost or repeated
    finally:
        be.step = orig


def test_stop_during_drain_holds_the_arm(be):
    """An e-stop while the drain thread sends the last targets: RealSafety refuses them (the arm stays put)."""
    s = StreamHardwareBackend(be, threaded=True)
    sent, orig = _rec(be)
    try:
        q0 = be.joints().copy()
        tg = [q0 + np.r_[0.01 * (k + 1), 0, 0, 0, 0, 0] for k in range(8)]
        for t in tg:
            s.step(t)
        be.safety.stop(True, "estop test")
        s.look_early()
        s.look_done()
        s.joints()
        assert len(sent) == 8                         # both queued targets went through the safety layer...
        assert be.safety.state in ("estop", "stopped")
        assert np.abs(be.ctrl - tg[-1]).max() > 0.005  # ...and were refused: the arm was not sent there
    finally:
        be.step = orig
