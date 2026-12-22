"""Judge Mode live view: a display error must never reach the scored trial."""
from types import SimpleNamespace

from visor.finale.liveview import LiveView


class Bus:
    def set_header(self, **k): self.h = k
    def publish(self, m): raise RuntimeError("display broke")


class GW:
    def __init__(self): self.calls = []
    def begin(self, *a): self.calls.append(("begin", *a))
    def end(self, s): self.calls.append(("end", s["cubes_correct"]))
    def push_status(self, **k): self.calls.append(("status", k))


def agent():
    calls = []
    return SimpleNamespace(on_control_step=lambda a: calls.append("own"), on_plan=None, on_final=None, on_event=None, sc=SimpleNamespace(time=0.0), calls=calls)


def test_display_error_does_not_stop_the_trial(capsys):
    gw, a = GW(), agent()
    lv = LiveView(gw, Bus(), "mock", "s")
    lv.begin(a, dict(uid="TS01_full", attempts=1, seed=1300000, arm="full"), "standard")
    for _ in range(3):
        a.on_control_step(a)                       # would raise without the wrapper
    a.on_plan(a, {})
    a.on_event(a, "release_gate", {})
    lv.end(dict(success=True, cubes_correct=3, sim_time_s=20.0))
    assert ("end", 3) in gw.calls
    assert capsys.readouterr().out.count("live view off") == 1


def test_interrupted_trial_is_reported():
    gw = GW()
    LiveView(gw, Bus(), "mock", "s").end(None)
    assert gw.calls[-1][1]["state"] == "error"
