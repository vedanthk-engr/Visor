"""Live picture of a Judge trial in Mission Control: the agent's telemetry goes to the app, as in scripts/run_real.py.

A scored trial must never fail because of the display. Every callback is therefore wrapped: the first error switches
the live view off for the rest of the trial, prints one line, and the trial goes on.
"""
from __future__ import annotations

import time


class LiveView:
    def __init__(self, gw, bus, backend: str, session: str, realtime: bool = False):
        self.gw, self.bus, self.backend, self.session = gw, bus, backend, session
        self.realtime = realtime and backend != "real"      # Mock and simulation run faster than the clock; for an audience they should not
        self.ok = False

    def _safe(self, f):
        def g(*a, **k):
            if self.ok:
                try:
                    f(*a, **k)
                except Exception as e:                       # noqa: BLE001  display only
                    self.ok = False
                    print(f"[judge] live view off for this trial: {e!r}", flush=True)
        return g

    def begin(self, agent, unit: dict, condition: str) -> None:
        from visor.telemetry.agent_bridge import TelemetryBridge
        self.ok = True
        self._safe(self._begin)(agent, unit, condition, TelemetryBridge)

    def _begin(self, agent, u, condition, Bridge) -> None:
        run = f"{self.session}_{u['uid']}_{u['attempts']}"
        self.bus.set_header(source=self.backend, run_id=run, episode_id=0)
        bridge = Bridge(agent, self.bus).attach()
        for k in ("on_control_step", "on_decided", "on_plan", "on_final", "on_event"):
            if getattr(agent, k, None) is not None:
                setattr(agent, k, self._safe(getattr(agent, k)))
        if self.realtime:
            t0 = [None, 0.0]
            shown = agent.on_control_step

            def paced(ag):
                shown(ag)
                t = float(ag.sc.time)
                if t0[0] is None or t < t0[1]:
                    t0[:] = [time.perf_counter() - t, t]
                t0[1] = t
                time.sleep(min(0.2, max(0.0, t0[0] + t - time.perf_counter())))
            agent.on_control_step = paced
        self.gw.begin(run, self.backend, u["seed"], u["arm"], condition)
        self.gw.push_status(trial=u["uid"])
        bridge.marker("episode_start", f"trial {u['uid']}")

    def end(self, summary: dict | None) -> None:
        self.ok = True
        self._safe(self.gw.end if summary else lambda s: self.gw.push_status(state="error", message="trial interrupted"))(summary)
