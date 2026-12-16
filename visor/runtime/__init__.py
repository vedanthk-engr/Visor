"""v3 live runtime: physics/control (A), cameras (B) and planner (C) as separate processes behind one gateway (D).

A owns the world and the clock, so nothing the planner, the renderer or the browser does can slow the simulation:
* :mod:`visor.runtime.ring`        shared-memory state ring (seqlock, one writer, any number of readers)
* :mod:`visor.runtime.world_proc`  A: 500 Hz physics locked to the wall clock, 20 Hz chunk executor, safety layer
* :mod:`visor.runtime.render_proc` B: overhead + wrist cameras, JPEG
* :mod:`visor.runtime.planner_proc` C: the VISOR agent on a :class:`~visor.runtime.remote.RemoteBackend`
* :mod:`visor.runtime.supervisor`  starts, watches and restarts the processes (used by the gateway in visor.app)
"""
