"""Upgrade F — self-resetting practice ("un-sort").

Picks every cube that is inside a bin (correct or wrong) out and puts it down at a random reachable, visually solvable
table position, so practice episodes can run back to back without a person (sim, Mock and the real arm alike: it only
uses the agent's perception, the scripted pick/place primitives and the agent's safety path).

It reuses :class:`visor.data.expert.ScriptedExpert` on a *remapped* observation: for a cube that must move, its
"matching bin" is replaced by its sampled table target, and cubes already on the table are marked as done.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from visor.data.expert import ScriptedExpert
from visor.planning import nudge
from visor.profile import V4

BIN_CLEAR = 0.044 + 0.0125 + 0.02     # cube centre stays this far (inf-norm) from any bin centre
CUBE_CLEAR = 0.05
IN_BIN_JAW = 0.32                     # partly open jaw for picking out of a bin (fingers clear the walls)
PUT_DOWN_DZ = -0.04                   # release ~2.5 cm above the table instead of at bin-rim height


def sample_targets(obs, rng: np.random.Generator, movers: list[int], r=(0.15, 0.25), phi_max=math.radians(60)):
    """Free table positions (base frame) for the cubes in ``movers``."""
    placed = [obs.cube_pos[i][:2] for i in range(3) if i not in movers]
    out = {}
    for i in movers:
        for _ in range(300):
            rr, ph = rng.uniform(*r), rng.uniform(-phi_max, phi_max)
            p = np.array([rr * math.sin(ph), -rr * math.cos(ph)])
            if any(np.max(np.abs(p - b)) < BIN_CLEAR for b in obs.bin_xy):
                continue
            if any(np.linalg.norm(p - q) < CUBE_CLEAR for q in placed):
                continue
            out[i] = p
            placed.append(p)
            break
    return out


class SelfReset:
    def __init__(self, agent, seed: int = 0):
        self.agent = agent
        self.rng = np.random.default_rng(seed)
        self.expert = ScriptedExpert(agent.gen, failure_rate=0.0, explore_rate=0.0, rng=self.rng)
        self.expert.recover_from_hover = True

    def _remap(self, obs, targets: dict):
        bins = obs.bin_xy.copy()
        in_bin = np.zeros((3, 3), bool)
        for i in range(3):
            if i in targets:
                bins[i] = targets[i]
            else:
                in_bin[i, i] = True          # already on the table: "done" for the routine
        return replace(obs, bin_xy=bins, in_bin=in_bin, extra=dict(obs.extra, walls=obs.bin_xy) if V4 else obs.extra)

    def run(self, max_steps: int = 120) -> dict:
        ag = self.agent
        exe = ag.pc["execute_steps"]
        targets: dict = {}
        self.nudged, self.stuck = [0, 0, 0], set()
        self.expert.reset()
        steps = 0
        for steps in range(max_steps):
            obs, g = ag.observe(fresh=True)
            in_any = obs.in_bin.any(1)
            movers = [i for i in range(3) if in_any[i] or obs.held[i]]
            # a cube that was put down at its target and released is done
            for i in list(targets):
                if not obs.held[i] and not in_any[i] and np.linalg.norm(obs.cube_pos[i][:2] - targets[i]) < 0.04:
                    targets.pop(i)
            if not movers and not obs.held.any():
                break
            new = [i for i in movers if i not in targets]
            if new:
                targets.update(sample_targets(obs, self.rng, new))
            if not targets:
                break
            remapped = self._remap(obs, targets)
            t = self.expert.target
            if V4 and not obs.held.any() and t in targets and in_any[t] and self.nudged[t] < 4 and (t in self.stuck or nudge.needed(ag.gen, remapped, t)):
                self.stuck.discard(t)
                path = nudge.plan(ag.builder, obs, t, ag.sc.ctrl.copy())         # no finger fits around it: drag it free first
                if path is not None:
                    self.nudged[t] += 1
                    ag._exec(path)
                    continue
            c, src = self.expert.act(remapped, ag.sc.ctrl.copy(), q_meas=obs.joints)
            if c.kind == "place":
                c.params["dz"] = PUT_DOWN_DZ
                c = ag.gen.build(c, ag.sc.ctrl.copy(), remapped)
            elif V4:
                if src in ("blocked", "recover") and self.expert.target is not None:
                    ag.gen.grasp_failed(remapped, self.expert.target)       # next time from another side ...
                    self.stuck.add(self.expert.target)                       # ... after a push to the middle of the bin
            elif c.kind in ("reach", "descend") and c.cube >= 0 and in_any[c.cube]:
                c.params["jaw"] = IN_BIN_JAW
                c = ag.gen.build(c, ag.sc.ctrl.copy(), remapped)
            ag._exec(c.chunk[:exe])
        # back to the work pose, jaw open
        for _ in range(3):
            ag._exec(ag.builder.home(ag.sc.ctrl.copy())[:exe])
        obs, _ = ag.observe(fresh=True)
        return dict(steps=steps + 1, cubes_in_bins=int(obs.in_bin.any(1).sum()), held=bool(obs.held.any()),
                    ok=bool(not obs.in_bin.any() and not obs.held.any()))
