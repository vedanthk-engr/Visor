"""Trial protocols of the CodeRed26 PS-01 finale, shared by the sim test, Mock rehearsal and the real trial runner.

* ``ps_official``: 25 standard-scene trials (score "autonomous sorting") + 25 changed-condition trials (layout,
  lighting, surface, base relocation, combined; score "generalization") + 10 paired ablation scenes (full vs
  prediction disabled, same candidate generator and action budget).
* ``ps_mixed``: 25 mixed trials in v4's proportions (standard 5, layout 5, lighting 5, surface 5, base 3, combined 2)
  + the same 10 ablation pairs.
* ``no_recal``: base moved, only the automatic wiggle calibration (separate award).

Seeds come from one base seed per protocol, laid out in fixed blocks so the same base always gives the same scenes:
standard ``base + 10 i``, changed ``base + 1000 + 10 i``, ablation ``base + 2000 + 10 i``, mixed ``base + 3000 + 10 i``,
no-recalibration ``base + 4000 + 10 i``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

CONDS = ["standard", "layout", "lighting", "surface", "base_relocation", "combined"]
CHANGED = ["layout", "lighting", "surface", "base_relocation", "combined"]
MIXED_WEIGHTS = dict(standard=5, layout=5, lighting=5, surface=5, base_relocation=3, combined=2)
PROTOCOLS = ("ps_official", "ps_mixed", "no_recal")

# what the operator changes for a changed-condition trial on the real arm
INSTRUCTIONS = dict(
    standard="Standard scene: default mat, room lighting, arm base on its marks.",
    layout="Layout: place cubes and bins exactly on the printed outlines (new layout).",
    lighting="Lighting: switch on the side lamp (or dim the room lights) as printed on the sheet.",
    surface="Surface: lay the alternate tabletop mat under the scene.",
    base_relocation="Base relocation: move the arm base to the printed offset marks (no manual recalibration).",
    combined="Combined: new layout + lamp + alternate mat + base on the offset marks.",
)


@dataclass
class Trial:
    trial_id: str
    block: str            # standard | changed | ablation | mixed | no_recal
    condition: str
    seed: int
    arms: list = field(default_factory=lambda: ["full"])   # ablation: ["full", "random"] on the same scene

    def to_dict(self) -> dict:
        return asdict(self)


def _cycle(names, n):
    return [names[i % len(names)] for i in range(n)]


def _mixed_conditions(n: int) -> list[str]:
    tot = sum(MIXED_WEIGHTS.values())
    out = []
    for c, w in MIXED_WEIGHTS.items():
        out += [c] * round(n * w / tot)
    while len(out) < n:
        out.append("standard")
    return out[:n]


def make_trials(protocol: str, base: int, n_standard: int = 25, n_changed: int = 25, n_ablation: int = 10,
                n_mixed: int = 25, n_norecal: int = 5, prefix: str = "T") -> list[Trial]:
    """The trial list of ``protocol`` starting at seed ``base`` (deterministic)."""
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol {protocol!r}; expected one of {PROTOCOLS}")
    t: list[Trial] = []
    if protocol == "ps_official":
        t += [Trial(f"{prefix}S{i + 1:02d}", "standard", "standard", base + 10 * i) for i in range(n_standard)]
        t += [Trial(f"{prefix}C{i + 1:02d}", "changed", c, base + 1000 + 10 * i) for i, c in enumerate(_cycle(CHANGED, n_changed))]
    elif protocol == "ps_mixed":
        t += [Trial(f"{prefix}M{i + 1:02d}", "mixed", c, base + 3000 + 10 * i) for i, c in enumerate(_mixed_conditions(n_mixed))]
    else:
        return [Trial(f"{prefix}N{i + 1:02d}", "no_recal", "base_relocation", base + 4000 + 10 * i) for i in range(n_norecal)]
    t += [Trial(f"{prefix}A{i + 1:02d}", "ablation", c, base + 2000 + 10 * i, ["full", "random"])
          for i, c in enumerate(_cycle(CONDS, n_ablation))]
    return t


def seeds_of(trials: list[Trial]) -> list[int]:
    return [x.seed for x in trials]
