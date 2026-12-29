"""Scene randomization: layout, lighting, table appearance and base pose.

Every scene is fully determined by ``(seed, condition)``. Conditions:

* ``standard``        nominal lighting/table/base; random cube and bin positions
* ``layout``          wider layouts: any object anywhere in the reachable annulus
* ``lighting``        random light direction, intensity (0.4-1.6x), tint, shadows
* ``surface``         random table colour / texture
* ``base_relocation`` base shifted +-4 cm in x/y and rotated +-15 deg in yaw
* ``combined``        all of the above
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass, field

import numpy as np

CONDITIONS = ["standard", "layout", "lighting", "surface", "base_relocation", "combined"]
COLORS = ["red", "green", "blue"]
TABLE_MATERIALS = ["table_nominal", "table_dark", "table_light", "table_checker", "table_wood", "table_noise"]
NOMINAL_BASE = (0.0, 0.22, 0.0)  # x, y (world), yaw (rad)

# placement limits (robot base frame, polar: r from the shoulder-pan axis, phi from the forward (-y) direction).
# From the top-down IK reachability sweep of each arm (v2: scripts/so101_reach_sweep.py -> results/v3/reach_sweep.json:
# SO-101 feasible for r 0.10-0.24 m at grasp/hover/carry/place heights, |phi| <= 90 deg).
from visor.robot_spec import SPEC  # noqa: E402

_RING = {
    # R_MIN, R_MAX, standard bins (r lo, hi), standard cubes r max, wide bins r lo
    "so100": (0.145, 0.255, (0.205, 0.245), 0.20, 0.165),
    "so101": (0.120, 0.235, (0.185, 0.225), 0.185, 0.150),
}
R_MIN, R_MAX, _BIN_STD, _CUBE_STD_MAX, _BIN_WIDE_MIN = _RING[SPEC.name]
PHI_MAX = math.radians(78)


@dataclass
class SceneConfig:
    seed: int
    condition: str
    cube_xy: list            # 3x2 world xy (red, green, blue)
    cube_yaw: list           # 3
    bin_xy: list             # 3x2 world xy (red, green, blue)
    base: list               # [x, y, yaw] world
    light_dir: list = field(default_factory=lambda: [-0.25, 0.25, -1.0])
    light_scale: float = 1.0
    light_tint: list = field(default_factory=lambda: [1.0, 1.0, 1.0])
    shadows: bool = True
    table_material: str = "table_nominal"
    table_rgba: list | None = None

    def config_id(self) -> str:
        """Hash identifying the scene configuration (used for dataset splits and logs)."""
        h = hashlib.sha1(repr(sorted(asdict(self).items())).encode()).hexdigest()
        return h[:10]

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "SceneConfig":
        return SceneConfig(**d)


def _base_frame_to_world(base: list, r: float, phi: float) -> np.ndarray:
    """Polar point in the robot base frame -> world xy. The arm's forward is base -y."""
    bx, by, byaw = base
    lx, ly = r * math.sin(phi), -r * math.cos(phi)
    c, s = math.cos(byaw), math.sin(byaw)
    return np.array([bx + c * lx - s * ly, by + s * lx + c * ly])


def _min_dist_ok(p: np.ndarray, others: list[tuple[np.ndarray, str]], kind: str) -> bool:
    need = {("cube", "cube"): 0.06, ("cube", "bin"): 0.09, ("bin", "cube"): 0.09, ("bin", "bin"): 0.115}
    return all(np.linalg.norm(p - q) >= need[(kind, k)] for q, k in others)


def _in_table_and_view(p: np.ndarray, half: float) -> bool:
    return abs(p[0]) <= 0.29 - half and -0.29 + half <= p[1] <= 0.20 - half


def sample_layout(rng: np.random.Generator, base: list, wide: bool, cube_r_min: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    placed: list[tuple[np.ndarray, str]] = []
    bins = np.zeros((3, 2))
    cubes = np.zeros((3, 2))
    order = rng.permutation(3)
    for idx, b in enumerate(order):
        for _ in range(200):
            if wide:
                r = rng.uniform(_BIN_WIDE_MIN, R_MAX - 0.005)
                phi = rng.uniform(-PHI_MAX, PHI_MAX)
            else:  # standard: bins on the outer ring in three sectors, colour order random
                r = rng.uniform(*_BIN_STD)
                phi = math.radians([-62, 0, 62][idx] + rng.uniform(-6, 6))
            p = _base_frame_to_world(base, r, phi)
            if _in_table_and_view(p, 0.05) and _min_dist_ok(p, placed, "bin"):
                bins[b] = p
                placed.append((p, "bin"))
                break
        else:
            return None
    for c in range(3):
        for _ in range(300):
            if cube_r_min is not None:         # real arm with the camera hanging down: nothing close to the base
                r = rng.uniform(cube_r_min, R_MAX - 0.01)
                phi = rng.uniform(-PHI_MAX, PHI_MAX)
            elif wide:
                r = rng.uniform(R_MIN, R_MAX - 0.01)
                phi = rng.uniform(-PHI_MAX, PHI_MAX)
            else:
                r = rng.uniform(R_MIN, _CUBE_STD_MAX)
                phi = rng.uniform(-PHI_MAX, PHI_MAX)
            p = _base_frame_to_world(base, r, phi)
            if _in_table_and_view(p, 0.02) and _min_dist_ok(p, placed, "cube"):
                cubes[c] = p
                placed.append((p, "cube"))
                break
        else:
            return None
    yaws = rng.uniform(-math.pi / 4, math.pi / 4, size=3)
    return cubes, yaws, bins


def sample_scene(seed: int, condition: str, reach_check=None, max_tries: int = 50,
                 cube_r_min: float | None = None) -> SceneConfig:
    """Sample a reachable, visually solvable scene for ``condition``.

    ``reach_check(cfg) -> bool`` (from :mod:`visor.sim.scene`) verifies IK reachability.
    ``cube_r_min``: keep cubes at least this far from the base axis (visor.hw.camera_guard); None = the trained scenes.
    """
    assert condition in CONDITIONS, condition
    rng = np.random.default_rng(seed)
    for _ in range(max_tries):
        do_layout = condition in ("layout", "combined")
        do_light = condition in ("lighting", "combined")
        do_surface = condition in ("surface", "combined")
        do_base = condition in ("base_relocation", "combined")

        base = list(NOMINAL_BASE)
        if do_base:
            base = [NOMINAL_BASE[0] + rng.uniform(-0.04, 0.04), NOMINAL_BASE[1] + rng.uniform(-0.04, 0.04),
                    math.radians(rng.uniform(-15, 15))]
        lay = sample_layout(rng, base, wide=do_layout, cube_r_min=cube_r_min)
        if lay is None:
            continue
        cubes, yaws, bins = lay
        cfg = SceneConfig(seed=seed, condition=condition, cube_xy=cubes.round(5).tolist(),
                          cube_yaw=yaws.round(5).tolist(), bin_xy=bins.round(5).tolist(), base=[float(b) for b in base])
        if do_light:
            az = rng.uniform(0, 2 * math.pi)
            el = rng.uniform(math.radians(45), math.radians(85))
            cfg.light_dir = [-math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), -math.sin(el)]
            cfg.light_scale = float(rng.uniform(0.4, 1.6))
            cfg.light_tint = rng.uniform(0.85, 1.0, size=3).round(3).tolist()
            cfg.shadows = bool(rng.random() < 0.6)
        if do_surface:
            cfg.table_material = str(rng.choice(TABLE_MATERIALS[1:]))
            if cfg.table_material in ("table_dark", "table_light") and rng.random() < 0.5:
                g = rng.uniform(0.15, 0.95)
                cfg.table_rgba = [g, g * rng.uniform(0.95, 1.05), g * rng.uniform(0.9, 1.0), 1.0]
        if reach_check is None or reach_check(cfg):
            return cfg
    raise RuntimeError(f"could not sample a reachable scene for seed={seed} condition={condition}")
