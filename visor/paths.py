"""Artifact locations from the config's ``paths:`` section (v2), with the v1 layout as fallback."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path = "config.yaml") -> dict:
    """The configuration; ``VISOR_CONFIG`` replaces the default ``config.yaml`` (``launch_v4`` uses ``config_v4.yaml``)."""
    p = Path(path)
    if os.environ.get("VISOR_CONFIG") and (p == Path("config.yaml") or p.resolve() == (ROOT / "config.yaml").resolve()):
        p = ROOT / os.environ["VISOR_CONFIG"]
    return yaml.safe_load(open(p, encoding="utf-8"))


def paths(cfg: dict) -> dict[str, Path]:
    p = cfg.get("paths", {})
    out = dict(data=Path(p.get("data", "data")), checkpoints=Path(p.get("checkpoints", "checkpoints")),
               results=Path(p.get("results", "results/v1")), frozen=Path(p.get("frozen", "checkpoints/frozen/v1")))
    for k in ("checkpoints", "results"):
        out[k].mkdir(parents=True, exist_ok=True)
    (out["results"] / "plots").mkdir(parents=True, exist_ok=True)
    return out
