"""System generation: one switch that keeps the frozen v3 system reproducible inside the v4 code base.

``VISOR_PROFILE`` (environment variable, inherited by worker processes):
  v4  (default)  SO-101 with the one-piece wrist-camera mount, webcam-like cameras (config ``cameras:``), RGB-only perception
  v3             the v3 world exactly as frozen: old wrist part, 65 cm RGB-D overhead camera, v3 artifacts
``tests/test_v3_regression.py`` replays v3 in the v3 profile and requires bit-identical behaviour.
"""
from __future__ import annotations

import os

PROFILE = os.environ.get("VISOR_PROFILE", "v4").lower()
if PROFILE not in ("v3", "v4"):
    raise ValueError(f"VISOR_PROFILE={PROFILE!r}: expected v3 or v4")
V4 = PROFILE == "v4"
