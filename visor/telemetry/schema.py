"""Versioned telemetry messages (msgspec). Every message carries source, run id, episode id, step, timestamps and the
checkpoint id, so a recorded run can be replayed exactly and every panel of Mission Control can be driven from it.

Encoding: msgpack for the in-process bus / WebSocket, JSON Lines on disk (``logs/<run_id>/telemetry.jsonl``).
"""
from __future__ import annotations

import time
from typing import Literal, Optional, Union

import msgspec

SCHEMA_VERSION = 1
Source = Literal["sim", "mock", "real", "replay", "shadow"]


class Header(msgspec.Struct, kw_only=True, omit_defaults=True):
    v: int = SCHEMA_VERSION
    source: str = "sim"
    run_id: str = ""
    episode_id: int = 0
    step: int = -1                 # planning step (decision index); -1 = not tied to a decision
    t: float = 0.0                 # world / robot clock (s)
    wall: float = 0.0              # wall clock when published (s since epoch)
    checkpoint_id: str = ""


class JointState(Header, tag="joint_state"):
    q: list[float] = []
    qd: list[float] = []
    q_cmd: list[float] = []
    load: list[float] = []
    current: list[float] = []
    temperature: list[float] = []
    voltage: list[float] = []
    twin_q: Optional[list[float]] = None          # real mode: the twin's expected pose
    twin_divergence_mm: Optional[float] = None


class Frame(Header, tag="frame"):
    camera: str = "overhead"
    jpeg: bytes = b""                             # JPEG bytes (base64 in JSON)
    w: int = 0
    h: int = 0
    overlay: dict = {}                            # detections, projected trajectories (pixel coords)


class CubeEstimate(msgspec.Struct, omit_defaults=True):
    pos: list[float]                              # robot base frame (m)
    yaw: float = 0.0
    visible: bool = True
    held: bool = False
    sorted: bool = False
    age: int = 0                                  # observations since last seen
    sigma_mm: float = 0.0


class PerceptionState(Header, tag="perception"):
    cubes: list[CubeEstimate] = []
    bins: list[list[float]] = []
    base_pose: list[float] = []                   # calibrated base pose in the world/table frame (x, y, yaw)
    contact: str = "none"                         # proprioceptive touch: none | cube | bin_wall | table
    latency_ms: float = 0.0
    final: bool = False                           # last look after the episode: no decision follows


class WristState(Header, tag="wrist"):
    """What the wrist camera saw at a decision (overhead_wrist only)."""
    visible: list[bool] = []
    offset_mm: list[list[float]] = []             # cube relative to the jaw axis: along / across the jaw
    sigma_mm: list[float] = []                    # fused uncertainty of every cube (both cameras)
    shift_mm: list[float] = []                    # how far the wrist picture moved the overhead estimate
    used: list[bool] = []
    held: list[float] = []                        # probability that the cube is between the fingers
    rim: str = ""                                 # where the held cube would land now: inside | rim | outside
    clear_mm: float = 0.0
    target: int = -1
    age_ms: float = 0.0
    latency_ms: float = 0.0
    notes: list[str] = []                         # how this picture changed the plan
    outlines: list[dict] = []                     # drawn over the picture, coordinates 0..1
    axis: list[list[float]] = []                  # picture of the grasp point and of 30 mm to either side along the jaw
    pos: list[list[float]] = []                   # cubes as this camera measured them (base frame, m); [] = not seen
    overhead: list[list[float]] = []              # the overhead camera's estimate before the fusion


class Candidate(msgspec.Struct, omit_defaults=True):
    id: int
    kind: str
    cube: int = -1
    bin: int = -1
    score: float = 0.0
    terms: dict = {}                              # score breakdown: progress, grasp, place, collision, drop, unc, ...
    p_grasp: float = 0.0
    p_place: float = 0.0
    p_collision: float = 0.0
    p_drop: float = 0.0
    uncertainty: float = 0.0
    value: Optional[float] = None
    source: str = "generator"                     # generator | expert | expert_var (P1 proposals)
    path: list[list[float]] = []                  # gripper path of the action chunk, base frame (m), 5 points
    params: dict = {}


class Future(msgspec.Struct, omit_defaults=True):
    candidate_id: int
    score: float
    cube_traj: list[list[list[float]]] = []       # [t][cube][xyz] predicted (t = now, +8, +16 [, +32])
    gripper_traj: list[list[float]] = []          # [t][xyz]
    joint_traj: list[list[float]] = []            # planned joint targets (for ghost arms)


class Decision(Header, tag="decision"):
    candidates: list[Candidate] = []
    chosen: int = -1
    runner_up: int = -1
    reason: str = ""
    futures: list[Future] = []                    # top-k imagined futures (chosen first)
    events: dict = {}                             # chosen candidate's event probabilities
    uncertainty: float = 0.0
    value: Optional[float] = None
    latency_ms: float = 0.0
    mode: str = "full"
    phase: str = ""
    why: str = ""                                 # evidence that changed the choice (wrist camera, release gate)
    pipelined: bool = False                       # planned ahead while the previous chunk was executing
    timing: dict = {}                             # ms: observe, plan, pause


class Outcome(Header, tag="outcome"):
    predicted_cubes: list[list[float]] = []       # +8 prediction made at the previous decision
    actual_cubes: list[list[float]] = []
    prediction_error_m: float = 0.0
    threshold_m: float = 0.0
    surprise: bool = False
    phase: str = ""
    twin_link_mm: list[float] = []               # v5 Twin Divergence Monitor (real / Mock arm): twin vs measured, per link
    twin_cube_mm: list[Optional[float]] = []      # twin vs perceived, per cube (None = not visible or already sorted)


class SafetyEvent(Header, tag="safety"):
    kind: str = ""
    severity: str = "info"
    joint: int = -1
    value: float = 0.0
    limit: float = 0.0
    detail: str = ""


class StallEvent(Header, tag="stall"):
    kind: str = ""                                # repeat | no_progress
    target: str = ""
    count: int = 0
    action: str = ""                              # what the planner does about it


class CalibrationResult(Header, tag="calibration"):
    name: str = ""                                # intrinsics | table | base | joints | colors | wiggle
    ok: bool = False
    residuals: dict = {}
    values: dict = {}


class EpisodeSummary(Header, tag="episode_summary"):
    seed: int = 0
    condition: str = ""
    mode: str = ""
    success: bool = False
    cubes_correct: int = 0
    time_s: float = 0.0
    retries: int = 0
    surprises: int = 0
    stalls: int = 0
    estops: int = 0
    latency_mean_ms: float = 0.0
    latency_p95_ms: float = 0.0
    extra: dict = {}


class ModeEvent(Header, tag="mode_fallback"):
    """The wrist camera was lost: the overhead camera and its own models took over."""
    to: str = "overhead_only"
    reason: str = ""
    age_ms: float = 0.0
    checkpoint: str = ""


class Marker(Header, tag="marker"):
    """Timeline marker: grasp, place, retry, release_gate, grasp_check, mode_fallback, surprise, stall, safety_hold, look, estop, episode_start, episode_end."""
    kind: str = ""
    label: str = ""


Message = Union[JointState, Frame, PerceptionState, Decision, Outcome, SafetyEvent, StallEvent, CalibrationResult,
                EpisodeSummary, Marker, WristState, ModeEvent]

_JSON_ENC = msgspec.json.Encoder()
_JSON_DEC = msgspec.json.Decoder(Message)
_MP_ENC = msgspec.msgpack.Encoder()
_MP_DEC = msgspec.msgpack.Decoder(Message)


def stamp(msg, **hdr):
    """Fill header fields (and the wall clock) in place; returns the message."""
    for k, v in hdr.items():
        setattr(msg, k, v)
    if not msg.wall:
        msg.wall = time.time()
    return msg


def to_json(msg) -> bytes:
    return _JSON_ENC.encode(msg)


def from_json(b: bytes | str):
    return _JSON_DEC.decode(b)


def to_msgpack(msg) -> bytes:
    return _MP_ENC.encode(msg)


def from_msgpack(b: bytes):
    return _MP_DEC.decode(b)


def kind_of(msg) -> str:
    return type(msg).__struct_config__.tag
