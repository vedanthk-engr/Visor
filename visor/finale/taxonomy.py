"""Safety-event taxonomy used by code, logs, tables, the app and the report (v5).

=================  ==========================================================================================
``operator_estop``  a human pressed a stop (keyboard, app E-STOP, foot pedal / HID button, serial e-stop)
``auto_hard_stop``  an automatic hard stop: torque switched off by the force supervisor or a lost stop heartbeat
``safety_hold``     software hold: joint/speed limit, workspace geofence, watchdog, collision veto, intrusion,
                    camera fallback - the arm stops in place and continues when the cause is gone
``contact_light``   a control step in which only the fingers touch a bin wall, peak normal force below 10 N
``collision``       a control step with a non-finger link in contact, or a peak normal force of 10 N or more
=================  ==========================================================================================

The PS metric "emergency stops" is ``operator_estop + auto_hard_stop``. v4's tables called the software holds
"e-stops"; v5 reports them separately as ``safety_hold``.

A contact step is a ``collision`` when a non-finger link (wrist, forearm, upper arm, base) touches the table, a bin or
a cube, or when the peak normal contact force reaches ``COLLISION_N`` = 10 N: about the most the SO-101's shoulder
servo (3.35 N m) can push statically at mid reach (0.3 m), so a contact above it is an impact, not a brush. Fingers
brushing a bin wall below it are ``contact_light``. Servo load was tried first and does not separate them in simulation:
the position servos saturate at every contact (``results/v5/reviews/stage_1.md``). Tables also keep the total number of
contact steps, as in v4.
"""
from __future__ import annotations

COLLISION_N = 10.0
KINDS = ("operator_estop", "auto_hard_stop", "safety_hold", "contact_light", "collision")
LABELS = dict(operator_estop="Operator e-stops", auto_hard_stop="Automatic hard stops", safety_hold="Safety holds",
              contact_light="Light contact steps", collision="Collision steps")
EXPLAIN = dict(
    operator_estop="A person pressed a stop. This is the PS's 'emergency stop'.",
    auto_hard_stop="Torque was switched off automatically (force limit exceeded repeatedly, or the stop heartbeat was lost).",
    safety_hold="The software held the arm in place (limit, geofence, intrusion, veto, camera fallback) and then continued.",
    contact_light="A step in which a finger brushes a bin wall with less than 10 N.",
    collision="A step in which an arm link (not a finger) touches something, or a contact reaches 10 N.",
)
HOLD_EVENTS = ("safety_hold", "intrusion", "veto_hold", "force_hold", "mode_fallback", "watchdog")


def classify_episode(r: dict, threshold: float | None = None) -> dict:
    """Taxonomy counts for one episode summary (sim, Mock or real)."""
    thr = COLLISION_N if threshold is None else threshold
    link, force = r.get("contact_link"), r.get("contact_forces")
    steps = int(r.get("collisions", 0) or 0)
    if link is None or force is None:  # older results: nothing recorded, every contact step is unclassified
        light, coll = None, None
    else:
        coll = sum(1 for a, f in zip(link, force) if a or f >= thr)
        light = len(link) - coll
    holds = int(r.get("estops", 0) or 0)            # SafetyFilter soft stops (v1-v4 called these "estops")
    for e in r.get("events") or []:
        if isinstance(e, dict) and e.get("kind") in HOLD_EVENTS:
            holds += 1
    holds += int(r.get("safety_holds", 0) or 0)
    return dict(operator_estop=int(r.get("operator_estops", 0) or 0), auto_hard_stop=int(r.get("hard_stops", 0) or 0),
                safety_hold=holds, contact_light=light if light is not None else steps, collision=coll if coll is not None else 0,
                contact_unclassified=link is None)
