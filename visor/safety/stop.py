"""Stop-mechanism bridge: every stop device leads to the same controlled stop -> torque off.

Sources (any number at once):

* ``keyboard``  space / Esc in the terminal or in Mission Control (the app posts ``/api/control estop``)
* ``app``       the E-STOP button in Mission Control
* ``hid``       a USB foot pedal or big USB button that types a key (configurable, default F9 / Pause / Scroll Lock);
                read system-wide on Windows through ``GetAsyncKeyState`` (no extra package), so it works while any
                window has focus
* ``serial``    a cheap USB serial e-stop (ESP32 / Arduino, sketch in ``hardware/estop/estop.ino``): the board sends
                ``OK`` every 100 ms while the mushroom button is up and ``STOP`` when it is pressed. A missing
                heartbeat (cable pulled, board crashed) for longer than ``heartbeat_s`` also stops the arm.

A human pressing anything is logged as ``operator_estop``; a lost heartbeat is an ``auto_hard_stop`` (taxonomy in
``visor.finale.taxonomy``). Watchers run in their own threads and call the stop directly, so a stop works even if the
control loop is stuck.
"""
from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

# Windows virtual-key codes for keys a pedal / USB button can send
VK = {"space": 0x20, "esc": 0x1B, "pause": 0x13, "scroll_lock": 0x91, "f9": 0x78, "f10": 0x79, "f12": 0x7B,
      "f13": 0x7C, "f14": 0x7D, "f15": 0x7E, "page_down": 0x22, "b": 0x42}


@dataclass
class StopEvent:
    source: str            # keyboard | app | hid | serial | serial_heartbeat
    kind: str              # operator_estop | auto_hard_stop
    t: float
    detail: str = ""


@dataclass
class StopConfig:
    hid_keys: list = field(default_factory=lambda: ["f9", "pause", "scroll_lock"])
    serial_port: str | None = None     # e.g. COM5; None = no serial e-stop
    serial_baud: int = 115200
    heartbeat_s: float = 0.3
    poll_hz: float = 100.0


class StopBridge:
    """Collects stop devices; ``on_stop(StopEvent)`` performs the stop (normally ``RealSafety.estop``)."""

    def __init__(self, on_stop: Callable[[StopEvent], None], cfg: StopConfig | None = None, clock=time.monotonic):
        self.on_stop = on_stop
        self.cfg = cfg or StopConfig()
        self.clock = clock
        self.events: list[StopEvent] = []
        self.status: dict[str, str] = {"keyboard": "ready", "app": "ready"}
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self._run = threading.Event()
        self.latched = False

    # ------------------------------------------------------------------ the one stop path
    def trigger(self, source: str, kind: str = "operator_estop", detail: str = "") -> StopEvent | None:
        """Stop now (idempotent while latched: a held pedal does not produce 100 events)."""
        with self._lock:
            if self.latched:
                return None
            self.latched = True
            e = StopEvent(source, kind, self.clock(), detail)
            self.events.append(e)
        self.on_stop(e)
        return e

    def reset(self) -> None:
        """Re-arm after the operator has cleared the cause and confirmed (the arm stays torque-off until re-enabled)."""
        with self._lock:
            self.latched = False

    def counts(self) -> dict:
        out = {"operator_estop": 0, "auto_hard_stop": 0}
        for e in self.events:
            out[e.kind] += 1
        return out

    # ------------------------------------------------------------------ keyboard / app
    def key(self, name: str) -> bool:
        """A key press from the terminal or the app. Space and Esc stop."""
        if name.lower() in ("space", " ", "esc", "escape"):
            self.trigger("keyboard", detail=name)
            return True
        return False

    def app_button(self) -> None:
        self.trigger("app")

    # ------------------------------------------------------------------ HID pedal / USB button
    def hid_poll_once(self, pressed: Callable[[int], bool]) -> bool:
        """One poll of the configured keys; ``pressed(vk)`` is GetAsyncKeyState on Windows (injectable for tests)."""
        for k in self.cfg.hid_keys:
            vk = VK.get(k.lower())
            if vk is not None and pressed(vk):
                self.trigger("hid", detail=k)
                return True
        return False

    def start_hid(self, pressed: Callable[[int], bool] | None = None) -> bool:
        if pressed is None:
            if sys.platform != "win32":
                self.status["hid"] = "unavailable (Windows only; use the terminal or the app)"
                return False
            import ctypes
            gaks = ctypes.windll.user32.GetAsyncKeyState
            pressed = lambda vk: bool(gaks(vk) & 0x8000)
        self.status["hid"] = "listening: " + ", ".join(self.cfg.hid_keys)
        self._spawn(self._hid_loop, pressed)
        return True

    def _hid_loop(self, pressed) -> None:
        dt = 1.0 / self.cfg.poll_hz
        while self._run.is_set():
            self.hid_poll_once(pressed)
            time.sleep(dt)

    # ------------------------------------------------------------------ serial e-stop with heartbeat
    def serial_feed(self, line: str, now: float | None = None) -> None:
        """One line from the serial e-stop."""
        now = self.clock() if now is None else now
        s = line.strip().upper()
        if s == "OK":
            self._last_hb = now
            self.status["serial"] = "alive"
        elif s.startswith("STOP"):
            self._last_hb = now
            self.status["serial"] = "pressed"
            self.trigger("serial", detail=s)

    def serial_check(self, now: float | None = None) -> bool:
        """True (and stops) if the heartbeat is missing for longer than ``heartbeat_s``."""
        now = self.clock() if now is None else now
        last = getattr(self, "_last_hb", None)
        if last is None:
            return False
        if now - last > self.cfg.heartbeat_s:
            if self.status.get("serial") != "lost":
                self.status["serial"] = "lost"
                self.trigger("serial_heartbeat", kind="auto_hard_stop", detail=f"no heartbeat for {1000 * (now - last):.0f} ms")
            return True
        return False

    def start_serial(self, port=None) -> bool:
        """Open the serial e-stop (``port``: a pyserial-like object for tests, else ``cfg.serial_port``)."""
        if port is None:
            if not self.cfg.serial_port:
                self.status["serial"] = "not configured"
                return False
            import serial
            port = serial.Serial(self.cfg.serial_port, self.cfg.serial_baud, timeout=0.05)
        self._last_hb = self.clock()
        self.status["serial"] = "waiting"
        self._spawn(self._serial_loop, port)
        return True

    def _serial_loop(self, port) -> None:
        buf = b""
        while self._run.is_set():
            try:
                chunk = port.read(64)
            except Exception as e:                    # unplugged: same as a lost heartbeat
                self.status["serial"] = f"error {e!r}"
                chunk = b""
            buf += chunk or b""
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                self.serial_feed(line.decode(errors="ignore"))
            self.serial_check()
            if not chunk:
                time.sleep(0.01)

    # ------------------------------------------------------------------ threads
    def _spawn(self, fn, *args) -> None:
        self._run.set()
        t = threading.Thread(target=fn, args=args, daemon=True, name=f"stop-{fn.__name__}")
        t.start()
        self._threads.append(t)

    def close(self) -> None:
        self._run.clear()
        for t in self._threads:
            t.join(timeout=1.0)
        self._threads.clear()


def bridge_for(safety, cfg: StopConfig | None = None, log: Callable[[StopEvent], None] | None = None) -> StopBridge:
    """A bridge whose stop is ``RealSafety.estop`` (controlled stop, then torque off)."""
    def stop(e: StopEvent) -> None:
        if e.kind == "auto_hard_stop":
            safety._event("auto_hard_stop", severity="stop", detail=f"{e.source}: {e.detail}")
            safety.stop(torque_off=True, reason=f"hard_stop:{e.source}")
        else:
            safety.estop(source=e.source)
        if log:
            log(e)
    return StopBridge(stop, cfg)
