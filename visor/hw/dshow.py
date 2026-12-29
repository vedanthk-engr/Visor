"""Names of the connected cameras in the order OpenCV numbers them (DirectShow). Windows renumbers cameras whenever one is
plugged in or out, so a saved number alone may open the laptop's own webcam instead of the overhead camera."""
from __future__ import annotations

import ctypes
import sys
from ctypes import POINTER, byref, c_long, c_ulong, c_void_p, c_wchar_p


class _GUID(ctypes.Structure):
    _fields_ = [("a", c_ulong), ("b", ctypes.c_ushort), ("c", ctypes.c_ushort), ("d", ctypes.c_ubyte * 8)]


class _VARIANT(ctypes.Structure):
    _fields_ = [("vt", ctypes.c_ushort), ("r", ctypes.c_ushort * 3), ("p", c_void_p), ("q", c_void_p)]


def _guid(s: str) -> _GUID:
    g = _GUID()
    ctypes.oledll.ole32.CLSIDFromString(c_wchar_p(s), byref(g))
    return g


def _call(obj, n: int, types: tuple, *args) -> int:
    """Method ``n`` of a COM object's table."""
    table = ctypes.cast(ctypes.cast(obj, POINTER(c_void_p))[0], POINTER(c_void_p))
    return ctypes.WINFUNCTYPE(c_long, c_void_p, *types)(table[n])(obj, *args)


def names() -> list[str]:
    """[] when it cannot be found out (not Windows, or no camera)."""
    if sys.platform != "win32":
        return []
    ole, out = ctypes.windll.ole32, []
    ours = ole.CoInitializeEx(None, 0) in (0, 1)
    dev, en = c_void_p(), c_void_p()
    try:
        if ole.CoCreateInstance(byref(_guid("{62BE5D10-60EB-11d0-BD3B-00A0C911CE86}")), None, 1,
                                byref(_guid("{29840822-5B84-11D0-BD3B-00A0C911CE86}")), byref(dev)) != 0:
            return []
        if _call(dev, 3, (c_void_p, c_void_p, c_ulong), byref(_guid("{860BB310-5D01-11d0-BD3B-00A0C911CE86}")), byref(en), 0) != 0:
            return []
        while True:
            mon, bag = c_void_p(), c_void_p()
            if _call(en, 3, (c_ulong, c_void_p, c_void_p), 1, byref(mon), None) != 0:
                return out
            name = ""
            if _call(mon, 9, (c_void_p, c_void_p, c_void_p, c_void_p), None, None, byref(_guid("{55272A00-42CB-11CE-8135-00AA004BB851}")), byref(bag)) == 0:
                v = _VARIANT()
                if _call(bag, 3, (c_wchar_p, c_void_p, c_void_p), "FriendlyName", byref(v), None) == 0 and v.vt == 8:
                    name = ctypes.wstring_at(v.p)
                ctypes.windll.oleaut32.VariantClear(byref(v))
                _call(bag, 2, ())
            _call(mon, 2, ())
            out.append(name)
    except OSError:
        return []
    finally:
        for o in (en, dev):
            if o.value:
                _call(o, 2, ())
        if ours:
            ole.CoUninitialize()


def find(device: str | None, index: int) -> int:
    """Number of the camera called ``device`` now. Not connected: an error that says so, never another camera."""
    n = names() if device else []
    if not n:
        return index
    hit = [i for i, x in enumerate(n) if x.strip().lower() == device.strip().lower()]
    if not hit:
        raise RuntimeError(f"camera '{device}' is not plugged in (found: {', '.join(n)})")
    return index if index in hit else hit[0]
