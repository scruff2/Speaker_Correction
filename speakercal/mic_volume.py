"""Windows' volume setting for a recording device, read (and set, for the loudness check) through the Core Audio API.

The dB SPL that a microphone's reading stands for depends on this setting, and
nothing in the recording shows it. Only the standard library is used: the few
COM calls needed are made by their position in each interface's table.
"""
from __future__ import annotations

import ctypes
import sys
from contextlib import contextmanager
from ctypes import POINTER, byref, c_float, c_uint, c_ulong, c_void_p, c_wchar_p
from dataclasses import asdict, dataclass

HARDWARE_VOLUME = 1  # the device sets its own gain, so the setting acts in exclusive mode as well


@dataclass
class MicVolume:
    level_db: float
    min_db: float
    max_db: float
    percent: float  # as the Windows slider shows it
    hardware: bool
    muted: bool = False

    def to_info(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_info(d: dict | None) -> "MicVolume | None":
        return MicVolume(**d) if d else None


class _GUID(ctypes.Structure):
    _fields_ = [("a", c_ulong), ("b", ctypes.c_ushort), ("c", ctypes.c_ushort), ("d", ctypes.c_ubyte * 8)]

    @staticmethod
    def of(text: str) -> "_GUID":
        g = _GUID()
        _check(ctypes.oledll.ole32.CLSIDFromString(c_wchar_p(text), byref(g)))
        return g


class _PROPERTYKEY(ctypes.Structure):
    _fields_ = [("fmtid", _GUID), ("pid", c_ulong)]


class _PROPVARIANT(ctypes.Structure):
    _fields_ = [("vt", ctypes.c_ushort), ("r1", ctypes.c_ushort), ("r2", ctypes.c_ushort), ("r3", ctypes.c_ushort),
                ("p", c_void_p), ("p2", c_void_p)]


def _check(hr: int) -> None:
    if hr < 0:
        raise OSError(f"Core Audio call failed (0x{hr & 0xFFFFFFFF:08X})")


def _call(obj: c_void_p, slot: int, types: tuple, *args) -> None:
    table = ctypes.cast(obj, POINTER(POINTER(c_void_p))).contents
    fn = ctypes.WINFUNCTYPE(ctypes.c_long, c_void_p, *types)(table[slot])
    _check(fn(obj, *args))


def _release(obj: c_void_p) -> None:
    if obj:
        table = ctypes.cast(obj, POINTER(POINTER(c_void_p))).contents
        ctypes.WINFUNCTYPE(c_ulong, c_void_p)(table[2])(obj)


def _name_of(device: c_void_p) -> str:
    store, key, value = c_void_p(), _PROPERTYKEY(_GUID.of("{a45c254e-df1c-4efd-8020-67d146a850e0}"), 14), _PROPVARIANT()
    _call(device, 4, (c_ulong, POINTER(c_void_p)), 0, byref(store))  # OpenPropertyStore, read only
    try:
        _call(store, 5, (POINTER(_PROPERTYKEY), POINTER(_PROPVARIANT)), byref(key), byref(value))  # GetValue
        return ctypes.wstring_at(value.p) if value.vt == 31 and value.p else ""
    finally:
        ctypes.windll.ole32.PropVariantClear(byref(value))
        _release(store)


@contextmanager
def _devices():
    """Windows' list of audio devices (IMMDeviceEnumerator), and a function that has a pointer released at the end."""
    if sys.platform != "win32":
        raise LookupError("only Windows' volume setting can be read")
    ole = ctypes.windll.ole32
    began = ole.CoInitializeEx(None, 0) >= 0  # fails if this thread has COM in the other mode already, which is fine
    held: list = []

    def hold(p):
        held.append(p)
        return p

    try:
        enum = c_void_p()
        _check(ole.CoCreateInstance(byref(_GUID.of("{BCDE0395-E52F-467C-8E3D-C4579291692E}")), None, 23,
                                    byref(_GUID.of("{A95664D2-9614-4F35-A746-DE8DB63617E6}")), byref(enum)))
        yield hold(enum), hold
    finally:
        for p in reversed(held):
            _release(p)
        if began:
            ole.CoUninitialize()


def playing_to() -> str:
    """The playback device Windows sends music to just now, as Windows names it. Empty if it cannot be told.

    PortAudio read its own answer when the program started; this one is up to date.
    """
    try:
        with _devices() as (enum, hold):
            dev = c_void_p()
            _call(enum, 4, (c_uint, c_uint, POINTER(c_void_p)), 0, 1, byref(dev))  # GetDefaultAudioEndpoint: playback, multimedia
            return _name_of(hold(dev))
    except (LookupError, OSError):
        return ""


@contextmanager
def _endpoint(name: str):
    """The IAudioEndpointVolume of the active recording device with this name."""
    with _devices() as (enum, hold):
        devices, n = c_void_p(), c_uint()
        _call(enum, 3, (c_uint, c_ulong, POINTER(c_void_p)), 1, 1, byref(devices))  # EnumAudioEndpoints: capture, active
        hold(devices)
        _call(devices, 3, (POINTER(c_uint),), byref(n))  # GetCount
        for k in range(n.value):
            dev = c_void_p()
            _call(devices, 4, (c_uint, POINTER(c_void_p)), k, byref(dev))  # Item
            hold(dev)
            if _name_of(dev) == name:
                vol = c_void_p()
                _call(dev, 3, (POINTER(_GUID), c_ulong, c_void_p, POINTER(c_void_p)),  # Activate
                      byref(_GUID.of("{5CDF2C82-841E-4546-9722-0CF74078229A}")), 23, None, byref(vol))
                hold(vol)
                yield vol
                return
        raise LookupError(f"Windows lists no recording device named '{name}'")


def read(name: str) -> MicVolume:
    """The setting of the recording device with this name. Raises LookupError or OSError."""
    with _endpoint(name) as v:
        level, scalar, lo, hi, step = (c_float() for _ in range(5))
        mute, mask = ctypes.c_int(), c_ulong()
        _call(v, 8, (POINTER(c_float),), byref(level))  # GetMasterVolumeLevel
        _call(v, 9, (POINTER(c_float),), byref(scalar))  # GetMasterVolumeLevelScalar
        _call(v, 15, (POINTER(ctypes.c_int),), byref(mute))  # GetMute
        _call(v, 19, (POINTER(c_ulong),), byref(mask))  # QueryHardwareSupport
        _call(v, 20, (POINTER(c_float),) * 3, byref(lo), byref(hi), byref(step))  # GetVolumeRange
        return MicVolume(round(level.value, 2), round(lo.value, 2), round(hi.value, 2), round(100.0 * scalar.value, 1),
                         bool(mask.value & HARDWARE_VOLUME), bool(mute.value))


def read_or_none(name: str) -> MicVolume | None:
    try:
        return read(name)
    except (LookupError, OSError):
        return None


def set_level(name: str, level_db: float) -> None:
    """Change the setting. Used by the loudness check only, which puts it back."""
    with _endpoint(name) as v:
        _call(v, 6, (c_float, c_void_p), c_float(level_db), None)  # SetMasterVolumeLevel
