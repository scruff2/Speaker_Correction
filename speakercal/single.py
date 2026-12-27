"""Whether the window is open, or an AI's command is measuring, so that the two do not write the same session.

Each holds a named object of Windows while it runs. Windows lets go of it when
the program ends, however it ends, so nothing is left behind by a crash.
"""
from __future__ import annotations

import ctypes
import sys

WINDOW, AI = "speakercal.window", "speakercal.ai"
_EXISTS, _SYNCHRONIZE = 183, 0x00100000


def _kernel():
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateMutexW.restype = k.OpenMutexW.restype = ctypes.c_void_p
    k.CreateMutexW.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p)
    k.OpenMutexW.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_wchar_p)
    k.CloseHandle.argtypes = (ctypes.c_void_p,)
    return k


def hold(name: str):
    """Take the name. None if another program has it. Otherwise pass the result to `let_go`, or just end."""
    if sys.platform != "win32":
        return 0
    k = _kernel()
    h = k.CreateMutexW(None, 0, name)
    if h and ctypes.get_last_error() == _EXISTS:
        k.CloseHandle(h)
        return None
    return h


def let_go(handle) -> None:
    if handle:
        _kernel().CloseHandle(handle)


def held(name: str) -> bool:
    if sys.platform != "win32":
        return False
    k = _kernel()
    h = k.OpenMutexW(_SYNCHRONIZE, 0, name)
    if h:
        k.CloseHandle(h)
    return bool(h)
