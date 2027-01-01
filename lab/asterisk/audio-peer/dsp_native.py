"""The compiled module (native/equalizer), where it is installed: each mode has its own switch."""
from __future__ import annotations

import importlib.util
import os
from functools import lru_cache

REVISION = 6                    # as in native/equalizer/src/lib.rs: raise both when a function there changes how it is called


@lru_cache(maxsize=None)
def load(function: str):
    """The module if it has ``function`` and is the build this code was written for, else None."""
    try:
        import el_modem_dsp
    except ImportError:
        return None
    fits = getattr(el_modem_dsp, "REVISION", 0) == REVISION
    return el_modem_dsp if fits and hasattr(el_modem_dsp, function) else None


def as_bits(bits) -> bytes:
    """Bits the way the module takes them: one byte for each."""
    kind = type(bits)
    if kind is bytes:
        return bits
    if kind is list or kind is tuple:
        return bytes(bits)
    return bytes([1 if bit else 0 for bit in bits])


@lru_cache(maxsize=None)
def _name(switch: str):
    return os.environ.encodekey(switch)


try:                                    # as os.environ keeps them: asked twenty times a packet, ``get`` is slow
    _SET, _ON = os.environ._data, os.environ.encodevalue("1")
    _SET.get(_name("V34_NATIVE"))
except AttributeError:
    _SET = None


def is_on(switch: str) -> bool:
    """``os.environ.get(switch) == "1"``, sooner."""
    return os.environ.get(switch) == "1" if _SET is None else _SET.get(_name(switch)) == _ON


def setting(name: str, default: str | None = None) -> str | None:
    """``os.environ.get(name, default)``, sooner where it isn't set."""
    return default if _SET is not None and _name(name) not in _SET else os.environ.get(name, default)


def module(switch: str, function: str):
    """The module, or None where the Python path is to be used: ``switch`` is not 1."""
    on = is_on(switch) if _SET is None else _SET.get(_name(switch)) == _ON
    return load(function) if on else None


@lru_cache(maxsize=None)
def numba_there() -> bool:
    """Whether Numba is installed. Without importing it: that takes a second and 100 MB."""
    return importlib.util.find_spec("numba") is not None


def without_numba(switch: str, function: str):
    """``module`` for the few pieces that Numba compiles while ``switch`` is off. Where Numba isn't installed, ours
    then does these as well: Python would not keep up with a call."""
    return module(switch, function) or (None if numba_there() else load(function))
