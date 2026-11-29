# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Required C-kernel ABI and loading, independent of research/benchmark exports."""

from __future__ import annotations

from relgraph_eval.numeric_api import (
    _ConfiguredLibrary as _ConfiguredLibrary,
)


from relgraph_eval.scalars import _HexFloat as _HexFloat

from relgraph_eval.values import (
    _CInterval as _CInterval,
)


from relgraph_eval.definedness import BoolInterval as _CBoolInterval

import ctypes
import os
from pathlib import Path
from typing import Iterable, cast

from .registry import _ELEMENTARY_UNARY_FUNCTIONS


def _candidate_library_paths() -> Iterable[Path]:
    raise RuntimeError("library_path is required for standalone rendering")


def _expected_abi_descriptor() -> int:
    return (
        (0x47 << 56)
        | (1 << 48)
        | (ctypes.sizeof(_CInterval) << 40)
        | (ctypes.alignment(_CInterval) << 32)
        | (int(vars(_CInterval)["hi"].offset) << 24)
        | (ctypes.sizeof(_CBoolInterval) << 16)
        | (ctypes.alignment(_CBoolInterval) << 8)
        | int(vars(_CBoolInterval)["hi"].offset)
    )


def _validate_library_contract(lib: ctypes.CDLL) -> None:
    try:
        descriptor = lib.gi_kernel_abi_descriptor
    except AttributeError as error:
        raise RuntimeError(
            f"Incompatible graphing library {lib._name}: missing ABI descriptor"
        ) from error
    descriptor.argtypes = []
    descriptor.restype = ctypes.c_uint64
    if descriptor() != _expected_abi_descriptor():
        raise RuntimeError(
            f"Incompatible graphing library {lib._name}: ABI version/layout mismatch"
        )
    try:
        probe = lib.gi_kernel_numeric_contract_check
    except AttributeError as error:
        raise RuntimeError(
            f"Incompatible graphing library {lib._name}: missing numeric contract probe"
        ) from error
    probe.argtypes = []
    probe.restype = ctypes.c_uint32
    if probe() != 1:
        raise RuntimeError(
            f"Graphing library {lib._name} fails the loading-thread numeric contract probe"
        )


def _configure_library(lib: ctypes.CDLL) -> _ConfiguredLibrary:
    _validate_library_contract(lib)
    lib.gi_interval_make.argtypes = [ctypes.c_double, ctypes.c_double]
    lib.gi_interval_make.restype = _CInterval
    lib.gi_interval_point.argtypes = [ctypes.c_double]
    lib.gi_interval_point.restype = _CInterval
    lib.gi_interval_empty.argtypes = []
    lib.gi_interval_empty.restype = _CInterval
    lib.gi_interval_is_empty.argtypes = [_CInterval]
    lib.gi_interval_is_empty.restype = ctypes.c_bool
    lib.gi_interval_contains.argtypes = [_CInterval, ctypes.c_double]
    lib.gi_interval_contains.restype = ctypes.c_bool

    for name in (
        "add",
        "sub",
        "mul",
        "div",
        "min",
        "max",
        "hull",
        "intersect",
    ):
        func = getattr(lib, f"gi_interval_{name}")
        func.argtypes = [_CInterval, _CInterval]
        func.restype = _CInterval

    for name in ("sqrt", "neg", "abs", "floor", "ceil", "factorial"):
        func = getattr(lib, f"gi_interval_{name}")
        func.argtypes = [_CInterval]
        func.restype = _CInterval

    lib.gi_interval_pow_nonnegative_integer_exponent.argtypes = [
        _CInterval,
        ctypes.c_uint32,
    ]
    lib.gi_interval_pow_nonnegative_integer_exponent.restype = _CInterval
    lib.gi_trans_pow_positive_integer_base.argtypes = [
        ctypes.c_uint64,
        _CInterval,
    ]
    lib.gi_trans_pow_positive_integer_base.restype = _CInterval
    lib.gi_remainder_mod_point.argtypes = [ctypes.c_double, ctypes.c_double]
    lib.gi_remainder_mod_point.restype = _CInterval
    lib.gi_remainder_fmod_point.argtypes = [ctypes.c_double, ctypes.c_double]
    lib.gi_remainder_fmod_point.restype = _CInterval
    lib.gi_common_factor_gcd_point.argtypes = [ctypes.c_double, ctypes.c_double]
    lib.gi_common_factor_gcd_point.restype = _CInterval
    lib.gi_common_factor_gcd_unit_upper.argtypes = [
        _CInterval,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.gi_common_factor_gcd_unit_upper.restype = ctypes.c_double
    lib.gi_common_factor_lcm_point.argtypes = [ctypes.c_double, ctypes.c_double]
    lib.gi_common_factor_lcm_point.restype = _CInterval

    for name in ("gt", "ge", "lt", "le", "eq"):
        func = getattr(lib, f"gi_interval_{name}")
        func.argtypes = [_CInterval, _CInterval]
        func.restype = _CBoolInterval

    lib.gi_trans_pi_multiple.argtypes = [ctypes.c_longlong, ctypes.c_longlong]
    lib.gi_trans_pi_multiple.restype = _CInterval
    for name in ("atan", "log2", "sin", "cos", "tan", *_ELEMENTARY_UNARY_FUNCTIONS):
        func = getattr(lib, f"gi_trans_{name}")
        func.argtypes = [_CInterval]
        func.restype = _CInterval
    lib.gi_trans_atan2.argtypes = [_CInterval, _CInterval]
    lib.gi_trans_atan2.restype = _CInterval
    lib.gi_trans_cbrt.argtypes = [_CInterval]
    lib.gi_trans_cbrt.restype = _CInterval
    lib.gi_trans_tan_defined.argtypes = [_CInterval]
    lib.gi_trans_tan_defined.restype = _CBoolInterval
    return cast(_ConfiguredLibrary, lib)


_LIB_CACHE: dict[Path, _ConfiguredLibrary] = {}


def _load_library(path: str | os.PathLike[str] | None = None) -> _ConfiguredLibrary:
    paths = [Path(path)] if path is not None else list(_candidate_library_paths())
    for candidate in paths:
        candidate = candidate.expanduser().resolve()
        if candidate.is_file():
            cached = _LIB_CACHE.get(candidate)
            if cached is not None:
                return cached
            lib = _configure_library(ctypes.CDLL(str(candidate)))
            _LIB_CACHE[candidate] = lib
            return lib

    searched = ", ".join(str(candidate) for candidate in paths)
    raise FileNotFoundError(
        "could not find the graphing shared library; run `make shared` first. "
        f"Searched: {searched}"
    )
