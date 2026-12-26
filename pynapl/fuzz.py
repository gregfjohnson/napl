"""Comparison tolerance (Qct / Lct) matching aplette/source/utility/fuzz.c."""

from __future__ import annotations

import math
from typing import Union

import numpy as np

from .errors import AplDomainError

DEFAULT_CT: float = 1.0e-13
_MAX_FLOAT64: float = float(np.finfo(np.float64).max)


def _safe_fuzz_tol(a: float, b: float, ct: float) -> float:
    return max(abs(a), abs(b)) * ct


def fuzz_cmp(d1: float, d2: float, ct: float = DEFAULT_CT) -> int:
    """Three-way tolerant comparison matching aplette/source/utility/fuzz.c.

    Returns:
        0  if d1 and d2 are equal within relative tolerance ct
        1  if d1 > d2 beyond tolerance
       -1  if d1 < d2 beyond tolerance

    Overflow-safe near MAXDOUBLE: checks `d1 - d2 <= tol` when signs match
    and `d2 + tol` could overflow float64.
    """
    if d1 == d2:
        return 0
    if ct == 0.0:
        return 1 if d1 > d2 else -1

    tol = _safe_fuzz_tol(d1, d2, ct)
    if d1 > d2:
        # Match aplette/source/utility/fuzz.c: `d2 + tol >= d1`, overflow-safe near MAXDOUBLE
        if d2 > 0.0 and d2 > _MAX_FLOAT64 - tol:
            return 0
        if d2 + tol >= d1:
            return 0
        return 1
    else:
        if d1 > 0.0 and d1 > _MAX_FLOAT64 - tol:
            return 0
        if d1 + tol >= d2:
            return 0
        return -1


def fuzz_eq_array(
    a: np.ndarray, b: np.ndarray, ct: float = DEFAULT_CT
) -> np.ndarray:
    """Vectorized tolerant equality matching aplette/source/utility/fuzz.c."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if ct == 0.0:
        return (a == b).astype(np.float64)
    tol = np.maximum(np.abs(a), np.abs(b)) * ct
    # Overflow-safe `(a + tol >= b) & (b + tol >= a)`:
    # If `a + tol` overflows to +inf for finite `a, b > 0`, `a + tol >= b` is True,
    # matching the overflow-safe scalar check. Guard opposite-sign huge values via `tol`.
    with np.errstate(over="ignore", invalid="ignore"):
        eq = (a == b) | ((a + tol >= b) & (b + tol >= a))
    return eq.astype(np.float64)


def fuzz_ne_array(
    a: np.ndarray, b: np.ndarray, ct: float = DEFAULT_CT
) -> np.ndarray:
    return (1.0 - fuzz_eq_array(a, b, ct)).astype(np.float64)


def fuzz_lt_array(
    a: np.ndarray, b: np.ndarray, ct: float = DEFAULT_CT
) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if ct == 0.0:
        return (a < b).astype(np.float64)
    eq = fuzz_eq_array(a, b, ct).astype(bool)
    return ((a < b) & ~eq).astype(np.float64)


def fuzz_le_array(
    a: np.ndarray, b: np.ndarray, ct: float = DEFAULT_CT
) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if ct == 0.0:
        return (a <= b).astype(np.float64)
    eq = fuzz_eq_array(a, b, ct).astype(bool)
    return ((a <= b) | eq).astype(np.float64)


def fuzz_gt_array(
    a: np.ndarray, b: np.ndarray, ct: float = DEFAULT_CT
) -> np.ndarray:
    return fuzz_lt_array(b, a, ct)


def fuzz_ge_array(
    a: np.ndarray, b: np.ndarray, ct: float = DEFAULT_CT
) -> np.ndarray:
    return fuzz_le_array(b, a, ct)


def fuzz_floor(x: np.ndarray, ct: float = DEFAULT_CT) -> np.ndarray:
    """Tolerant floor matching aplette/source/scalar_monadic/ex_floor.c."""
    arr = np.asarray(x, dtype=np.float64)
    res = np.floor(arr + ct)
    # Normalize -0.0 to 0.0
    return np.where(res == 0.0, 0.0, res)


def fuzz_ceil(x: np.ndarray, ct: float = DEFAULT_CT) -> np.ndarray:
    """Tolerant ceiling matching aplette/source/scalar_monadic/ex_ceil.c."""
    arr = np.asarray(x, dtype=np.float64)
    res = np.ceil(arr - ct)
    return np.where(res == 0.0, 0.0, res)


def fuzz_is_int(x: float, ct: float = DEFAULT_CT) -> bool:
    """True if scalar float x is within fuzz tolerance of an integer."""
    if not math.isfinite(x):
        return False
    r = round(x)
    return fuzz_cmp(x, float(r), ct) == 0


def fuzz_to_int(x: Union[float, np.floating], ct: float = DEFAULT_CT) -> int:
    """Convert scalar float to int using fuzz tolerance, or raise DomainError."""
    xf = float(x)
    if not math.isfinite(xf):
        raise AplDomainError("expected integer")
    r = round(xf)
    if fuzz_cmp(xf, float(r), ct) != 0:
        raise AplDomainError("expected integer")
    return int(r)
