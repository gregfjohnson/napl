# Copyright (C) 2026 Greg Johnson
# SPDX-License-Identifier: GPL-2.0-only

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
    """Vectorized tolerant equality matching aplette/source/utility/fuzz.c (real & complex)."""
    a = np.asarray(a)
    b = np.asarray(b)
    if np.iscomplexobj(a) or np.iscomplexobj(b):
        return fuzz_eq_complex_array(a, b, ct)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if ct == 0.0:
        return (a == b).astype(np.float64)
    tol = np.maximum(np.abs(a), np.abs(b)) * ct
    with np.errstate(over="ignore", invalid="ignore"):
        eq = (a == b) | ((a + tol >= b) & (b + tol >= a))
    return eq.astype(np.float64)


def fuzz_eq_complex_array(
    a: np.ndarray, b: np.ndarray, ct: float = DEFAULT_CT
) -> np.ndarray:
    """Vectorized tolerant equality for complex arrays: |a - b| <= ct * max(|a|, |b|)."""
    ac = np.asarray(a, dtype=np.complex128)
    bc = np.asarray(b, dtype=np.complex128)
    if ct == 0.0:
        return (ac == bc).astype(np.float64)
    tol = np.maximum(np.abs(ac), np.abs(bc)) * ct
    with np.errstate(over="ignore", invalid="ignore"):
        eq = (ac == bc) | (np.abs(ac - bc) <= tol)
    return eq.astype(np.float64)


def fuzz_complex_floor(z: np.ndarray, ct: float = DEFAULT_CT) -> np.ndarray:
    """McDonnell's Gaussian integer floor for complex arrays."""
    zc = np.asarray(z, dtype=np.complex128)
    re = zc.real
    im = zc.imag
    x = fuzz_floor(re, ct)
    y = fuzz_floor(im, ct)
    fx = re - x
    fy = im - y
    # Clamp slight negative fractional residuals caused by tolerant floor
    fx = np.where(fx < 0.0, 0.0, fx)
    fy = np.where(fy < 0.0, 0.0, fy)
    over = (fx + fy) >= 1.0
    inc_x = over & (fx >= fy)
    inc_y = over & (fx < fy)
    out_re = np.where(inc_x, x + 1.0, x)
    out_im = np.where(inc_y, y + 1.0, y)
    return (out_re + 1j * out_im).astype(np.complex128)


def fuzz_complex_ceil(z: np.ndarray, ct: float = DEFAULT_CT) -> np.ndarray:
    """McDonnell's Gaussian integer ceiling: ceil(z) == -floor(-z)."""
    zc = np.asarray(z, dtype=np.complex128)
    return -fuzz_complex_floor(-zc, ct)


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
