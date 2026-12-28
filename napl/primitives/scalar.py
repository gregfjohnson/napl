# Copyright (C) 2026 Greg Johnson
# SPDX-License-Identifier: GPL-2.0-only

"""Full scalar monadic and dyadic primitives + circular/trig + auto-promoting complex128.

Matches aplette/source/execute/ex_dscal.c, ex_ddyad.c, scalar_monadic/, scalar_dyadic/
with ISO/Dyalog APL complex auto-promotion & demotion:
- Real arrays remain np.float64; operations producing complex results (e.g. `1 * 0.5,
  *@O `1, `1 O 2, complex literals 3J4) promote to np.complex128 and demote back to
  np.float64 whenever imaginary parts vanish.
- Monadic '+' is complex conjugate (no-op on reals).
- Circular functions cover -12..+12 (including 9○ real, 10○ mag, 11○ imag, 12○ phase).
"""

from __future__ import annotations

import cmath
import math
from typing import FrozenSet, Tuple

import numpy as np

from ..env import Env
from ..errors import (
    AplDomainError,
    AplImplicitError,
    AplLengthError,
    AplLimitError,
    AplRankError,
)
from ..fuzz import (
    fuzz_ceil,
    fuzz_complex_ceil,
    fuzz_complex_floor,
    fuzz_eq_array,
    fuzz_floor,
    fuzz_ge_array,
    fuzz_gt_array,
    fuzz_le_array,
    fuzz_lt_array,
    fuzz_ne_array,
    fuzz_to_int,
)
from ..values import AplValue, COMPLEX_DTYPE, NUM_DTYPE

SCALAR_MONADIC_OPS: FrozenSet[str] = frozenset({
    "+", "-", "×", "÷", "*", "|", "⌊", "⌈", "~", "⍟", "!", "○",
})

SCALAR_DYADIC_OPS: FrozenSet[str] = frozenset({
    "+", "-", "×", "÷", "*", "|", "⌊", "⌈", "⍟", "!", "○",
    "<", "≤", "=", "≥", ">", "≠",
    "∧", "∨", "⍲", "⍱",
})

_MAX_EXP = 709.0
_MIN_FLOAT32 = 1.17549435e-38
_IMAG_CLEAN_TOL = 1e-15


def conform_scalar_arrays(
    a: AplValue, b: AplValue
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, ...]]:
    """Conform two AplValues according to aplette/source/execute/ex_ddyad.c."""
    a_arr = a.arr
    b_arr = b.arr

    if a.rank < 2 and a.size == 1 and b.rank != 0:
        return a_arr.reshape(()), b_arr, b.shape
    if b.rank < 2 and b.size == 1:
        return a_arr, b_arr.reshape(()), a.shape

    if a.rank != b.rank:
        raise AplRankError("ranks do not match")
    if a.shape != b.shape:
        raise AplLengthError("dimensions do not match")
    return a_arr, b_arr, a.shape


def _clean_zero(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr
    if np.iscomplexobj(arr):
        re = np.where(arr.real == 0.0, 0.0, arr.real)
        im = np.where(arr.imag == 0.0, 0.0, arr.imag)
        return (re + 1j * im).astype(COMPLEX_DTYPE)
    return np.where(arr == 0.0, 0.0, arr)


def _clean_complex_roundoff(arr: np.ndarray) -> np.ndarray:
    """Zero out sub-1e-15 imaginary roundoff relative to non-zero real part, then demote if real."""
    zc = np.asarray(arr, dtype=COMPLEX_DTYPE)
    if zc.size == 0:
        return zc
    re = np.where(zc.real == 0.0, 0.0, zc.real)
    im = np.where(zc.imag == 0.0, 0.0, zc.imag)
    # Clean tiny imag noise only when real part is non-zero (preserves pure tiny 0J1e-20!)
    tiny_im = (re != 0.0) & (np.abs(im) <= np.abs(re) * _IMAG_CLEAN_TOL)
    im = np.where(tiny_im, 0.0, im)
    tiny_re = (im != 0.0) & (np.abs(re) <= np.abs(im) * _IMAG_CLEAN_TOL)
    re = np.where(tiny_re, 0.0, re)
    if np.all(im == 0.0):
        return np.array(re, dtype=NUM_DTYPE)
    return (re + 1j * im).astype(COMPLEX_DTYPE)


# Lanczos coefficients (g=7, n=9) for accurate complex gamma(z)
_LANCZOS_P = (
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
)


def _complex_gamma(z: complex) -> complex:
    if z.imag == 0.0:
        r = z.real
        if r <= 0.0 and r == math.floor(r):
            raise AplDomainError("factorial of negative integer")
        try:
            return complex(math.gamma(r), 0.0)
        except (ValueError, OverflowError) as exc:
            raise AplLimitError(f"factorial overflow: {exc}") from exc
    if z.real < 0.5:
        return math.pi / (cmath.sin(math.pi * z) * _complex_gamma(1.0 - z))
    zm = z - 1.0
    x = complex(_LANCZOS_P[0], 0.0)
    for i, coeff in enumerate(_LANCZOS_P[1:], start=1):
        x += coeff / (zm + i)
    t = zm + 7.5
    return cmath.sqrt(2.0 * math.pi) * (t ** (zm + 0.5)) * cmath.exp(-t) * x


def _monadic_factorial(x: np.ndarray) -> np.ndarray:
    if np.iscomplexobj(x):
        out = np.empty(x.shape, dtype=COMPLEX_DTYPE)
        it = np.nditer([x, out], op_flags=[["readonly"], ["writeonly"]])
        for x_arr, z_arr in it:
            z_arr[...] = _complex_gamma(complex(x_arr) + 1.0)
        return _clean_complex_roundoff(out)

    out = np.empty(x.shape, dtype=NUM_DTYPE)
    it = np.nditer([x, out], op_flags=[["readonly"], ["writeonly"]])
    for x_arr, z_arr in it:
        v = float(x_arr)
        if v < 0.0 and v == math.floor(v):
            raise AplDomainError("factorial of negative integer")
        try:
            z_arr[...] = math.gamma(v + 1.0)
        except (ValueError, OverflowError) as exc:
            raise AplLimitError(f"factorial overflow/domain: {exc}") from exc
    return _clean_zero(out)


def apply_scalar_monadic(op: str, rhs: AplValue, env: Env) -> AplValue:
    """Apply a monadic scalar primitive (real & auto-promoting complex128)."""
    x = rhs.require_numeric()
    ct = env.ct

    if op == "+":
        # Complex conjugate (identity on real float64)
        if rhs.is_real:
            return rhs
        return AplValue.from_numeric_array(np.conj(x).copy())
    if op == "-":
        return AplValue.from_numeric_array(-x)
    if op == "×":
        if rhs.is_real:
            res = np.sign(x).astype(NUM_DTYPE)
            return AplValue.from_array_unchecked(res)
        # Complex direction (signum): z / |z| where z != 0 else 0
        mag = np.abs(x)
        safe_mag = np.where(mag == 0.0, 1.0, mag)
        res = np.where(mag == 0.0, 0.0 + 0.0j, x / safe_mag)
        return AplValue.from_numeric_array(_clean_complex_roundoff(res))
    if op == "÷":
        if np.any(x == 0):
            raise AplDomainError("reciprocal of zero attempted")
        res = np.divide(1.0, x)
        return AplValue.from_numeric_array(res)
    if op == "*":
        with np.errstate(over="ignore", under="ignore"):
            if x.size > 0 and np.any(x.real > _MAX_EXP):
                raise AplLimitError("exponential overflow")
            res = np.exp(x)
        if np.iscomplexobj(res):
            res = _clean_complex_roundoff(res)
        return AplValue.from_numeric_array(res)
    if op == "⍟":
        if x.size > 0 and np.any(x == 0):
            raise AplDomainError("logarithm of zero")
        if rhs.is_real and x.size > 0 and np.any(x < 0.0):
            res = np.log(x.astype(COMPLEX_DTYPE))
            return AplValue.from_numeric_array(_clean_complex_roundoff(res))
        res = np.log(x)
        if np.iscomplexobj(res):
            res = _clean_complex_roundoff(res)
        return AplValue.from_numeric_array(res)
    if op == "|":
        # Modulus is always real float64
        res = np.abs(x).astype(NUM_DTYPE)
        return AplValue.from_array_unchecked(_clean_zero(res))
    if op == "⌊":
        if rhs.is_complex:
            return AplValue.from_numeric_array(fuzz_complex_floor(x, ct))
        res = fuzz_floor(x, ct)
        return AplValue.from_array_unchecked(np.array(res, dtype=NUM_DTYPE))
    if op == "⌈":
        if rhs.is_complex:
            return AplValue.from_numeric_array(fuzz_complex_ceil(x, ct))
        res = fuzz_ceil(x, ct)
        return AplValue.from_array_unchecked(np.array(res, dtype=NUM_DTYPE))
    if op == "!":
        return AplValue.from_numeric_array(_monadic_factorial(x))
    if op == "○":
        return AplValue.from_numeric_array(math.pi * x)
    if op == "~":
        res = (x == 0).astype(NUM_DTYPE)
        return AplValue.from_array_unchecked(res)

    raise AplDomainError(f"unsupported monadic scalar op {op!r}")


def _dyadic_power(a: np.ndarray, b: np.ndarray, ct: float) -> np.ndarray:
    """Vectorized elementwise power with auto-promotion to complex128 for negative bases."""
    aa, bb = np.broadcast_arrays(a, b)
    if aa.size == 0:
        dtype = COMPLEX_DTYPE if (np.iscomplexobj(aa) or np.iscomplexobj(bb)) else NUM_DTYPE
        return np.empty(aa.shape, dtype=dtype)

    if np.iscomplexobj(aa) or np.iscomplexobj(bb):
        ac = aa.astype(COMPLEX_DTYPE)
        bc = bb.astype(COMPLEX_DTYPE)
        zero_a = ac == 0
        if np.any(zero_a & (bc.real < 0.0)):
            raise AplDomainError("zero raised to negative power")
        if np.any(zero_a & (bc.real == 0.0) & (bc.imag != 0.0)):
            raise AplDomainError("zero raised to imaginary power")
        safe_a = np.where(zero_a, 1.0 + 0.0j, ac)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            log_term = bc * np.log(safe_a)
            if np.any(log_term.real >= _MAX_EXP):
                raise AplLimitError("power overflow")
            res = np.exp(log_term)
        res = np.where(zero_a, np.where(bc == 0, 1.0 + 0.0j, 0.0 + 0.0j), res)
        return _clean_complex_roundoff(res)

    # Real float64 fast path — check whether any element needs complex promotion
    neg = aa < 0.0
    if np.any(neg):
        yn = bb[neg]
        r = np.rint(yn)
        int_ok = (yn == r) if ct == 0.0 else (np.abs(yn - r) <= ct)
        if not np.all(int_ok):
            # Auto-promote to complex128! (e.g. `1 * 0.5 -> 0J1)
            return _dyadic_power(aa.astype(COMPLEX_DTYPE), bb.astype(COMPLEX_DTYPE), ct)

    out = np.empty(aa.shape, dtype=NUM_DTYPE)
    pos = aa > 0.0
    zero = aa == 0.0

    if np.any(pos):
        xp = aa[pos]
        yp = bb[pos]
        with np.errstate(over="ignore", under="ignore"):
            if np.any(yp * np.log(xp) >= _MAX_EXP):
                raise AplLimitError("power overflow")
            out[pos] = np.power(xp, yp)

    if np.any(zero):
        yz = bb[zero]
        if np.any(yz < 0.0):
            raise AplDomainError("zero raised to negative power")
        out[zero] = np.where(yz == 0.0, 1.0, 0.0)

    if np.any(neg):
        xn = aa[neg]
        yn = bb[neg]
        r = np.rint(yn)
        axn = np.abs(xn)
        with np.errstate(over="ignore", under="ignore"):
            if np.any(yn * np.log(axn) >= _MAX_EXP):
                raise AplLimitError("power overflow")
            mag = np.power(axn, yn)
        odd = (r.astype(np.int64) & 1) != 0
        out[neg] = np.where(odd, -mag, mag)

    return _clean_zero(out)


def _dyadic_log(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Elementwise base-a logarithm of b: log(b) / log(a) (auto-promotes to complex128)."""
    aa, bb = np.broadcast_arrays(a, b)
    if aa.size == 0:
        return np.empty(aa.shape, dtype=NUM_DTYPE)
    if np.any(aa == 0) or np.any(aa == 1) or np.any(bb == 0):
        raise AplDomainError("invalid logarithm domain")
    if np.iscomplexobj(aa) or np.iscomplexobj(bb) or np.any(aa < 0.0) or np.any(bb < 0.0):
        res = np.log(bb.astype(COMPLEX_DTYPE)) / np.log(aa.astype(COMPLEX_DTYPE))
        return _clean_complex_roundoff(res)
    res = (np.log(bb) / np.log(aa)).astype(NUM_DTYPE)
    return _clean_zero(res)


def _dyadic_residue(m: np.ndarray, x: np.ndarray, ct: float) -> np.ndarray:
    """Vectorized APL residue (m | x) for real & Gaussian complex numbers."""
    mm, xx = np.broadcast_arrays(m, x)
    if mm.size == 0:
        dtype = COMPLEX_DTYPE if (np.iscomplexobj(mm) or np.iscomplexobj(xx)) else NUM_DTYPE
        return np.empty(mm.shape, dtype=dtype)

    if np.iscomplexobj(mm) or np.iscomplexobj(xx):
        mc = mm.astype(COMPLEX_DTYPE)
        xc = xx.astype(COMPLEX_DTYPE)
        zero_m = mc == 0
        safe_m = np.where(zero_m, 1.0 + 0.0j, mc)
        q = fuzz_complex_floor(xc / safe_m, ct)
        r = xc - safe_m * q
        zero_r = (np.abs(r) < ct) | (np.abs(r - safe_m) < ct)
        r = np.where(zero_r, 0.0 + 0.0j, r)
        out = np.where(zero_m, xc, r)
        return _clean_complex_roundoff(out)

    zero_m = mm == 0.0
    safe_m = np.where(zero_m, 1.0, mm)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        r = xx - safe_m * np.floor(_MIN_FLOAT32 + xx / safe_m)
    zero_r = (np.abs(r) < ct) | (np.abs(r - safe_m) < ct) | (r == safe_m)
    r = np.where(zero_r, 0.0, r)
    out = np.where(zero_m, xx, r).astype(NUM_DTYPE)
    return _clean_zero(out)


def _dyadic_binomial(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Elementwise binomial a ! b == C(b, a) (real & complex)."""
    aa, bb = np.broadcast_arrays(a, b)
    if np.iscomplexobj(aa) or np.iscomplexobj(bb):
        out = np.empty(aa.shape, dtype=COMPLEX_DTYPE)
        it = np.nditer([aa, bb, out], op_flags=[["readonly"], ["readonly"], ["writeonly"]])
        for a_arr, b_arr, z_arr in it:
            av = complex(a_arr)
            bv = complex(b_arr)
            z_arr[...] = _complex_gamma(bv + 1.0) / (
                _complex_gamma(av + 1.0) * _complex_gamma(bv - av + 1.0)
            )
        return _clean_complex_roundoff(out)

    out = np.empty(aa.shape, dtype=NUM_DTYPE)
    it = np.nditer([aa, bb, out], op_flags=[["readonly"], ["readonly"], ["writeonly"]])
    for a_arr, b_arr, z_arr in it:
        av = float(a_arr)
        bv = float(b_arr)
        if av == math.floor(av) and bv == math.floor(bv):
            ai = int(av)
            bi = int(bv)
            if bi >= 0:
                z_arr[...] = 0.0 if (ai < 0 or ai > bi) else float(math.comb(bi, ai))
                continue
        ba = bv - av
        neg_int_a = av < 0.0 and av == math.floor(av)
        neg_int_b = bv < 0.0 and bv == math.floor(bv)
        neg_int_ba = ba < 0.0 and ba == math.floor(ba)
        if neg_int_b:
            if (neg_int_a and not neg_int_ba) or (neg_int_ba and not neg_int_a):
                z_arr[...] = 0.0
            else:
                raise AplDomainError("binomial pole")
        elif neg_int_a or neg_int_ba:
            z_arr[...] = 0.0
        else:
            try:
                z_arr[...] = math.gamma(bv + 1.0) / (
                    math.gamma(av + 1.0) * math.gamma(ba + 1.0)
                )
            except (ValueError, OverflowError) as exc:
                raise AplLimitError(f"binomial overflow: {exc}") from exc
    return _clean_zero(out)


def _apply_circular_code(fn_code: int, x: np.ndarray) -> np.ndarray:
    """Vectorized circular/trig function for integer code -12..+12 (auto-promoting complex)."""
    is_cplx = np.iscomplexobj(x)

    if fn_code == 0:
        v = 1.0 - x * x
        if not is_cplx and np.any(v < 0.0):
            return _clean_complex_roundoff(np.sqrt(v.astype(COMPLEX_DTYPE)))
        res = np.sqrt(v)
    elif fn_code == 1:
        res = np.sin(x)
    elif fn_code == 2:
        res = np.cos(x)
    elif fn_code == 3:
        c = np.cos(x)
        s = np.sin(x)
        with np.errstate(divide="ignore", invalid="ignore"):
            res = np.where(c == 0, math.exp(_MAX_EXP), s / c)
    elif fn_code == 4:
        res = np.sqrt(1.0 + x * x)
    elif fn_code == 5:
        if np.any((x.real < -_MAX_EXP) | (x.real > _MAX_EXP)):
            raise AplLimitError("input range overflow")
        res = np.sinh(x)
    elif fn_code == 6:
        if np.any((x.real < -_MAX_EXP) | (x.real > _MAX_EXP)):
            raise AplLimitError("input range overflow")
        res = np.cosh(x)
    elif fn_code == 7:
        res = np.tanh(x)
    elif fn_code == 8:
        # sqrt(-1 - z^2)
        v = (-1.0 - x * x).astype(COMPLEX_DTYPE)
        return _clean_complex_roundoff(np.sqrt(v))
    elif fn_code == 9:
        # Real part
        return _clean_zero(np.asarray(x.real, dtype=NUM_DTYPE))
    elif fn_code == 10:
        # Magnitude |z|
        return _clean_zero(np.abs(x).astype(NUM_DTYPE))
    elif fn_code == 11:
        # Imaginary part
        return _clean_zero(np.asarray(x.imag, dtype=NUM_DTYPE))
    elif fn_code == 12:
        # Phase (argument in radians)
        return _clean_zero(np.angle(x).astype(NUM_DTYPE))
    elif fn_code == -1:
        if not is_cplx and np.any((x < -1.0) | (x > 1.0)):
            return _clean_complex_roundoff(np.arcsin(x.astype(COMPLEX_DTYPE)))
        res = np.arcsin(x)
    elif fn_code == -2:
        if not is_cplx and np.any((x < -1.0) | (x > 1.0)):
            return _clean_complex_roundoff(np.arccos(x.astype(COMPLEX_DTYPE)))
        res = np.arccos(x)
    elif fn_code == -3:
        res = np.arctan(x)
    elif fn_code == -4:
        v = x * x - 1.0
        if not is_cplx and np.any(v < 0.0):
            return _clean_complex_roundoff(np.sqrt(v.astype(COMPLEX_DTYPE)))
        res = np.sqrt(v)
    elif fn_code == -5:
        res = np.arcsinh(x)
    elif fn_code == -6:
        if not is_cplx and np.any(x < 1.0):
            return _clean_complex_roundoff(np.arccosh(x.astype(COMPLEX_DTYPE)))
        res = np.arccosh(x)
    elif fn_code == -7:
        if not is_cplx and np.any((x < -1.0) | (x > 1.0)):
            return _clean_complex_roundoff(np.arctanh(x.astype(COMPLEX_DTYPE)))
        with np.errstate(divide="ignore"):
            res = np.arctanh(x)
    elif fn_code == -8:
        v = (-1.0 - x * x).astype(COMPLEX_DTYPE)
        return _clean_complex_roundoff(-np.sqrt(v))
    elif fn_code == -9:
        res = x
    elif fn_code == -10:
        res = np.conj(x)
    elif fn_code == -11:
        return _clean_complex_roundoff(x * 1j)
    elif fn_code == -12:
        return _clean_complex_roundoff(np.exp(1j * x))
    else:
        raise AplDomainError("range for circular functions is -12 to +12")

    if np.iscomplexobj(res):
        return _clean_complex_roundoff(res)
    return _clean_zero(np.asarray(res, dtype=NUM_DTYPE))


def _dyadic_circular(k: np.ndarray, x: np.ndarray, ct: float) -> np.ndarray:
    """Vectorized circular/trig function k ○ x (-12..+12)."""
    kk, xx = np.broadcast_arrays(k, x)
    if kk.size == 0:
        return np.empty(kk.shape, dtype=NUM_DTYPE)

    if k.size == 1:
        code = fuzz_to_int(float(k.reshape(())), ct)
        return _apply_circular_code(code, xx)

    rounded = np.rint(kk)
    if not np.all(np.isfinite(kk)) or not np.all(
        (kk == rounded)
        if ct == 0.0
        else (np.abs(kk - rounded) <= np.maximum(np.abs(kk), np.abs(rounded)) * ct)
    ):
        raise AplDomainError("circular left argument must be integer")
    codes = rounded.astype(np.int64)
    results = []
    any_complex = False
    unique_codes = np.unique(codes).tolist()
    for code in unique_codes:
        mask = codes == code
        part = _apply_circular_code(int(code), xx[mask])
        if np.iscomplexobj(part):
            any_complex = True
        results.append((mask, part))

    out = np.empty(kk.shape, dtype=COMPLEX_DTYPE if any_complex else NUM_DTYPE)
    for mask, part in results:
        out[mask] = part
    return _clean_complex_roundoff(out) if any_complex else _clean_zero(out)


def apply_scalar_dyadic(op: str, lhs: AplValue, rhs: AplValue, env: Env) -> AplValue:
    """Apply a dyadic scalar primitive (real & auto-promoting complex128)."""
    ct = env.ct

    if lhs.is_char != rhs.is_char:
        if op in ("=", "≠"):
            _, _, shape = conform_scalar_arrays(lhs, rhs)
            fill = 0.0 if op == "=" else 1.0
            res = np.full(shape, fill, dtype=NUM_DTYPE)
            return AplValue.from_array_unchecked(res)
        raise AplDomainError("cannot mix character and numeric operands")

    if lhs.is_char and rhs.is_char:
        if op not in ("=", "≠"):
            raise AplDomainError(f"character operands not supported for {op!r}")
        a_arr, b_arr, shape = conform_scalar_arrays(lhs, rhs)
        eq = np.broadcast_to(a_arr == b_arr, shape)
        res = eq.astype(NUM_DTYPE) if op == "=" else (~eq).astype(NUM_DTYPE)
        return AplValue.from_array_unchecked(np.array(res, dtype=NUM_DTYPE))

    a_arr, b_arr, shape = conform_scalar_arrays(lhs, rhs)

    if op == "+":
        res = np.broadcast_to(a_arr + b_arr, shape)
        return AplValue.from_numeric_array(np.array(res, copy=True))
    if op == "-":
        res = np.broadcast_to(a_arr - b_arr, shape)
        return AplValue.from_numeric_array(np.array(res, copy=True))
    if op == "×":
        res = np.broadcast_to(a_arr * b_arr, shape)
        return AplValue.from_numeric_array(np.array(res, copy=True))
    if op == "÷":
        aa, bb = np.broadcast_arrays(a_arr, b_arr)
        zero_div_nonzero = (bb == 0) & (aa != 0)
        if np.any(zero_div_nonzero):
            raise AplImplicitError("division by 0 attempted")
        both_zero = (bb == 0) & (aa == 0)
        safe_b = np.where(both_zero, 1.0, bb)
        res = np.where(both_zero, 1.0, aa / safe_b)
        return AplValue.from_numeric_array(res)
    if op == "*":
        return AplValue.from_numeric_array(_dyadic_power(a_arr, b_arr, ct))
    if op == "⍟":
        return AplValue.from_numeric_array(_dyadic_log(a_arr, b_arr))
    if op == "|":
        return AplValue.from_numeric_array(_dyadic_residue(a_arr, b_arr, ct))
    if op == "!":
        return AplValue.from_numeric_array(_dyadic_binomial(a_arr, b_arr))
    if op == "○":
        k_real = lhs.require_real(ct)
        k_bc = k_real.reshape(()) if (lhs.rank < 2 and lhs.size == 1 and rhs.rank != 0) else k_real
        return AplValue.from_numeric_array(_dyadic_circular(k_bc, b_arr, ct))

    # Ordering & min/max require real operands
    if op in ("⌊", "⌈", "<", "≤", ">", "≥"):
        ra = lhs.require_real(ct)
        rb = rhs.require_real(ct)
        if lhs.rank < 2 and lhs.size == 1 and rhs.rank != 0:
            ra = ra.reshape(())
        elif rhs.rank < 2 and rhs.size == 1:
            rb = rb.reshape(())
        if op == "⌊":
            return AplValue.from_numeric_array(np.array(np.broadcast_to(np.minimum(ra, rb), shape), copy=True))
        if op == "⌈":
            return AplValue.from_numeric_array(np.array(np.broadcast_to(np.maximum(ra, rb), shape), copy=True))
        if op == "<":
            return AplValue.from_array_unchecked(
                np.array(np.broadcast_to(fuzz_lt_array(ra, rb, ct), shape), dtype=NUM_DTYPE)
            )
        if op == "≤":
            return AplValue.from_array_unchecked(
                np.array(np.broadcast_to(fuzz_le_array(ra, rb, ct), shape), dtype=NUM_DTYPE)
            )
        if op == ">":
            return AplValue.from_array_unchecked(
                np.array(np.broadcast_to(fuzz_gt_array(ra, rb, ct), shape), dtype=NUM_DTYPE)
            )
        return AplValue.from_array_unchecked(
            np.array(np.broadcast_to(fuzz_ge_array(ra, rb, ct), shape), dtype=NUM_DTYPE)
        )

    # Equality works on both real and complex arrays
    if op == "=":
        return AplValue.from_array_unchecked(
            np.array(np.broadcast_to(fuzz_eq_array(a_arr, b_arr, ct), shape), dtype=NUM_DTYPE)
        )
    if op == "≠":
        return AplValue.from_array_unchecked(
            np.array(np.broadcast_to(fuzz_ne_array(a_arr, b_arr, ct), shape), dtype=NUM_DTYPE)
        )

    # Boolean / Numeric GCD (∨) & LCM (∧) / NAND (⍲) & NOR (⍱)
    if op in ("∧", "∨"):
        return AplValue.from_numeric_array(_dyadic_gcd_lcm(op, a_arr, b_arr, ct))

    if op in ("⍲", "⍱"):
        ba = AplValue.from_numeric_array(np.array(a_arr, copy=True)).as_bool_array(ct)
        bb = AplValue.from_numeric_array(np.array(b_arr, copy=True)).as_bool_array(ct)
        out = ~(ba & bb) if op == "⍲" else ~(ba | bb)
        return AplValue.from_array_unchecked(
            np.array(np.broadcast_to(out, shape), dtype=NUM_DTYPE)
        )

    raise AplDomainError(f"unsupported dyadic scalar op {op!r}")


def _gcd_euclidean_real(a: np.ndarray, b: np.ndarray, ct: float) -> np.ndarray:
    """Vectorized Euclidean GCD for real float64 arrays (fast np.gcd for integers)."""
    aa, bb = np.broadcast_arrays(np.abs(a), np.abs(b))
    if aa.size == 0:
        return np.empty(aa.shape, dtype=NUM_DTYPE)

    # Exact integer fast path via C-speed np.gcd
    ra = np.rint(aa)
    rb = np.rint(bb)
    max_i64 = float(2**62)
    if (
        np.all(np.isfinite(aa))
        and np.all(np.isfinite(bb))
        and np.all(aa < max_i64)
        and np.all(bb < max_i64)
        and np.all(fuzz_eq_array(aa, ra, ct).astype(bool))
        and np.all(fuzz_eq_array(bb, rb, ct).astype(bool))
    ):
        return np.gcd(ra.astype(np.int64), rb.astype(np.int64)).astype(NUM_DTYPE)

    # General tolerant Euclidean iteration for non-integer reals
    u = aa.astype(NUM_DTYPE, copy=True)
    v = bb.astype(NUM_DTYPE, copy=True)
    tol = np.maximum(u, v) * max(ct, 1e-13)
    for _ in range(256):
        active = v > tol
        if not np.any(active):
            break
        rem = np.empty_like(v)
        rem[active] = u[active] - v[active] * np.floor(u[active] / v[active] + 1e-15)
        # If rem is within tolerance of v, it's 0
        near_v = active & (np.abs(rem - v) <= tol)
        rem = np.where(near_v, 0.0, rem)
        u_new = np.where(active, v, u)
        v_new = np.where(active, rem, v)
        u, v = u_new, v_new
    return _clean_zero(u)


def _gcd_euclidean_complex(a: np.ndarray, b: np.ndarray, ct: float) -> np.ndarray:
    """Vectorized Gaussian-integer Euclidean GCD for complex128 arrays."""
    u, v = np.broadcast_arrays(a.astype(COMPLEX_DTYPE), b.astype(COMPLEX_DTYPE))
    u = u.copy()
    v = v.copy()
    tol = np.maximum(np.abs(u), np.abs(v)) * max(ct, 1e-13)
    for _ in range(256):
        active = np.abs(v) > tol
        if not np.any(active):
            break
        q = fuzz_complex_floor(u[active] / v[active], ct)
        rem = u[active] - v[active] * q
        u_new = u.copy()
        v_new = v.copy()
        u_new[active] = v[active]
        v_new[active] = rem
        u, v = u_new, v_new
    # Normalize to first quadrant (re >= 0, im >= 0) when non-zero
    for _ in range(4):
        rot = (u.real < 0) | ((u.real == 0) & (u.imag < 0))
        if not np.any(rot):
            break
        u = np.where(rot, u * 1j, u)
    return _clean_complex_roundoff(u)


def _dyadic_gcd_lcm(op: str, a: np.ndarray, b: np.ndarray, ct: float) -> np.ndarray:
    """Dyadic ∨ (OR / GCD) and ∧ (AND / LCM) matching modern APL."""
    aa, bb = np.broadcast_arrays(a, b)
    if aa.size == 0:
        return np.empty(aa.shape, dtype=NUM_DTYPE)

    is_cplx = np.iscomplexobj(aa) or np.iscomplexobj(bb)
    if not is_cplx:
        # Fast boolean path when all values are 0 or 1
        a_bool_ok = np.all(
            fuzz_eq_array(aa, np.zeros((), dtype=NUM_DTYPE), ct).astype(bool)
            | fuzz_eq_array(aa, np.ones((), dtype=NUM_DTYPE), ct).astype(bool)
        )
        b_bool_ok = np.all(
            fuzz_eq_array(bb, np.zeros((), dtype=NUM_DTYPE), ct).astype(bool)
            | fuzz_eq_array(bb, np.ones((), dtype=NUM_DTYPE), ct).astype(bool)
        )
        if a_bool_ok and b_bool_ok:
            ba = fuzz_eq_array(aa, np.ones((), dtype=NUM_DTYPE), ct).astype(bool)
            bb_b = fuzz_eq_array(bb, np.ones((), dtype=NUM_DTYPE), ct).astype(bool)
            return (ba & bb_b if op == "∧" else ba | bb_b).astype(NUM_DTYPE)

        g = _gcd_euclidean_real(aa, bb, ct)
        if op == "∨":
            return g
        # LCM: |a * b| / gcd(a, b), with 0 if gcd == 0
        safe_g = np.where(g == 0.0, 1.0, g)
        res = np.where(g == 0.0, 0.0, np.abs((aa / safe_g) * bb))
        return _clean_zero(res)

    g = _gcd_euclidean_complex(aa, bb, ct)
    if op == "∨":
        return g
    zero_g = g == 0
    safe_g = np.where(zero_g, 1.0 + 0.0j, g)
    res = np.where(zero_g, 0.0 + 0.0j, (aa / safe_g) * bb)
    return _clean_complex_roundoff(res)
