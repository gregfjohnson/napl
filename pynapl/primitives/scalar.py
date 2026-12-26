"""Full scalar monadic and dyadic primitives + circular/trig functions.

Matches aplette/source/execute/ex_dscal.c, ex_ddyad.c, scalar_monadic/, scalar_dyadic/:
- Scalar extension: scalar OR 1-element vector extends to match the other operand's shape.
- Mixed char/numeric rule: ONLY '=' and '≠' allow mixing char and numeric (comparing unequal);
  all other mixed operations raise AplDomainError.
- Monadic ÷ 0 raises AplDomainError; dyadic 0 ÷ 0 == 1.0, x ÷ 0 raises AplImplicitError.
- 0 * 0 == 1.0.
- All comparisons, floor, ceiling, residue, and boolean checks respect Qct (fuzz).
"""

from __future__ import annotations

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
    fuzz_eq_array,
    fuzz_floor,
    fuzz_ge_array,
    fuzz_gt_array,
    fuzz_le_array,
    fuzz_lt_array,
    fuzz_ne_array,
    fuzz_to_int,
)
from ..values import AplValue, NUM_DTYPE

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


def conform_scalar_arrays(
    a: AplValue, b: AplValue
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, ...]]:
    """Conform two AplValues according to aplette/source/execute/ex_ddyad.c.

    Returns (a_arr, b_arr, target_shape) where each array is broadcast-compatible
    with target_shape.
    """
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
    return np.where(arr == 0.0, 0.0, arr)


def _monadic_factorial(x: np.ndarray) -> np.ndarray:
    out = np.empty(x.shape, dtype=NUM_DTYPE)
    it = np.nditer([x, out], op_flags=[["readonly"], ["writeonly"]])
    for x_arr, z_arr in it:
        v = float(x_arr)
        # Negative integers are poles of gamma(v + 1)
        if v < 0.0 and v == math.floor(v):
            raise AplDomainError("factorial of negative integer")
        try:
            z_arr[...] = math.gamma(v + 1.0)
        except (ValueError, OverflowError) as exc:
            raise AplLimitError(f"factorial overflow/domain: {exc}") from exc
    return _clean_zero(out)


def apply_scalar_monadic(op: str, rhs: AplValue, env: Env) -> AplValue:
    """Apply a monadic scalar primitive."""
    x = rhs.require_numeric()
    ct = env.ct

    if op == "+":
        return rhs
    if op == "-":
        res = _clean_zero(-x)
        return AplValue.from_array_unchecked(np.array(res, dtype=NUM_DTYPE))
    if op == "×":
        res = np.sign(x).astype(NUM_DTYPE)
        return AplValue.from_array_unchecked(res)
    if op == "÷":
        if np.any(x == 0.0):
            raise AplDomainError("reciprocal of zero attempted")
        res = np.divide(1.0, x, dtype=NUM_DTYPE)
        return AplValue.from_array_unchecked(_clean_zero(res))
    if op == "*":
        with np.errstate(over="ignore", under="ignore"):
            if x.size > 0 and np.any(x > _MAX_EXP):
                raise AplLimitError("exponential overflow")
            res = np.exp(x, dtype=NUM_DTYPE)
        return AplValue.from_array_unchecked(_clean_zero(res))
    if op == "⍟":
        if x.size > 0 and np.any(x <= 0.0):
            raise AplDomainError("logarithm of non-positive number")
        res = np.log(x, dtype=NUM_DTYPE)
        return AplValue.from_array_unchecked(_clean_zero(res))
    if op == "|":
        res = np.abs(x, dtype=NUM_DTYPE)
        return AplValue.from_array_unchecked(_clean_zero(res))
    if op == "⌊":
        res = fuzz_floor(x, ct)
        return AplValue.from_array_unchecked(np.array(res, dtype=NUM_DTYPE))
    if op == "⌈":
        res = fuzz_ceil(x, ct)
        return AplValue.from_array_unchecked(np.array(res, dtype=NUM_DTYPE))
    if op == "!":
        res = _monadic_factorial(x)
        return AplValue.from_array_unchecked(res)
    if op == "○":
        res = (math.pi * x).astype(NUM_DTYPE)
        return AplValue.from_array_unchecked(_clean_zero(res))
    if op == "~":
        # Match aplette/source/scalar_monadic/ex_not.c: 1 iff x == 0 else 0
        res = (x == 0.0).astype(NUM_DTYPE)
        return AplValue.from_array_unchecked(res)

    raise AplDomainError(f"unsupported monadic scalar op {op!r}")


def _dyadic_power(a: np.ndarray, b: np.ndarray, ct: float) -> np.ndarray:
    """Elementwise power matching aplette/source/scalar_dyadic/ex_pwr.c."""
    aa, bb = np.broadcast_arrays(a, b)
    out = np.empty(aa.shape, dtype=NUM_DTYPE)
    it = np.nditer([aa, bb, out], op_flags=[["readonly"], ["readonly"], ["writeonly"]])
    for x_arr, y_arr, z_arr in it:
        x = float(x_arr)
        y = float(y_arr)
        if x > 0.0:
            val = y * math.log(x)
            if val >= _MAX_EXP:
                raise AplLimitError("power overflow")
            z_arr[...] = math.pow(x, y)
        elif x == 0.0:
            if y == 0.0:
                z_arr[...] = 1.0
            elif y > 0.0:
                z_arr[...] = 0.0
            else:
                raise AplDomainError("zero raised to negative power")
        else:
            r = round(y)
            if abs(y - r) <= ct or (ct == 0.0 and y == r):
                val = y * math.log(abs(x))
                if val >= _MAX_EXP:
                    raise AplLimitError("power overflow")
                mag = math.exp(val)
                z_arr[...] = -mag if (int(r) % 2 != 0) else mag
            else:
                raise AplDomainError("negative base with non-integer exponent")
    return _clean_zero(out)


def _dyadic_log(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Elementwise base-a logarithm of b: log(b) / log(a)."""
    aa, bb = np.broadcast_arrays(a, b)
    if aa.size > 0 and (np.any(aa <= 0.0) or np.any(aa == 1.0) or np.any(bb <= 0.0)):
        raise AplDomainError("invalid logarithm domain")
    res = (np.log(bb) / np.log(aa)).astype(NUM_DTYPE)
    return _clean_zero(res)


def _dyadic_residue(m: np.ndarray, x: np.ndarray, ct: float) -> np.ndarray:
    """Elementwise APL residue (m | x) matching aplette/source/scalar_dyadic/ex_mod.c."""
    mm, xx = np.broadcast_arrays(m, x)
    out = np.empty(mm.shape, dtype=NUM_DTYPE)
    it = np.nditer([mm, xx, out], op_flags=[["readonly"], ["readonly"], ["writeonly"]])
    for m_arr, x_arr, z_arr in it:
        d1 = float(m_arr)
        d2 = float(x_arr)
        if d1 == 0.0:
            z_arr[...] = d2
        else:
            r = d2 - d1 * math.floor(_MIN_FLOAT32 + d2 / d1)
            if abs(r) < ct or abs(r - d1) < ct or r == d1:
                r = 0.0
            z_arr[...] = 0.0 if r == 0.0 else r
    return out


def _dyadic_binomial(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Elementwise binomial a ! b == C(b, a) matching APL/aplette."""
    aa, bb = np.broadcast_arrays(a, b)
    out = np.empty(aa.shape, dtype=NUM_DTYPE)
    it = np.nditer([aa, bb, out], op_flags=[["readonly"], ["readonly"], ["writeonly"]])
    for a_arr, b_arr, z_arr in it:
        av = float(a_arr)
        bv = float(b_arr)
        # Fast exact integer path
        if av == math.floor(av) and bv == math.floor(bv):
            ai = int(av)
            bi = int(bv)
            if bi >= 0:
                if ai < 0 or ai > bi:
                    z_arr[...] = 0.0
                else:
                    z_arr[...] = float(math.comb(bi, ai))
                continue
        # General gamma path: gamma(b+1) / (gamma(a+1) * gamma(b-a+1))
        ba = bv - av
        neg_int_a = av < 0.0 and av == math.floor(av)
        neg_int_b = bv < 0.0 and bv == math.floor(bv)
        neg_int_ba = ba < 0.0 and ba == math.floor(ba)
        if neg_int_b:
            if neg_int_a and not neg_int_ba:
                z_arr[...] = 0.0
            elif neg_int_ba and not neg_int_a:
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


def _dyadic_circular(k: np.ndarray, x: np.ndarray, ct: float) -> np.ndarray:
    """Elementwise circular/trig function k ○ x matching aplette/source/scalar_dyadic/ex_cir.c."""
    kk, xx = np.broadcast_arrays(k, x)
    out = np.empty(kk.shape, dtype=NUM_DTYPE)
    it = np.nditer([kk, xx, out], op_flags=[["readonly"], ["readonly"], ["writeonly"]])
    for k_arr, x_arr, z_arr in it:
        fn_code = fuzz_to_int(float(k_arr), ct)
        f = float(x_arr)

        if fn_code == 0:
            v = 1.0 - f * f
            if v < 0.0:
                raise AplDomainError("square root of negative number")
            res = math.sqrt(v)
        elif fn_code == 1:
            res = math.sin(f)
        elif fn_code == 2:
            res = math.cos(f)
        elif fn_code == 3:
            c = math.cos(f)
            res = math.exp(_MAX_EXP) if c == 0.0 else math.sin(f) / c
        elif fn_code == 4:
            res = math.sqrt(1.0 + f * f)
        elif fn_code == 5:
            if f < -_MAX_EXP or f > _MAX_EXP:
                raise AplLimitError("input range overflow")
            res = math.sinh(f)
        elif fn_code == 6:
            if f < -_MAX_EXP or f > _MAX_EXP:
                raise AplLimitError("input range overflow")
            res = math.cosh(f)
        elif fn_code == 7:
            res = math.tanh(f)
        elif fn_code == -1:
            if f < -1.0 or f > 1.0:
                raise AplLimitError("range for arc sin is -1 to +1")
            res = math.asin(f)
        elif fn_code == -2:
            if f < -1.0 or f > 1.0:
                raise AplLimitError("range for arc cos is -1 to +1")
            res = math.acos(f)
        elif fn_code == -3:
            res = math.atan(f)
        elif fn_code == -4:
            v = f * f - 1.0
            if v < 0.0:
                raise AplDomainError("square root of negative number")
            res = math.sqrt(v)
        elif fn_code == -5:
            res = math.asinh(f)
        elif fn_code == -6:
            if f < 1.0:
                raise AplLimitError("range limit for arc cosh is 1")
            res = math.acosh(f)
        elif fn_code == -7:
            if f < -1.0 or f > 1.0:
                raise AplLimitError("range for arc tanh is -1 to +1")
            if f == 1.0:
                res = math.inf
            elif f == -1.0:
                res = -math.inf
            else:
                res = math.atanh(f)
        else:
            raise AplDomainError("range for circular functions is -7 to +7")

        z_arr[...] = 0.0 if res == 0.0 else res
    return out


def apply_scalar_dyadic(op: str, lhs: AplValue, rhs: AplValue, env: Env) -> AplValue:
    """Apply a dyadic scalar primitive."""
    ct = env.ct

    # Check mixed char/numeric rule (aplette/source/execute/ex_dscal.c)
    if lhs.is_char != rhs.is_char:
        if op in ("=", "≠"):
            _, _, shape = conform_scalar_arrays(lhs, rhs)
            fill = 0.0 if op == "=" else 1.0
            res = np.full(shape, fill, dtype=NUM_DTYPE)
            return AplValue.from_array_unchecked(res)
        raise AplDomainError("cannot mix character and numeric operands")

    # Both character arrays
    if lhs.is_char and rhs.is_char:
        if op not in ("=", "≠"):
            raise AplDomainError(f"character operands not supported for {op!r}")
        a_arr, b_arr, shape = conform_scalar_arrays(lhs, rhs)
        eq = np.broadcast_to(a_arr == b_arr, shape)
        res = eq.astype(NUM_DTYPE) if op == "=" else (~eq).astype(NUM_DTYPE)
        return AplValue.from_array_unchecked(np.array(res, dtype=NUM_DTYPE))

    # Both numeric arrays
    a_arr, b_arr, shape = conform_scalar_arrays(lhs, rhs)

    if op == "+":
        res = np.broadcast_to(a_arr + b_arr, shape)
        return AplValue.from_array_unchecked(_clean_zero(np.array(res, dtype=NUM_DTYPE)))
    if op == "-":
        res = np.broadcast_to(a_arr - b_arr, shape)
        return AplValue.from_array_unchecked(_clean_zero(np.array(res, dtype=NUM_DTYPE)))
    if op == "×":
        res = np.broadcast_to(a_arr * b_arr, shape)
        return AplValue.from_array_unchecked(_clean_zero(np.array(res, dtype=NUM_DTYPE)))
    if op == "÷":
        aa, bb = np.broadcast_arrays(a_arr, b_arr)
        zero_div_nonzero = (bb == 0.0) & (aa != 0.0)
        if np.any(zero_div_nonzero):
            raise AplImplicitError("division by 0 attempted")
        both_zero = (bb == 0.0) & (aa == 0.0)
        safe_b = np.where(both_zero, 1.0, bb)
        res = np.where(both_zero, 1.0, aa / safe_b).astype(NUM_DTYPE)
        return AplValue.from_array_unchecked(_clean_zero(res))
    if op == "*":
        return AplValue.from_array_unchecked(_dyadic_power(a_arr, b_arr, ct))
    if op == "⍟":
        return AplValue.from_array_unchecked(_dyadic_log(a_arr, b_arr))
    if op == "|":
        return AplValue.from_array_unchecked(_dyadic_residue(a_arr, b_arr, ct))
    if op == "!":
        return AplValue.from_array_unchecked(_dyadic_binomial(a_arr, b_arr))
    if op == "○":
        return AplValue.from_array_unchecked(_dyadic_circular(a_arr, b_arr, ct))
    if op == "⌊":
        res = np.broadcast_to(np.minimum(a_arr, b_arr), shape)
        return AplValue.from_array_unchecked(_clean_zero(np.array(res, dtype=NUM_DTYPE)))
    if op == "⌈":
        res = np.broadcast_to(np.maximum(a_arr, b_arr), shape)
        return AplValue.from_array_unchecked(_clean_zero(np.array(res, dtype=NUM_DTYPE)))

    # Comparisons (with Qct fuzz)
    if op == "=":
        return AplValue.from_array_unchecked(
            np.array(np.broadcast_to(fuzz_eq_array(a_arr, b_arr, ct), shape), dtype=NUM_DTYPE)
        )
    if op == "≠":
        return AplValue.from_array_unchecked(
            np.array(np.broadcast_to(fuzz_ne_array(a_arr, b_arr, ct), shape), dtype=NUM_DTYPE)
        )
    if op == "<":
        return AplValue.from_array_unchecked(
            np.array(np.broadcast_to(fuzz_lt_array(a_arr, b_arr, ct), shape), dtype=NUM_DTYPE)
        )
    if op == "≤":
        return AplValue.from_array_unchecked(
            np.array(np.broadcast_to(fuzz_le_array(a_arr, b_arr, ct), shape), dtype=NUM_DTYPE)
        )
    if op == ">":
        return AplValue.from_array_unchecked(
            np.array(np.broadcast_to(fuzz_gt_array(a_arr, b_arr, ct), shape), dtype=NUM_DTYPE)
        )
    if op == "≥":
        return AplValue.from_array_unchecked(
            np.array(np.broadcast_to(fuzz_ge_array(a_arr, b_arr, ct), shape), dtype=NUM_DTYPE)
        )

    # Boolean dyadic ops
    if op in ("∧", "∨", "⍲", "⍱"):
        ba = AplValue.from_array_unchecked(np.array(a_arr, dtype=NUM_DTYPE)).as_bool_array(ct)
        bb = AplValue.from_array_unchecked(np.array(b_arr, dtype=NUM_DTYPE)).as_bool_array(ct)
        if op == "∧":
            out = ba & bb
        elif op == "∨":
            out = ba | bb
        elif op == "⍲":
            out = ~(ba & bb)
        else:
            out = ~(ba | bb)
        return AplValue.from_array_unchecked(
            np.array(np.broadcast_to(out, shape), dtype=NUM_DTYPE)
        )

    raise AplDomainError(f"unsupported dyadic scalar op {op!r}")
