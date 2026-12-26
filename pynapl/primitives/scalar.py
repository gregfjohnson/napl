"""Scalar monadic and dyadic primitives (Milestone 1 core subset; expanded in Milestone 2).

Follows aplette/source/execute/ex_dscal.c and ex_ddyad.c:
- Scalar extension: scalar OR 1-element vector extends to match the other operand's shape.
- Mixed char/numeric rule: ONLY '=' and '≠' allow mixing char and numeric (comparing unequal);
  all other mixed operations raise AplDomainError.
- 0 ÷ 0 == 1.0; x ÷ 0 (x != 0) raises AplDomainError/AplImplicitError.
- 0 * 0 == 1.0.
- All comparisons, floor, ceiling, and boolean checks respect Qct (fuzz).
"""

from __future__ import annotations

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
)
from ..values import AplValue, NUM_DTYPE

SCALAR_MONADIC_OPS: FrozenSet[str] = frozenset({
    "+", "-", "×", "÷", "*", "|", "⌊", "⌈", "~",
})

SCALAR_DYADIC_OPS: FrozenSet[str] = frozenset({
    "+", "-", "×", "÷", "*", "|", "⌊", "⌈",
    "<", "≤", "=", "≥", ">", "≠",
    "∧", "∨", "⍲", "⍱",
})

_MAX_EXP = 709.0


def conform_scalar_arrays(a: AplValue, b: AplValue) -> Tuple[np.ndarray, np.ndarray, Tuple[int, ...]]:
    """Conform two AplValues according to aplette/source/execute/ex_ddyad.c.

    Returns (a_arr, b_arr, target_shape) where each array is broadcast-compatible
    with target_shape.
    """
    a_arr = a.arr
    b_arr = b.arr

    if a.rank < 2 and a.size == 1 and b.rank != 0:
        target_shape = b.shape
        return a_arr.reshape(()), b_arr, target_shape
    if b.rank < 2 and b.size == 1:
        target_shape = a.shape
        return a_arr, b_arr.reshape(()), target_shape

    if a.rank != b.rank:
        raise AplRankError("ranks do not match")
    if a.shape != b.shape:
        raise AplLengthError("dimensions do not match")
    return a_arr, b_arr, a.shape


def _clean_zero(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr
    return np.where(arr == 0.0, 0.0, arr)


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
        # Direction / signum
        res = np.sign(x).astype(NUM_DTYPE)
        return AplValue.from_array_unchecked(res)
    if op == "÷":
        if np.any(x == 0.0):
            raise AplImplicitError("division by 0 attempted")
        res = np.divide(1.0, x, dtype=NUM_DTYPE)
        return AplValue.from_array_unchecked(_clean_zero(res))
    if op == "*":
        with np.errstate(over="ignore"):
            if x.size > 0 and np.any(x > _MAX_EXP):
                raise AplLimitError("exponential overflow")
            res = np.exp(x, dtype=NUM_DTYPE)
        return AplValue.from_array_unchecked(res)
    if op == "|":
        res = np.abs(x, dtype=NUM_DTYPE)
        return AplValue.from_array_unchecked(_clean_zero(res))
    if op == "⌊":
        res = fuzz_floor(x, ct)
        return AplValue.from_array_unchecked(np.array(res, dtype=NUM_DTYPE))
    if op == "⌈":
        res = fuzz_ceil(x, ct)
        return AplValue.from_array_unchecked(np.array(res, dtype=NUM_DTYPE))
    if op == "~":
        b = rhs.as_bool_array(ct)
        res = (~b).astype(NUM_DTYPE)
        return AplValue.from_array_unchecked(res)

    raise AplDomainError(f"unsupported monadic scalar op {op!r}")


def _dyadic_power(a: np.ndarray, b: np.ndarray, ct: float) -> np.ndarray:
    """Elementwise power matching aplette/source/scalar_dyadic/ex_pwr.c."""
    aa, bb = np.broadcast_arrays(a, b)
    out = np.empty(aa.shape, dtype=NUM_DTYPE)
    it = np.nditer([aa, bb, out], flags=["refs_ok"], op_flags=[["readonly"], ["readonly"], ["writeonly"]])
    for x_arr, y_arr, z_arr in it:
        x = float(x_arr)
        y = float(y_arr)
        if x > 0.0:
            val = y * np.log(x)
            if val >= _MAX_EXP:
                raise AplLimitError("power overflow")
            z_arr[...] = np.exp(val)
        elif x == 0.0:
            if y == 0.0:
                z_arr[...] = 1.0
            elif y > 0.0:
                z_arr[...] = 0.0
            else:
                raise AplDomainError("zero raised to negative power")
        else:
            # Negative base requires integer exponent within tolerance
            r = round(y)
            if abs(y - r) <= ct or (ct == 0.0 and y == r):
                val = y * np.log(abs(x))
                if val >= _MAX_EXP:
                    raise AplLimitError("power overflow")
                mag = np.exp(val)
                z_arr[...] = -mag if (int(r) % 2 != 0) else mag
            else:
                raise AplDomainError("negative base with non-integer exponent")
    return _clean_zero(out)


def _dyadic_residue(m: np.ndarray, x: np.ndarray, ct: float) -> np.ndarray:
    """Elementwise APL residue (m | x): 0 | x == x; otherwise remainder with sign of m."""
    mm, xx = np.broadcast_arrays(m, x)
    out = np.empty(mm.shape, dtype=NUM_DTYPE)
    it = np.nditer([mm, xx, out], op_flags=[["readonly"], ["readonly"], ["writeonly"]])
    for m_arr, x_arr, z_arr in it:
        mv = float(m_arr)
        xv = float(x_arr)
        if mv == 0.0:
            z_arr[...] = xv
        else:
            q = float(fuzz_floor(np.array(xv / mv, dtype=NUM_DTYPE), ct))
            r = xv - mv * q
            if abs(r) <= ct * max(abs(mv), abs(xv)):
                r = 0.0
            z_arr[...] = 0.0 if r == 0.0 else r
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
        res = _dyadic_power(a_arr, b_arr, ct)
        return AplValue.from_array_unchecked(res)
    if op == "|":
        res = _dyadic_residue(a_arr, b_arr, ct)
        return AplValue.from_array_unchecked(res)
    if op == "⌊":
        res = np.broadcast_to(np.minimum(a_arr, b_arr), shape)
        return AplValue.from_array_unchecked(_clean_zero(np.array(res, dtype=NUM_DTYPE)))
    if op == "⌈":
        res = np.broadcast_to(np.maximum(a_arr, b_arr), shape)
        return AplValue.from_array_unchecked(_clean_zero(np.array(res, dtype=NUM_DTYPE)))

    # Comparisons (with Qct fuzz)
    if op == "=":
        return AplValue.from_array_unchecked(np.array(np.broadcast_to(fuzz_eq_array(a_arr, b_arr, ct), shape), dtype=NUM_DTYPE))
    if op == "≠":
        return AplValue.from_array_unchecked(np.array(np.broadcast_to(fuzz_ne_array(a_arr, b_arr, ct), shape), dtype=NUM_DTYPE))
    if op == "<":
        return AplValue.from_array_unchecked(np.array(np.broadcast_to(fuzz_lt_array(a_arr, b_arr, ct), shape), dtype=NUM_DTYPE))
    if op == "≤":
        return AplValue.from_array_unchecked(np.array(np.broadcast_to(fuzz_le_array(a_arr, b_arr, ct), shape), dtype=NUM_DTYPE))
    if op == ">":
        return AplValue.from_array_unchecked(np.array(np.broadcast_to(fuzz_gt_array(a_arr, b_arr, ct), shape), dtype=NUM_DTYPE))
    if op == "≥":
        return AplValue.from_array_unchecked(np.array(np.broadcast_to(fuzz_ge_array(a_arr, b_arr, ct), shape), dtype=NUM_DTYPE))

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
        return AplValue.from_array_unchecked(np.array(np.broadcast_to(out, shape), dtype=NUM_DTYPE))

    raise AplDomainError(f"unsupported dyadic scalar op {op!r}")
