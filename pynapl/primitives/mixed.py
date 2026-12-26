"""Mixed APL primitives: ⍴, ⍳, ∈, ⍋, ⍒, ⊥, ⊤, ?, ⌹.

Notes:
- Grade up (⍋) and grade down (⍒) are strictly stable and respect Qct fuzz & Qio.
- Dyadic iota (⍳) and membership (∈) respect Qct fuzz for numerics and exact equality for chars.
- Domino (⌹) uses np.linalg.solve (square) / np.linalg.lstsq (overdetermined).
- Decode (⊥) and encode (⊤) match aplette/source/mixed_dyadic/ex_base.c & ex_rep.c.
"""

from __future__ import annotations

import functools
import math
import random
from typing import List, Optional

import numpy as np

from ..env import Env
from ..errors import (
    AplDomainError,
    AplLengthError,
    AplRankError,
)
from ..fuzz import fuzz_cmp
from ..values import AplValue, CHAR_DTYPE, NUM_DTYPE
from .operators import apply_inner_product, resolve_axis


# ---------------------------------------------------------------------------
# Shape & Reshape (⍴)
# ---------------------------------------------------------------------------


def apply_shape(rhs: AplValue) -> AplValue:
    if rhs.rank == 0:
        return AplValue.empty_num((0,))
    return AplValue.vector_num(rhs.shape)


def apply_reshape(lhs: AplValue, rhs: AplValue, env: Env) -> AplValue:
    dims = lhs.as_int_vector(env.ct)
    if any(d < 0 for d in dims):
        raise AplDomainError("reshape dimensions must be non-negative")
    target_shape = tuple(dims)
    total = math.prod(target_shape) if target_shape else 1
    dtype = NUM_DTYPE if rhs.is_numeric else CHAR_DTYPE

    if total == 0:
        return (
            AplValue.empty_num(target_shape)
            if rhs.is_numeric
            else AplValue.empty_char(target_shape)
        )
    if rhs.size == 0:
        return AplValue.from_array_unchecked(
            np.full(target_shape, rhs.fill_element, dtype=dtype)
        )

    flat = rhs.arr.ravel()
    reps = (total + flat.size - 1) // flat.size
    tiled = np.tile(flat, reps)[:total].reshape(target_shape)
    return AplValue.from_array_unchecked(tiled.copy())


# ---------------------------------------------------------------------------
# Index generator & Index-of (⍳)
# ---------------------------------------------------------------------------


def apply_iota_monadic(rhs: AplValue, env: Env) -> AplValue:
    n = rhs.as_int_scalar(env.ct)
    if n < 0:
        raise AplDomainError("index generator argument must be non-negative")
    arr = np.arange(env.io, env.io + n, dtype=NUM_DTYPE)
    return AplValue.from_array_unchecked(arr)


def apply_iota_dyadic(lhs: AplValue, rhs: AplValue, env: Env) -> AplValue:
    """Dyadic `v ⍳ a`: first index in vector `v` matching each element of `a`."""
    if lhs.rank != 1:
        raise AplRankError("dyadic iota left argument must be a vector")
    not_found = float(env.io + lhs.size)

    if rhs.size == 0:
        return AplValue.empty_num(rhs.shape)

    # Mismatched char/num -> never found
    if lhs.is_char != rhs.is_char:
        return AplValue.from_array_unchecked(
            np.full(rhs.shape, not_found, dtype=NUM_DTYPE)
        )

    out = np.empty(rhs.size, dtype=NUM_DTYPE)
    flat_r = rhs.arr.ravel()

    if lhs.is_char:
        lookup: dict[str, float] = {}
        for idx, ch in enumerate(lhs.arr.tolist()):
            if ch not in lookup:
                lookup[ch] = float(env.io + idx)
        for j, ch in enumerate(flat_r.tolist()):
            out[j] = lookup.get(ch, not_found)
    else:
        ct = env.ct
        lhs_list = lhs.arr.tolist()
        for j, val in enumerate(flat_r.tolist()):
            found = not_found
            for idx, cand in enumerate(lhs_list):
                if fuzz_cmp(val, cand, ct) == 0:
                    found = float(env.io + idx)
                    break
            out[j] = found

    return AplValue.from_array_unchecked(out.reshape(rhs.shape))


# ---------------------------------------------------------------------------
# Membership (∈)
# ---------------------------------------------------------------------------


def apply_membership(lhs: AplValue, rhs: AplValue, env: Env) -> AplValue:
    """Dyadic `a ∈ b`: 1.0 where element of `a` occurs anywhere in `b`, else 0.0."""
    if lhs.size == 0:
        return AplValue.empty_num(lhs.shape)
    if lhs.is_char != rhs.is_char or rhs.size == 0:
        return AplValue.from_array_unchecked(np.zeros(lhs.shape, dtype=NUM_DTYPE))

    out = np.empty(lhs.size, dtype=NUM_DTYPE)
    flat_l = lhs.arr.ravel()

    if lhs.is_char:
        haystack = set(rhs.arr.ravel().tolist())
        for i, ch in enumerate(flat_l.tolist()):
            out[i] = 1.0 if ch in haystack else 0.0
    else:
        ct = env.ct
        rhs_list = rhs.arr.ravel().tolist()
        for i, val in enumerate(flat_l.tolist()):
            out[i] = 1.0 if any(fuzz_cmp(val, cand, ct) == 0 for cand in rhs_list) else 0.0

    return AplValue.from_array_unchecked(out.reshape(lhs.shape))


# ---------------------------------------------------------------------------
# Stable Grade Up (⍋) & Grade Down (⍒)
# ---------------------------------------------------------------------------


def apply_grade(
    rhs: AplValue,
    *,
    descending: bool,
    axis_val: Optional[AplValue],
    env: Env,
) -> AplValue:
    """Stable grade up/down respecting Qct fuzz and Qio.

    For rank 1: returns permutation vector of indices along axis 0.
    For rank >= 2: grades along axis `axis_val` (default 0: rows of a matrix)
    lexicographically across the remaining coordinates.
    """
    if rhs.rank == 0:
        raise AplRankError("grade cannot operate on a scalar")

    ax = resolve_axis(axis_val, rhs.rank, 0, env)
    n = rhs.shape[ax]
    if n == 0:
        return AplValue.empty_num((0,))

    # Move graded axis to 0; each item i is slice moved[i].ravel()
    moved = np.moveaxis(rhs.arr, ax, 0)
    slices = [moved[i].ravel().tolist() for i in range(n)]
    ct = env.ct
    is_num = rhs.is_numeric

    def _cmp(i: int, j: int) -> int:
        si = slices[i]
        sj = slices[j]
        for a, b in zip(si, sj):
            c = fuzz_cmp(a, b, ct) if is_num else (-1 if a < b else (1 if a > b else 0))
            if c != 0:
                return -c if descending else c
        return 0  # Python's Timsort preserves original index order on 0 (stable!)

    order = sorted(range(n), key=functools.cmp_to_key(_cmp))
    arr = np.array([idx + env.io for idx in order], dtype=NUM_DTYPE)
    return AplValue.from_array_unchecked(arr)


# ---------------------------------------------------------------------------
# Decode / Base (⊥) and Encode / Representation (⊤)
# ---------------------------------------------------------------------------


def apply_base(lhs: AplValue, rhs: AplValue, env: Env) -> AplValue:
    """Dyadic `a ⊥ b` (decode / base value) matching aplette/source/mixed_dyadic/ex_base.c."""
    if not lhs.is_numeric or not rhs.is_numeric:
        raise AplDomainError("base - incorrect types")
    if lhs.rank > 1:
        raise AplRankError("base - cannot handle left-arg-rank > 1")

    # Determine contracting length
    if lhs.rank == 0 or lhs.size == 1:
        radix = float(lhs.arr.reshape(()))
        k = rhs.shape[0] if rhs.rank > 0 else 1
        radices = [radix] * k
    else:
        radices = lhs.arr.tolist()
        k = len(radices)
        if rhs.rank > 0 and rhs.shape[0] != k and rhs.shape[0] != 1:
            raise AplLengthError(
                f"base left length {k} does not match right first dimension {rhs.shape[0]}"
            )

    if k == 0:
        out_shape = rhs.shape[1:] if rhs.rank > 0 else ()
        return AplValue.from_array_unchecked(np.zeros(out_shape, dtype=NUM_DTYPE))

    # Build positional weights: w[k-1] = 1, w[i] = w[i+1] * radices[i+1]
    weights = [0.0] * k
    acc = 1.0
    for i in range(k - 1, -1, -1):
        weights[i] = acc
        acc *= radices[i]

    w_val = AplValue.vector_num(weights)
    return apply_inner_product("+", "×", w_val, rhs, env)


def apply_rep(lhs: AplValue, rhs: AplValue, env: Env) -> AplValue:
    """Dyadic `a ⊤ b` (encode / representation) matching aplette/source/mixed_dyadic/ex_rep.c."""
    if not lhs.is_numeric or not rhs.is_numeric:
        raise AplDomainError("encode - incorrect types")

    out_shape = lhs.shape + rhs.shape
    if lhs.size == 0 or rhs.size == 0:
        return AplValue.empty_num(out_shape)

    radices = lhs.arr.ravel().tolist()
    rem = rhs.arr.ravel().astype(NUM_DTYPE).copy()
    n_rad = len(radices)
    n_val = rem.size

    out = np.empty((n_rad, n_val), dtype=NUM_DTYPE)
    for i in range(n_rad - 1, -1, -1):
        r = radices[i]
        if r == 0.0:
            out[i] = rem
            rem = np.zeros_like(rem)
        else:
            q = np.floor(rem / r)
            digit = rem - q * r
            digit = np.where(digit == 0.0, 0.0, digit)
            out[i] = digit
            rem = q

    return AplValue.from_array_unchecked(out.reshape(out_shape))


# ---------------------------------------------------------------------------
# Roll (? n) and Deal (m ? n)
# ---------------------------------------------------------------------------


def apply_roll(rhs: AplValue, env: Env) -> AplValue:
    """Monadic `? n`: random integer(s) in io .. io + n - 1."""
    rhs.require_numeric()
    from ..fuzz import fuzz_to_int

    out = np.empty(rhs.size, dtype=NUM_DTYPE)
    for idx, x in enumerate(rhs.arr.ravel().tolist()):
        n = fuzz_to_int(x, env.ct)
        if n < 1:
            raise AplDomainError("roll argument must be positive integer")
        out[idx] = float(random.randint(env.io, env.io + n - 1))
    return AplValue.from_array_unchecked(out.reshape(rhs.shape))


def apply_deal(lhs: AplValue, rhs: AplValue, env: Env) -> AplValue:
    """Dyadic `m ? n`: m distinct random integers from io .. io + n - 1."""
    m = lhs.as_int_scalar(env.ct)
    n = rhs.as_int_scalar(env.ct)
    if m < 0 or n < 0 or m > n:
        raise AplDomainError(f"deal requires 0 <= m <= n, got {m} ? {n}")
    sample = random.sample(range(env.io, env.io + n), m)
    return AplValue.vector_num(sample)


# ---------------------------------------------------------------------------
# Domino (⌹): Matrix Inverse & Matrix Divide / Least Squares
# ---------------------------------------------------------------------------


def apply_domino_monadic(rhs: AplValue, env: Env) -> AplValue:
    """Monadic `⌹ m`: matrix inverse (or scalar reciprocal; Moore-Penrose pseudoinverse if tall)."""
    arr = rhs.require_numeric()
    if rhs.rank == 0:
        v = float(arr.item())
        if v == 0.0:
            raise AplDomainError("singular scalar in domino")
        return AplValue.scalar_num(1.0 / v)
    if rhs.rank > 2:
        raise AplRankError("domino right argument rank must be <= 2")

    mat = arr.reshape((-1, 1)) if rhs.rank == 1 else arr
    rows, cols = mat.shape
    if rows < cols:
        raise AplDomainError("domino requires rows >= cols")

    eye = np.eye(rows, dtype=NUM_DTYPE)
    res = _solve_linear(mat, eye)
    if rhs.rank == 1:
        res = res.reshape((rows,))
    return AplValue.from_array_unchecked(res)


def apply_domino_dyadic(lhs: AplValue, rhs: AplValue, env: Env) -> AplValue:
    """Dyadic `b ⌹ a`: solve a x = b (exact for square, least-squares for overdetermined)."""
    b_arr = lhs.require_numeric()
    a_arr = rhs.require_numeric()

    if rhs.rank > 2 or lhs.rank > 2:
        raise AplRankError("domino operands must have rank <= 2")

    if rhs.rank == 0:
        v = float(a_arr.item())
        if v == 0.0:
            raise AplDomainError("singular scalar in domino")
        res = (b_arr / v).astype(NUM_DTYPE)
        res = np.where(res == 0.0, 0.0, res)
        return AplValue.from_array_unchecked(np.array(res, dtype=NUM_DTYPE))

    mat = a_arr.reshape((-1, 1)) if rhs.rank == 1 else a_arr
    rows, cols = mat.shape
    if rows < cols:
        raise AplDomainError("domino requires rows >= cols")

    if lhs.rank == 0:
        b_mat = np.full((rows,), float(b_arr.item()), dtype=NUM_DTYPE)
    else:
        if b_arr.shape[0] != rows:
            raise AplLengthError(
                f"domino row count mismatch ({b_arr.shape[0]} vs {rows})"
            )
        b_mat = b_arr

    res = _solve_linear(mat, b_mat)
    if rhs.rank == 1 and lhs.rank <= 1:
        res = res.reshape(())
    return AplValue.from_array_unchecked(res)


def _solve_linear(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    rows, cols = a.shape
    try:
        if rows == cols:
            res = np.linalg.solve(a, b)
        else:
            res, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
            if rank < cols:
                raise AplDomainError("singular matrix in domino")
    except np.linalg.LinAlgError as exc:
        raise AplDomainError(f"singular matrix in domino: {exc}") from exc

    res = np.array(res, dtype=NUM_DTYPE)
    res = np.where(np.abs(res) < 1e-15, 0.0, res)
    res = np.where(res == 0.0, 0.0, res)
    return res
