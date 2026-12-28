# Copyright (C) 2026 Greg Johnson
# SPDX-License-Identifier: GPL-2.0-only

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
from ..fuzz import fuzz_cmp, fuzz_eq_array
from ..values import AplValue, CHAR_DTYPE, COMPLEX_DTYPE, NUM_DTYPE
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
        if rhs.is_char:
            return AplValue.empty_char(target_shape)
        if rhs.is_complex:
            return AplValue.empty_complex(target_shape)
        return AplValue.empty_num(target_shape)
    if rhs.size == 0:
        return AplValue.from_array_unchecked(
            np.full(target_shape, rhs.fill_element, dtype=rhs.arr.dtype)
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
    """Vectorized dyadic `v ⍳ a`: first index in vector `v` matching each element of `a`."""
    if lhs.rank != 1:
        raise AplRankError("dyadic iota left argument must be a vector")
    not_found = float(env.io + lhs.size)

    if rhs.size == 0:
        return AplValue.empty_num(rhs.shape)

    if lhs.is_char != rhs.is_char or lhs.size == 0:
        return AplValue.from_array_unchecked(
            np.full(rhs.shape, not_found, dtype=NUM_DTYPE)
        )

    flat_r = rhs.arr.ravel()

    if lhs.is_char:
        lookup: dict[str, float] = {}
        for idx, ch in enumerate(lhs.arr.tolist()):
            if ch not in lookup:
                lookup[ch] = float(env.io + idx)
        out = np.fromiter(
            (lookup.get(ch, not_found) for ch in flat_r.tolist()),
            dtype=NUM_DTYPE,
            count=flat_r.size,
        )
        return AplValue.from_array_unchecked(out.reshape(rhs.shape))

    ct = env.ct
    if lhs.is_complex or rhs.is_complex:
        # Vectorized pairwise complex tolerant matching
        lc = lhs.arr.astype(COMPLEX_DTYPE)
        rc = flat_r.astype(COMPLEX_DTYPE)
        eq_mat = fuzz_eq_array(rc[:, None], lc[None, :], ct).astype(bool)
        has_hit = eq_mat.any(axis=1)
        first_idx = eq_mat.argmax(axis=1)
        out = np.where(has_hit, first_idx + env.io, not_found).astype(NUM_DTYPE)
        return AplValue.from_array_unchecked(out.reshape(rhs.shape))

    lhs_arr = lhs.arr
    order = np.argsort(lhs_arr, kind="mergesort")
    sorted_lhs = lhs_arr[order]

    if ct == 0.0:
        pos = np.searchsorted(sorted_lhs, flat_r, side="left")
        in_bounds = pos < sorted_lhs.size
        matched = np.zeros(flat_r.shape, dtype=bool)
        matched[in_bounds] = sorted_lhs[pos[in_bounds]] == flat_r[in_bounds]
        # Because mergesort is stable, sorted_lhs[pos] already holds the minimum original index!
        out = np.full(flat_r.shape, not_found, dtype=NUM_DTYPE)
        out[matched] = (order[pos[matched]] + env.io).astype(NUM_DTYPE)
        return AplValue.from_array_unchecked(out.reshape(rhs.shape))

    # Tolerant vectorized range search: all y fuzz-equal to x lie in [lo, hi)
    # Using conservative bracket [x - tol_hi, x + tol_hi] with tol_hi = |x| * ct / (1 - ct)
    scale = ct / (1.0 - ct) if ct < 1.0 else ct
    abs_r = np.abs(flat_r)
    margin = abs_r * scale * 1.0001
    lo_idx = np.searchsorted(sorted_lhs, flat_r - margin, side="left")
    hi_idx = np.searchsorted(sorted_lhs, flat_r + margin, side="right")

    out = np.full(flat_r.shape, not_found, dtype=NUM_DTYPE)
    # Fast vectorized path for the common case of exactly 1 candidate in [lo, hi)
    single = (hi_idx - lo_idx) == 1
    if np.any(single):
        cand_pos = lo_idx[single]
        is_eq = fuzz_eq_array(flat_r[single], sorted_lhs[cand_pos], ct).astype(bool)
        s_indices = np.flatnonzero(single)
        hit_idx = s_indices[is_eq]
        out[hit_idx] = (order[cand_pos[is_eq]] + env.io).astype(NUM_DTYPE)

    # Multi-candidate indices (duplicates or fuzz-close entries in lhs)
    multi = np.flatnonzero((hi_idx - lo_idx) > 1)
    for j in multi.tolist():
        sl = sorted_lhs[lo_idx[j] : hi_idx[j]]
        eq_mask = fuzz_eq_array(sl, flat_r[j], ct).astype(bool)
        if np.any(eq_mask):
            orig = order[lo_idx[j] : hi_idx[j]][eq_mask]
            out[j] = float(int(orig.min()) + env.io)

    return AplValue.from_array_unchecked(out.reshape(rhs.shape))


# ---------------------------------------------------------------------------
# Membership (∈)
# ---------------------------------------------------------------------------


def apply_membership(lhs: AplValue, rhs: AplValue, env: Env) -> AplValue:
    """Vectorized dyadic `a ∈ b`: 1.0 where element of `a` occurs anywhere in `b`, else 0.0."""
    if lhs.size == 0:
        return AplValue.empty_num(lhs.shape)
    if lhs.is_char != rhs.is_char or rhs.size == 0:
        return AplValue.from_array_unchecked(np.zeros(lhs.shape, dtype=NUM_DTYPE))

    flat_l = lhs.arr.ravel()
    if lhs.is_char:
        hit = np.isin(flat_l, rhs.arr.ravel())
        return AplValue.from_array_unchecked(hit.astype(NUM_DTYPE).reshape(lhs.shape))

    ct = env.ct
    if lhs.is_complex or rhs.is_complex:
        lc = flat_l.astype(COMPLEX_DTYPE)
        rc = rhs.arr.ravel().astype(COMPLEX_DTYPE)
        hit = fuzz_eq_array(lc[:, None], rc[None, :], ct).astype(bool).any(axis=1)
        return AplValue.from_array_unchecked(hit.astype(NUM_DTYPE).reshape(lhs.shape))

    if ct == 0.0:
        hit = np.isin(flat_l, rhs.arr.ravel())
        return AplValue.from_array_unchecked(hit.astype(NUM_DTYPE).reshape(lhs.shape))

    # Vectorized sorted neighbor check: by monotonicity, if any y in s is fuzz-equal
    # to x, at least one of s[pos - 1] or s[pos] must be fuzz-equal to x.
    s = np.sort(rhs.arr.ravel())
    pos = np.searchsorted(s, flat_l, side="left")
    hit = np.zeros(flat_l.shape, dtype=bool)
    left_ok = pos > 0
    if np.any(left_ok):
        hit[left_ok] |= fuzz_eq_array(flat_l[left_ok], s[pos[left_ok] - 1], ct).astype(bool)
    right_ok = pos < s.size
    if np.any(right_ok):
        hit[right_ok] |= fuzz_eq_array(flat_l[right_ok], s[pos[right_ok]], ct).astype(bool)
    return AplValue.from_array_unchecked(hit.astype(NUM_DTYPE).reshape(lhs.shape))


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
    """Stable grade up/down respecting Qct fuzz and Qio (vectorized 1D C-speed fast path)."""
    if rhs.rank == 0:
        raise AplRankError("grade cannot operate on a scalar")

    ax = resolve_axis(axis_val, rhs.rank, 0, env)
    n = rhs.shape[ax]
    if n == 0:
        return AplValue.empty_num((0,))

    # Fast C-speed vectorized path for 1D arrays
    if rhs.rank == 1:
        if rhs.is_numeric:
            arr = rhs.require_real(env.ct)
            key = -arr if descending else arr
            order = np.argsort(key, kind="mergesort")
            ct = env.ct
            if ct > 0.0 and n > 1:
                sorted_vals = arr[order]
                adj_eq = fuzz_eq_array(sorted_vals[:-1], sorted_vals[1:], ct).astype(bool)
                if np.any(adj_eq):
                    # Restore original index order within each contiguous fuzz-equal run
                    run_start = 0
                    while run_start < n - 1:
                        if adj_eq[run_start]:
                            run_end = run_start + 1
                            while run_end < n - 1 and adj_eq[run_end]:
                                run_end += 1
                            order[run_start : run_end + 1].sort()
                            run_start = run_end + 1
                        else:
                            run_start += 1
            return AplValue.from_array_unchecked((order + env.io).astype(NUM_DTYPE))
        else:
            if not descending:
                order = np.argsort(arr, kind="mergesort")
            else:
                # Stable descending on U1 via negated codepoints
                codes = np.fromiter((ord(c) for c in arr.tolist()), dtype=np.int64, count=n)
                order = np.argsort(-codes, kind="mergesort")
            return AplValue.from_array_unchecked((order + env.io).astype(NUM_DTYPE))

    # General higher-rank lexicographic grade
    src_arr = rhs.require_real(env.ct) if rhs.is_numeric else rhs.arr
    moved = np.moveaxis(src_arr, ax, 0)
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
        return 0

    order_list = sorted(range(n), key=functools.cmp_to_key(_cmp))
    arr_out = np.array([idx + env.io for idx in order_list], dtype=NUM_DTYPE)
    return AplValue.from_array_unchecked(arr_out)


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
        radix = lhs.arr.reshape(()).item()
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
    is_cplx = lhs.is_complex or rhs.is_complex
    out_dtype = COMPLEX_DTYPE if is_cplx else NUM_DTYPE
    rem = rhs.arr.ravel().astype(out_dtype).copy()
    n_rad = len(radices)
    n_val = rem.size

    out = np.empty((n_rad, n_val), dtype=out_dtype)
    for i in range(n_rad - 1, -1, -1):
        r = radices[i]
        if r == 0:
            out[i] = rem
            rem = np.zeros_like(rem)
        else:
            if is_cplx:
                from ..fuzz import fuzz_complex_floor
                q = fuzz_complex_floor(rem / r, env.ct)
            else:
                q = np.floor(rem / r)
            digit = rem - q * r
            out[i] = digit
            rem = q

    return AplValue.from_numeric_array(out.reshape(out_shape))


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
    """Monadic `⌹ m`: matrix inverse (real & complex)."""
    arr = rhs.require_numeric()
    if rhs.rank == 0:
        v = arr.item()
        if v == 0:
            raise AplDomainError("singular scalar in domino")
        return AplValue.scalar_num(1.0 / v)
    if rhs.rank > 2:
        raise AplRankError("domino right argument rank must be <= 2")

    mat = arr.reshape((-1, 1)) if rhs.rank == 1 else arr
    rows, cols = mat.shape
    if rows < cols:
        raise AplDomainError("domino requires rows >= cols")

    eye = np.eye(rows, dtype=mat.dtype)
    res = _solve_linear(mat, eye)
    if rhs.rank == 1:
        res = res.reshape((rows,))
    return AplValue.from_numeric_array(res)


def apply_domino_dyadic(lhs: AplValue, rhs: AplValue, env: Env) -> AplValue:
    """Dyadic `b ⌹ a`: solve a x = b (exact square / least-squares overdetermined; real & complex)."""
    b_arr = lhs.require_numeric()
    a_arr = rhs.require_numeric()

    if rhs.rank > 2 or lhs.rank > 2:
        raise AplRankError("domino operands must have rank <= 2")

    if rhs.rank == 0:
        v = a_arr.item()
        if v == 0:
            raise AplDomainError("singular scalar in domino")
        return AplValue.from_numeric_array(np.array(b_arr / v, copy=True))

    mat = a_arr.reshape((-1, 1)) if rhs.rank == 1 else a_arr
    rows, cols = mat.shape
    if rows < cols:
        raise AplDomainError("domino requires rows >= cols")

    common_dtype = np.result_type(mat.dtype, b_arr.dtype)
    mat = mat.astype(common_dtype, copy=False)
    if lhs.rank == 0:
        b_mat = np.full((rows,), b_arr.item(), dtype=common_dtype)
    else:
        if b_arr.shape[0] != rows:
            raise AplLengthError(
                f"domino row count mismatch ({b_arr.shape[0]} vs {rows})"
            )
        b_mat = b_arr.astype(common_dtype, copy=False)

    res = _solve_linear(mat, b_mat)
    if rhs.rank == 1 and lhs.rank <= 1:
        res = res.reshape(())
    return AplValue.from_numeric_array(res)


def _solve_linear(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    rows, cols = a.shape
    common_dtype = np.result_type(a.dtype, b.dtype)
    try:
        if rows == cols:
            res = np.linalg.solve(a, b)
        else:
            res, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
            if rank < cols:
                raise AplDomainError("singular matrix in domino")
    except np.linalg.LinAlgError as exc:
        raise AplDomainError(f"singular matrix in domino: {exc}") from exc

    res = np.array(res, dtype=common_dtype)
    if np.iscomplexobj(res):
        re = np.where(np.abs(res.real) < 1e-15, 0.0, res.real)
        im = np.where(np.abs(res.imag) < 1e-15, 0.0, res.imag)
        return (re + 1j * im).astype(COMPLEX_DTYPE)
    res = np.where(np.abs(res) < 1e-15, 0.0, res)
    res = np.where(res == 0.0, 0.0, res)
    return res


# ---------------------------------------------------------------------------
# Modern Flat-Array APL Primitives: ≢, ≡, ⊢, ⊣, ⍸, ∪, ∩, ~ (dyadic), ⍷
# ---------------------------------------------------------------------------


def apply_tally(rhs: AplValue) -> AplValue:
    """Monadic `≢ x` (Tally): leading-axis length (1 for scalar, shape[0] otherwise)."""
    return AplValue.scalar_num(1 if rhs.rank == 0 else rhs.shape[0])


def apply_depth(rhs: AplValue) -> AplValue:
    """Monadic `≡ x` (Depth): 0 for flat scalar, 1 for flat array of rank >= 1."""
    return AplValue.scalar_num(0 if rhs.rank == 0 else 1)


def apply_match(lhs: AplValue, rhs: AplValue, env: Env) -> AplValue:
    """Dyadic `a ≡ b` (Match): scalar 1 iff shapes, types, and all elements match."""
    if lhs.shape != rhs.shape or lhs.is_char != rhs.is_char:
        return AplValue.scalar_num(0.0)
    if lhs.size == 0:
        return AplValue.scalar_num(1.0)
    if lhs.is_char:
        return AplValue.scalar_num(1.0 if bool(np.array_equal(lhs.arr, rhs.arr)) else 0.0)
    eq = fuzz_eq_array(lhs.arr, rhs.arr, env.ct).astype(bool)
    return AplValue.scalar_num(1.0 if bool(np.all(eq)) else 0.0)


def apply_not_match(lhs: AplValue, rhs: AplValue, env: Env) -> AplValue:
    """Dyadic `a ≢ b` (Not Match): 1 - (a ≡ b)."""
    matched = apply_match(lhs, rhs, env).arr.item()
    return AplValue.scalar_num(0.0 if matched == 1.0 else 1.0)


def apply_where(rhs: AplValue, env: Env) -> AplValue:
    """Monadic `⍸ x` (Where): indices of positive integer counts in `x`.

    - Rank 1 (vector): 1D vector of env.io-based indices (repeating index i count[i] times).
    - Rank >= 2 (flat-array representation): 2D (k, rank) coordinate matrix in env.io-origin.
    - Scalar: treated as 1-element count -> empty vector (0,) if 0, or repeated `io`.
    """
    counts = rhs.as_int_array(env.ct)
    if counts.size > 0 and np.any(counts < 0):
        raise AplDomainError("where argument must be non-negative integers")

    if rhs.rank == 0:
        c = int(counts.item())
        return AplValue.from_array_unchecked(np.full((c,), float(env.io), dtype=NUM_DTYPE))

    if rhs.rank == 1:
        idx = np.arange(rhs.shape[0], dtype=NUM_DTYPE) + float(env.io)
        res = np.repeat(idx, counts)
        return AplValue.from_array_unchecked(res)

    # Rank >= 2: flat (k, rank) coordinate matrix matching np.argwhere + env.io
    nz_coords = np.argwhere(counts > 0)
    if nz_coords.size == 0:
        return AplValue.empty_num((0, rhs.rank))
    nz_counts = counts[tuple(nz_coords.T)]
    repeated = np.repeat(nz_coords, nz_counts, axis=0)
    return AplValue.from_array_unchecked((repeated + env.io).astype(NUM_DTYPE))


def apply_interval_index(lhs: AplValue, rhs: AplValue, env: Env) -> AplValue:
    """Dyadic `bins ⍸ x` (Interval Index): vectorized np.searchsorted with Lio & Lct."""
    if lhs.rank != 1:
        raise AplRankError("interval index left argument must be a sorted vector")
    if lhs.is_char != rhs.is_char:
        raise AplDomainError("interval index operands must have the same type")
    if rhs.size == 0:
        return AplValue.empty_num(rhs.shape)

    if lhs.is_char:
        bins = lhs.arr
        vals = rhs.arr.ravel()
        pos = np.searchsorted(bins, vals, side="right") + (env.io - 1)
        return AplValue.from_array_unchecked(pos.astype(NUM_DTYPE).reshape(rhs.shape))

    bins = lhs.require_real(env.ct)
    vals = rhs.require_real(env.ct).ravel()
    pos = np.searchsorted(bins, vals, side="right")
    ct = env.ct
    if ct > 0.0 and bins.size > 0:
        in_b = pos < bins.size
        if np.any(in_b):
            near_next = fuzz_eq_array(vals[in_b], bins[pos[in_b]], ct).astype(bool)
            pos_idx = np.flatnonzero(in_b)[near_next]
            pos[pos_idx] += 1
    out = (pos + (env.io - 1)).astype(NUM_DTYPE).reshape(rhs.shape)
    return AplValue.from_array_unchecked(out)


def _unique_1d_indices(arr: np.ndarray, is_char: bool, ct: float) -> np.ndarray:
    """Return first-appearance indices of unique elements in a 1D array."""
    n = arr.size
    if n <= 1:
        return np.arange(n, dtype=np.intp)
    if is_char or ct == 0.0:
        _, first_idx = np.unique(arr, return_index=True)
        first_idx.sort()
        return first_idx

    # Numeric with ct > 0: check real or complex
    if np.iscomplexobj(arr):
        keep: List[int] = []
        for idx in range(n):
            if not keep or not np.any(fuzz_eq_array(arr[idx], arr[keep], ct).astype(bool)):
                keep.append(idx)
        return np.array(keep, dtype=np.intp)

    # Real float64 with ct > 0: sort once to cluster fuzz-equal values cleanly
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    adj_eq = fuzz_eq_array(sorted_vals[:-1], sorted_vals[1:], ct).astype(bool)
    if not np.any(adj_eq):
        # All distinct!
        return np.arange(n, dtype=np.intp)
    # Representative of each fuzz-equal cluster is the element with minimum original index
    reps: List[int] = []
    start = 0
    while start < n:
        end = start
        while end < n - 1 and adj_eq[end]:
            end += 1
        reps.append(int(order[start : end + 1].min()))
        start = end + 1
    reps.sort()
    return np.array(reps, dtype=np.intp)


def apply_unique(rhs: AplValue, env: Env) -> AplValue:
    """Monadic `∪ x` (Unique): unique major cells in first-appearance order."""
    if rhs.rank == 0:
        return AplValue.from_array_unchecked(rhs.arr.reshape((1,)).copy())
    if rhs.shape[0] == 0:
        return rhs

    if rhs.rank == 1:
        idx = _unique_1d_indices(rhs.arr, rhs.is_char, env.ct)
        return AplValue.from_array_unchecked(rhs.arr[idx].copy())

    # Rank >= 2: deduplicate major cells (axis 0)
    n = rhs.shape[0]
    flat_rows = rhs.arr.reshape((n, -1))
    if rhs.is_char or env.ct == 0.0:
        _, first_idx = np.unique(flat_rows, axis=0, return_index=True)
        first_idx.sort()
        return AplValue.from_array_unchecked(rhs.arr[first_idx].copy())

    keep: List[int] = []
    for i in range(n):
        row = flat_rows[i]
        dup = False
        for k in keep:
            if np.all(fuzz_eq_array(row, flat_rows[k], env.ct).astype(bool)):
                dup = True
                break
        if not dup:
            keep.append(i)
    return AplValue.from_array_unchecked(rhs.arr[keep].copy())


def apply_union(lhs: AplValue, rhs: AplValue, env: Env) -> AplValue:
    """Dyadic `a ∪ b` (Union): elements of `a` followed by unique elements of `b` not in `a`."""
    if lhs.rank > 1 or rhs.rank > 1:
        raise AplRankError("union requires scalar or vector operands")
    if lhs.is_char != rhs.is_char:
        raise AplDomainError("cannot form union of character and numeric arrays")

    a_vec = AplValue.from_array_unchecked(lhs.arr.reshape((-1,)).copy())
    b_vec = AplValue.from_array_unchecked(rhs.arr.reshape((-1,)).copy())
    b_uniq = apply_unique(b_vec, env)
    in_a = apply_membership(b_uniq, a_vec, env).arr.astype(bool)
    extra = b_uniq.arr[~in_a]
    dtype = a_vec.arr.dtype if a_vec.is_char else np.result_type(a_vec.arr.dtype, extra.dtype)
    res = np.concatenate((a_vec.arr.astype(dtype, copy=False), extra.astype(dtype, copy=False)))
    return AplValue.from_array_unchecked(res) if a_vec.is_char else AplValue.from_numeric_array(res)


def apply_intersection(lhs: AplValue, rhs: AplValue, env: Env) -> AplValue:
    """Dyadic `a ∩ b` (Intersection): elements of `a` that occur in `b`."""
    if lhs.rank > 1 or rhs.rank > 1:
        raise AplRankError("intersection requires scalar or vector operands")
    a_vec = AplValue.from_array_unchecked(lhs.arr.reshape((-1,)).copy())
    mask = apply_membership(a_vec, rhs, env).arr.astype(bool)
    return AplValue.from_array_unchecked(a_vec.arr[mask].copy())


def apply_without(lhs: AplValue, rhs: AplValue, env: Env) -> AplValue:
    """Dyadic `a ~ b` (Without / Set Difference): elements of `a` not in `b`."""
    if lhs.rank > 1:
        raise AplRankError("without left argument must be scalar or vector")
    a_vec = AplValue.from_array_unchecked(lhs.arr.reshape((-1,)).copy())
    mask = ~apply_membership(a_vec, rhs, env).arr.astype(bool)
    return AplValue.from_array_unchecked(a_vec.arr[mask].copy())


def apply_find(lhs: AplValue, rhs: AplValue, env: Env) -> AplValue:
    """Dyadic `needle ⍷ haystack` (Find): vectorized sliding-window subarray match."""
    if rhs.size == 0:
        return AplValue.empty_num(rhs.shape)
    if lhs.is_char != rhs.is_char:
        return AplValue.from_array_unchecked(np.zeros(rhs.shape, dtype=NUM_DTYPE))
    if lhs.rank > rhs.rank:
        return AplValue.from_array_unchecked(np.zeros(rhs.shape, dtype=NUM_DTYPE))

    # Left-pad needle shape with leading 1s to match haystack rank
    pad_dims = rhs.rank - lhs.rank
    needle = lhs.arr.reshape((1,) * pad_dims + lhs.shape)
    hay = rhs.arr

    if any(n_d > h_d for n_d, h_d in zip(needle.shape, hay.shape)):
        return AplValue.from_array_unchecked(np.zeros(rhs.shape, dtype=NUM_DTYPE))
    if needle.size == 0:
        return AplValue.from_array_unchecked(np.ones(rhs.shape, dtype=NUM_DTYPE))

    windows = np.lib.stride_tricks.sliding_window_view(hay, needle.shape)
    win_axes = tuple(range(hay.ndim, windows.ndim))
    if lhs.is_char:
        matches = np.all(windows == needle, axis=win_axes)
    else:
        matches = np.all(fuzz_eq_array(windows, needle, env.ct).astype(bool), axis=win_axes)

    out = np.zeros(rhs.shape, dtype=NUM_DTYPE)
    out[tuple(slice(0, s) for s in matches.shape)] = matches.astype(NUM_DTYPE)
    return AplValue.from_array_unchecked(out)
