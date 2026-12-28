# Copyright (C) 2026 Greg Johnson
# SPDX-License-Identifier: GPL-2.0-only

"""APL primitive operators: reduce, scan, compress/replicate, expand, inner/outer product.

All axis specifications respect `env.io` (Lio = 0 or 1).
Operators apply to primitive scalar dyadic functions only (matching aplette).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..env import Env
from ..errors import (
    AplDomainError,
    AplIndexError,
    AplLengthError,
    AplRankError,
    AplSyntaxError,
)
from ..values import AplValue, NUM_DTYPE
from .scalar import SCALAR_DYADIC_OPS, apply_scalar_dyadic

# Identity elements for reduction on length-0 axes (matching ISO APL / aplette)
REDUCE_IDENTITY: dict[str, float] = {
    "+": 0.0,
    "-": 0.0,
    "×": 1.0,
    "÷": 1.0,
    "*": 1.0,
    "|": 0.0,
    "⌊": float(np.finfo(np.float64).max),
    "⌈": -float(np.finfo(np.float64).max),
    "∧": 1.0,
    "∨": 0.0,
    "=": 1.0,
    "≠": 0.0,
    "<": 0.0,
    "≤": 1.0,
    ">": 0.0,
    "≥": 1.0,
    "!": 1.0,
}


def resolve_axis(axis_val: Optional[AplValue], rank: int, default_axis: int, env: Env) -> int:
    """Resolve an optional axis specification [k] (respecting env.io) into 0-based axis."""
    if axis_val is None:
        if rank == 0:
            return 0
        return default_axis % rank
    k = axis_val.as_int_scalar(env.ct)
    idx = k - env.io
    if rank == 0:
        if idx != 0:
            raise AplIndexError(f"axis {k} out of range for scalar")
        return 0
    if idx < 0 or idx >= rank:
        raise AplIndexError(f"axis {k} out of range for rank {rank} (Lio={env.io})")
    return idx


_NP_REDUCE_UFUNC = {
    "+": np.add,
    "×": np.multiply,
    "⌊": np.minimum,
    "⌈": np.maximum,
}


def _clean_zero(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=NUM_DTYPE)
    if arr.size == 0:
        return arr
    return np.where(arr == 0.0, 0.0, arr)


def apply_reduce(
    op: str, rhs: AplValue, *, axis_val: Optional[AplValue], default_axis: int, env: Env
) -> AplValue:
    """Right-to-left reduction f/ (or f⌿, or f/[k]) with vectorized NumPy fast paths."""
    if op not in SCALAR_DYADIC_OPS:
        raise AplSyntaxError(f"reduction requires scalar dyadic primitive, got {op!r}")
    if rhs.rank == 0:
        if axis_val is not None:
            resolve_axis(axis_val, 0, 0, env)
        if op not in ("=", "≠"):
            rhs.require_numeric()
        return rhs

    axis = resolve_axis(axis_val, rhs.rank, default_axis, env)
    n = rhs.shape[axis]
    out_shape = rhs.shape[:axis] + rhs.shape[axis + 1 :]

    if n == 0:
        if op not in REDUCE_IDENTITY:
            raise AplDomainError(f"no identity element for {op}/ on empty array")
        arr = np.full(out_shape, REDUCE_IDENTITY[op], dtype=NUM_DTYPE)
        return AplValue.from_array_unchecked(arr)

    if n == 1:
        arr = np.squeeze(rhs.arr, axis=axis).copy()
        return AplValue.from_array_unchecked(arr)

    # Vectorized C-speed NumPy fast paths for numeric associative/alternating ops
    if rhs.is_numeric:
        if op in ("+", "×") or (rhs.is_real and op in _NP_REDUCE_UFUNC):
            res = _NP_REDUCE_UFUNC[op].reduce(rhs.arr, axis=axis)
            return AplValue.from_numeric_array(np.array(res, copy=True))
        if op == "-":
            # Right-to-left alternating sum: a[0] - a[1] + a[2] - ...
            signs = np.ones(n, dtype=NUM_DTYPE)
            signs[1::2] = -1.0
            sign_shape = (1,) * axis + (n,) + (1,) * (rhs.rank - axis - 1)
            res = np.sum(rhs.arr * signs.reshape(sign_shape), axis=axis)
            return AplValue.from_numeric_array(np.array(res, copy=True))
        if op in ("∧", "∨") and rhs.is_real:
            # Fast boolean path if all elements are 0/1; numeric GCD/LCM falls through
            try:
                b = rhs.as_bool_array(env.ct)
                res = (np.logical_and if op == "∧" else np.logical_or).reduce(b, axis=axis)
                return AplValue.from_array_unchecked(np.array(res, dtype=NUM_DTYPE))
            except AplDomainError:
                pass

    # General exact APL right-to-left fold
    acc = AplValue.from_array_unchecked(np.take(rhs.arr, n - 1, axis=axis).copy())
    for k in range(n - 2, -1, -1):
        elem = AplValue.from_array_unchecked(np.take(rhs.arr, k, axis=axis).copy())
        acc = apply_scalar_dyadic(op, elem, acc, env)
    return acc


def apply_scan(
    op: str, rhs: AplValue, *, axis_val: Optional[AplValue], default_axis: int, env: Env
) -> AplValue:
    """Prefix scan f\\ (or f⍀, or f\\[k]) with O(N) vectorized NumPy fast paths."""
    if op not in SCALAR_DYADIC_OPS:
        raise AplSyntaxError(f"scan requires scalar dyadic primitive, got {op!r}")
    if rhs.rank == 0:
        if axis_val is not None:
            resolve_axis(axis_val, 0, 0, env)
        if op not in ("=", "≠"):
            rhs.require_numeric()
        return rhs

    axis = resolve_axis(axis_val, rhs.rank, default_axis, env)
    n = rhs.shape[axis]
    if n == 0:
        return AplValue.empty_num(rhs.shape)

    # O(N) C-speed NumPy accumulate fast paths for numeric associative/alternating ops
    if rhs.is_numeric:
        if op in ("+", "×") or (rhs.is_real and op in _NP_REDUCE_UFUNC):
            res = _NP_REDUCE_UFUNC[op].accumulate(rhs.arr, axis=axis)
            return AplValue.from_numeric_array(np.array(res, copy=True))
        if op == "-":
            # (-\ x)[k] == sum_{j=0..k} (-1)^j * x[j]
            signs = np.ones(n, dtype=NUM_DTYPE)
            signs[1::2] = -1.0
            sign_shape = (1,) * axis + (n,) + (1,) * (rhs.rank - axis - 1)
            res = np.cumsum(rhs.arr * signs.reshape(sign_shape), axis=axis)
            return AplValue.from_numeric_array(np.array(res, copy=True))
        if op in ("∧", "∨") and rhs.is_real:
            try:
                b = rhs.as_bool_array(env.ct)
                res = (np.logical_and if op == "∧" else np.logical_or).accumulate(b, axis=axis)
                return AplValue.from_array_unchecked(np.array(res, dtype=NUM_DTYPE))
            except AplDomainError:
                pass

    # General exact APL prefix reduction for non-associative ops
    moved = np.moveaxis(rhs.arr, axis, 0)
    results = np.empty(moved.shape, dtype=NUM_DTYPE)
    for k in range(n):
        prefix = AplValue.from_array_unchecked(moved[: k + 1].copy())
        reduced = apply_reduce(op, prefix, axis_val=None, default_axis=0, env=env)
        results[k] = reduced.arr

    final = np.moveaxis(results, 0, axis).copy()
    return AplValue.from_array_unchecked(final)


def apply_compress(
    lhs: AplValue,
    rhs: AplValue,
    *,
    axis_val: Optional[AplValue],
    default_axis: int,
    env: Env,
) -> AplValue:
    """Compress / replicate: v / a (or v ⌿ a, or v /[k] a)."""
    counts = lhs.as_int_vector(env.ct)
    if any(c < 0 for c in counts):
        raise AplDomainError("compress/replicate counts must be non-negative")

    # Scalar rhs promotes to rank-1 matching len(counts)
    if rhs.rank == 0:
        if axis_val is not None:
            resolve_axis(axis_val, 0, 0, env)
        total = sum(counts)
        arr = np.full((total,), rhs.arr.item(), dtype=rhs.arr.dtype)
        return AplValue.from_array_unchecked(arr)

    axis = resolve_axis(axis_val, rhs.rank, default_axis, env)
    dim = rhs.shape[axis]

    if len(counts) == 1:
        counts = counts * dim
    elif len(counts) != dim:
        raise AplLengthError(
            f"compress left length {len(counts)} does not match axis length {dim}"
        )

    rep_counts = np.array(counts, dtype=np.intp)
    res = np.repeat(rhs.arr, rep_counts, axis=axis)
    return AplValue.from_array_unchecked(res.copy())


def apply_expand(
    lhs: AplValue,
    rhs: AplValue,
    *,
    axis_val: Optional[AplValue],
    default_axis: int,
    env: Env,
) -> AplValue:
    """Expand: v \\ a (or v ⍀ a, or v \\[k] a).

    Zero entries in boolean/non-negative vector `v` insert fill elements
    (0.0 for numeric, ' ' for char); positive entries take successive slices
    from `a` along `axis`.
    """
    counts = lhs.as_int_vector(env.ct)
    if any(c < 0 for c in counts):
        raise AplDomainError("expand mask must be non-negative")

    if rhs.rank == 0:
        if axis_val is not None:
            resolve_axis(axis_val, 0, 0, env)
        rhs_arr = rhs.arr.reshape((1,))
        axis = 0
        # Scalar rhs expands into every 1-position
        out_len = sum(c if c > 0 else 1 for c in counts)
        out = np.full((out_len,), rhs.fill_element, dtype=rhs.arr.dtype)
        pos = 0
        for c in counts:
            if c == 0:
                pos += 1
            else:
                out[pos : pos + c] = rhs_arr[0]
                pos += c
        return AplValue.from_array_unchecked(out)

    axis = resolve_axis(axis_val, rhs.rank, default_axis, env)
    dim = rhs.shape[axis]
    n_pos = sum(1 for c in counts if c > 0)

    if n_pos != dim:
        raise AplLengthError(
            f"expand non-zero count {n_pos} does not match axis length {dim}"
        )

    out_dim = sum(c if c > 0 else 1 for c in counts)
    out_shape = rhs.shape[:axis] + (out_dim,) + rhs.shape[axis + 1 :]
    out = np.full(out_shape, rhs.fill_element, dtype=rhs.arr.dtype)

    moved_in = np.moveaxis(rhs.arr, axis, 0)
    moved_out = np.moveaxis(out, axis, 0)

    src_idx = 0
    dst_idx = 0
    for c in counts:
        if c == 0:
            dst_idx += 1
        else:
            for _ in range(c):
                moved_out[dst_idx] = moved_in[src_idx]
                dst_idx += 1
            src_idx += 1

    return AplValue.from_array_unchecked(out)


def apply_outer_product(op: str, lhs: AplValue, rhs: AplValue, env: Env) -> AplValue:
    """Outer product: a ∘.f b (shape is a.shape + b.shape)."""
    if op not in SCALAR_DYADIC_OPS:
        raise AplSyntaxError(f"outer product requires scalar dyadic primitive, got {op!r}")

    out_shape = lhs.shape + rhs.shape
    a_exp = lhs.arr.reshape(lhs.shape + (1,) * rhs.rank)
    b_exp = rhs.arr.reshape((1,) * lhs.rank + rhs.shape)
    a_bc = np.broadcast_to(a_exp, out_shape)
    b_bc = np.broadcast_to(b_exp, out_shape)

    a_val = AplValue.from_array_unchecked(a_bc.copy())
    b_val = AplValue.from_array_unchecked(b_bc.copy())
    return apply_scalar_dyadic(op, a_val, b_val, env)


def apply_inner_product(
    f_op: str, g_op: str, lhs: AplValue, rhs: AplValue, env: Env
) -> AplValue:
    """Inner product: a f.g b (contracts last axis of a with first axis of b)."""
    if f_op not in SCALAR_DYADIC_OPS or g_op not in SCALAR_DYADIC_OPS:
        raise AplSyntaxError(
            f"inner product requires scalar dyadic primitives, got {f_op!r}.{g_op!r}"
        )

    # Scalar extension: a scalar extends to match the contracting dimension of the other arg
    if lhs.rank == 0 and rhs.rank == 0:
        g_res = apply_scalar_dyadic(g_op, lhs, rhs, env)
        return g_res

    if lhs.rank == 0:
        k = rhs.shape[0]
        a_arr = np.full((k,), lhs.arr.item(), dtype=lhs.arr.dtype)
        b_arr = rhs.arr
    elif rhs.rank == 0:
        k = lhs.shape[-1]
        a_arr = lhs.arr
        b_arr = np.full((k,), rhs.arr.item(), dtype=rhs.arr.dtype)
    else:
        k_l = lhs.shape[-1]
        k_r = rhs.shape[0]
        if k_l == 1 and k_r != 1:
            a_arr = np.repeat(lhs.arr, k_r, axis=-1)
            b_arr = rhs.arr
            k = k_r
        elif k_r == 1 and k_l != 1:
            a_arr = lhs.arr
            b_arr = np.repeat(rhs.arr, k_l, axis=0)
            k = k_l
        elif k_l != k_r:
            raise AplLengthError(
                f"inner product contracting dimensions do not match ({k_l} vs {k_r})"
            )
        else:
            a_arr = lhs.arr
            b_arr = rhs.arr
            k = k_l

    lead_shape = a_arr.shape[:-1]
    trail_shape = b_arr.shape[1:]
    out_shape = lead_shape + trail_shape

    if k == 0:
        if f_op not in REDUCE_IDENTITY:
            raise AplDomainError(f"no identity element for {f_op}.{g_op} on length-0 axis")
        return AplValue.from_array_unchecked(
            np.full(out_shape, REDUCE_IDENTITY[f_op], dtype=NUM_DTYPE)
        )

    # Fast path for standard numeric matrix/vector multiply `+.×` (real & complex)
    if (
        f_op == "+"
        and g_op == "×"
        and lhs.is_numeric
        and rhs.is_numeric
        and a_arr.size > 0
        and b_arr.size > 0
    ):
        res = np.tensordot(a_arr, b_arr, axes=([-1], [0]))
        return AplValue.from_numeric_array(np.array(res, copy=True))

    # General exact APL path: fold right-to-left over k = k-1 .. 0
    a_exp = a_arr.reshape(lead_shape + (k,) + (1,) * len(trail_shape))
    b_exp = b_arr.reshape((1,) * len(lead_shape) + (k,) + trail_shape)

    def _slice_g(idx: int) -> AplValue:
        al = np.broadcast_to(np.take(a_exp, idx, axis=len(lead_shape)), out_shape)
        br = np.broadcast_to(np.take(b_exp, idx, axis=len(lead_shape)), out_shape)
        return apply_scalar_dyadic(
            g_op,
            AplValue.from_array_unchecked(al.copy()),
            AplValue.from_array_unchecked(br.copy()),
            env,
        )

    acc = _slice_g(k - 1)
    for idx in range(k - 2, -1, -1):
        acc = apply_scalar_dyadic(f_op, _slice_g(idx), acc, env)
    return acc
