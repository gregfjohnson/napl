# Copyright (C) 2026 Greg Johnson
# SPDX-License-Identifier: GPL-2.0-only

"""Structural APL primitives: ravel, catenate/laminate, take, drop, reverse/rotate, transpose."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ..env import Env
from ..errors import (
    AplDomainError,
    AplIndexError,
    AplLengthError,
    AplRankError,
)
from ..fuzz import fuzz_is_int
from ..values import AplValue
from .operators import resolve_axis


def apply_ravel(rhs: AplValue) -> AplValue:
    """Monadic `,`: flatten any array (including scalar) to a 1D vector."""
    return AplValue.from_array_unchecked(rhs.arr.reshape((-1,)).copy())


def apply_table(rhs: AplValue) -> AplValue:
    """Monadic `⍪` (Table): reshape any array into a 2D matrix.

    - Scalar () -> (1, 1)
    - Vector (n,) -> (n, 1)
    - Rank >= 2 (d0, d1, ...) -> (d0, prod(d1, ...))
    """
    if rhs.rank == 0:
        arr = rhs.arr.reshape((1, 1)).copy()
    elif rhs.rank == 1:
        arr = rhs.arr.reshape((rhs.shape[0], 1)).copy()
    else:
        rows = rhs.shape[0]
        cols = math.prod(rhs.shape[1:])
        arr = rhs.arr.reshape((rows, cols)).copy()
    return AplValue.from_array_unchecked(arr)


def apply_catenate_first(
    lhs: AplValue,
    rhs: AplValue,
    *,
    axis_val: Optional[AplValue],
    env: Env,
) -> AplValue:
    """Dyadic `⍪` (Catenate-First): catenate along first axis (or `[k]` if specified)."""
    if axis_val is not None:
        return apply_catenate_laminate(lhs, rhs, axis_val=axis_val, env=env)
    first_axis = AplValue.scalar_num(env.io)
    return apply_catenate_laminate(lhs, rhs, axis_val=first_axis, env=env)


def apply_catenate_laminate(
    lhs: AplValue,
    rhs: AplValue,
    *,
    axis_val: Optional[AplValue],
    env: Env,
) -> AplValue:
    """Dyadic `,` and `,[k]`: catenate (integer k) or laminate (fractional k)."""
    if lhs.is_char != rhs.is_char:
        raise AplDomainError("cannot catenate character and numeric arrays")

    dtype = lhs.arr.dtype if lhs.is_char else np.result_type(lhs.arr.dtype, rhs.arr.dtype)

    # Determine whether this is laminate (non-integer axis) or catenate
    if axis_val is not None:
        k_float = axis_val.as_scalar_num()
        if not fuzz_is_int(k_float, env.ct):
            return _apply_laminate(lhs, rhs, k_float, env)
        k_int = int(round(k_float))
    else:
        k_int = None

    # Both scalars -> length-2 vector
    if lhs.rank == 0 and rhs.rank == 0:
        if k_int is not None and (k_int - env.io) != 0:
            raise AplIndexError(f"axis {k_int} out of range for scalar catenation")
        arr = np.array([lhs.arr.item(), rhs.arr.item()], dtype=dtype)
        return AplValue.from_array_unchecked(arr)

    max_rank = max(lhs.rank, rhs.rank)
    if k_int is None:
        ax = max_rank - 1
    else:
        ax = k_int - env.io
        if ax < 0 or ax >= max_rank:
            raise AplIndexError(f"axis {k_int} out of range for rank {max_rank} (Lio={env.io})")

    a_arr = lhs.arr
    b_arr = rhs.arr

    if lhs.rank == 0:
        target = list(rhs.shape)
        target[ax] = 1
        a_arr = np.full(tuple(target), lhs.arr.item(), dtype=dtype)
    elif rhs.rank == 0:
        target = list(lhs.shape)
        target[ax] = 1
        b_arr = np.full(tuple(target), rhs.arr.item(), dtype=dtype)
    elif lhs.rank == rhs.rank - 1:
        a_arr = np.expand_dims(a_arr, axis=ax)
    elif rhs.rank == lhs.rank - 1:
        b_arr = np.expand_dims(b_arr, axis=ax)
    elif lhs.rank != rhs.rank:
        raise AplRankError("catenate ranks differ by more than 1")

    for dim_i in range(max_rank):
        if dim_i != ax and a_arr.shape[dim_i] != b_arr.shape[dim_i]:
            raise AplLengthError("sizes do not match")

    res = np.concatenate((a_arr.astype(dtype, copy=False), b_arr.astype(dtype, copy=False)), axis=ax)
    return AplValue.from_array_unchecked(res) if lhs.is_char else AplValue.from_numeric_array(res)


def _apply_laminate(
    lhs: AplValue, rhs: AplValue, k_float: float, env: Env
) -> AplValue:
    """Laminate `lhs ,[k] rhs` along fractional axis `k`."""
    dtype = lhs.arr.dtype if lhs.is_char else np.result_type(lhs.arr.dtype, rhs.arr.dtype)
    max_rank = max(lhs.rank, rhs.rank)

    # Valid fractional k satisfies (io - 1) < k < (io + max_rank)
    rel = k_float - env.io
    if rel <= -1.0 or rel >= float(max_rank):
        raise AplIndexError(f"laminate axis {k_float} out of range (Lio={env.io})")

    insert_pos = int(math.ceil(rel))
    if insert_pos < 0 or insert_pos > max_rank:
        raise AplIndexError(f"laminate axis {k_float} out of range")

    if lhs.rank == 0 and rhs.rank == 0:
        arr = np.array([lhs.arr.item(), rhs.arr.item()], dtype=dtype)
        return AplValue.from_array_unchecked(arr)

    a_arr = lhs.arr
    b_arr = rhs.arr
    if lhs.rank == 0:
        a_arr = np.full(rhs.shape, lhs.arr.item(), dtype=dtype)
    elif rhs.rank == 0:
        b_arr = np.full(lhs.shape, rhs.arr.item(), dtype=dtype)
    elif lhs.rank != rhs.rank:
        raise AplRankError("laminate operand ranks do not match")
    elif lhs.shape != rhs.shape:
        raise AplLengthError("laminate operand shapes do not match")

    res = np.stack((a_arr.astype(dtype, copy=False), b_arr.astype(dtype, copy=False)), axis=insert_pos)
    return AplValue.from_array_unchecked(res) if lhs.is_char else AplValue.from_numeric_array(res)


def apply_take(lhs: AplValue, rhs: AplValue, env: Env) -> AplValue:
    """Dyadic `↑` (Y): take elements along each axis, padding with fill if needed."""
    counts = lhs.as_int_vector(env.ct)
    if rhs.rank == 0:
        src = rhs.arr.reshape((1,) * len(counts))
    else:
        if len(counts) != rhs.rank:
            raise AplLengthError(
                f"take left length {len(counts)} does not match right rank {rhs.rank}"
            )
        src = rhs.arr

    out_shape = tuple(abs(c) for c in counts)
    out = np.full(out_shape, rhs.fill_element, dtype=rhs.arr.dtype)

    if out.size == 0 or src.size == 0:
        return AplValue.from_array_unchecked(out)

    src_slices = []
    dst_slices = []
    for c, dim in zip(counts, src.shape):
        if c >= 0:
            take_n = min(c, dim)
            src_slices.append(slice(0, take_n))
            dst_slices.append(slice(0, take_n))
        else:
            m = -c
            take_n = min(m, dim)
            src_slices.append(slice(dim - take_n, dim))
            dst_slices.append(slice(m - take_n, m))

    out[tuple(dst_slices)] = src[tuple(src_slices)]
    return AplValue.from_array_unchecked(out)


def apply_drop(lhs: AplValue, rhs: AplValue, env: Env) -> AplValue:
    """Dyadic `↓` (U): drop elements from start (positive) or end (negative) of each axis."""
    counts = lhs.as_int_vector(env.ct)
    if rhs.rank == 0:
        src = rhs.arr.reshape((1,) * len(counts))
    else:
        if len(counts) != rhs.rank:
            raise AplLengthError(
                f"drop left length {len(counts)} does not match right rank {rhs.rank}"
            )
        src = rhs.arr

    slices = []
    for c, dim in zip(counts, src.shape):
        if c >= 0:
            slices.append(slice(min(c, dim), dim))
        else:
            slices.append(slice(0, max(0, dim + c)))

    res = src[tuple(slices)].copy()
    return AplValue.from_array_unchecked(res)


def apply_reverse(
    rhs: AplValue,
    *,
    axis_val: Optional[AplValue],
    default_axis: int,
    env: Env,
) -> AplValue:
    """Monadic `⌽` (O@|) or `⊖` (O@-): reverse along axis."""
    if rhs.rank == 0:
        if axis_val is not None:
            resolve_axis(axis_val, 0, 0, env)
        return rhs
    ax = resolve_axis(axis_val, rhs.rank, default_axis, env)
    return AplValue.from_array_unchecked(np.flip(rhs.arr, axis=ax).copy())


def apply_rotate(
    lhs: AplValue,
    rhs: AplValue,
    *,
    axis_val: Optional[AplValue],
    default_axis: int,
    env: Env,
) -> AplValue:
    """Dyadic `⌽` (O@|) or `⊖` (O@-): cyclic rotation along axis.

    Positive shift moves elements toward lower indices (left shift).
    """
    lhs.require_numeric()
    if rhs.rank == 0:
        lhs.as_int_scalar(env.ct)
        if axis_val is not None:
            resolve_axis(axis_val, 0, 0, env)
        return rhs

    ax = resolve_axis(axis_val, rhs.rank, default_axis, env)
    dim = rhs.shape[ax]
    expected_shape = rhs.shape[:ax] + rhs.shape[ax + 1 :]

    if dim == 0:
        # Still validate lhs shape
        if lhs.size != 1 and lhs.shape != expected_shape:
            raise AplLengthError("rotate shift shape does not match non-rotated axes")
        return rhs

    if lhs.rank == 0 or (lhs.rank == 1 and lhs.size == 1 and expected_shape != (1,)):
        shift = lhs.as_int_scalar(env.ct)
        res = np.roll(rhs.arr, -shift, axis=ax).copy()
        return AplValue.from_array_unchecked(res)

    if lhs.rank != len(expected_shape):
        raise AplRankError("rotate shift rank must be rhs.rank - 1 or scalar")
    if lhs.shape != expected_shape:
        raise AplLengthError("rotate shift shape does not match non-rotated axes")

    # Elementwise per-slice rotation along `ax`
    moved = np.moveaxis(rhs.arr, ax, -1).copy()
    shifts_flat = lhs.as_int_array(env.ct).ravel().tolist()

    reshaped = moved.reshape((-1, dim))
    for row_idx, s in enumerate(shifts_flat):
        reshaped[row_idx] = np.roll(reshaped[row_idx], -s)

    out = np.moveaxis(reshaped.reshape(moved.shape), -1, ax).copy()
    return AplValue.from_array_unchecked(out)


def apply_transpose_monadic(rhs: AplValue) -> AplValue:
    """Monadic `⍉` (O@\\): reverse all axes."""
    if rhs.rank <= 1:
        return rhs
    return AplValue.from_array_unchecked(np.transpose(rhs.arr).copy())


def apply_transpose_dyadic(lhs: AplValue, rhs: AplValue, env: Env) -> AplValue:
    """Dyadic `⍉` (O@\\): generalized transpose (axis permutation & diagonal extraction)."""
    raw_axes = lhs.as_int_vector(env.ct)
    if len(raw_axes) != rhs.rank:
        raise AplLengthError(
            f"transpose left length {len(raw_axes)} must equal right rank {rhs.rank}"
        )

    if rhs.rank == 0:
        return rhs

    axes = [a - env.io for a in raw_axes]
    min_ax = min(axes)
    max_ax = max(axes)
    if min_ax < 0:
        raise AplDomainError(f"transpose axis {min_ax + env.io} out of range (Lio={env.io})")
    present = set(axes)
    if present != set(range(max_ax + 1)):
        raise AplDomainError("transpose left argument must cover a contiguous range of axes")

    out_rank = max_ax + 1

    # Pure permutation fast path
    if out_rank == rhs.rank:
        inv_perm = [0] * out_rank
        for src_i, dst_i in enumerate(axes):
            inv_perm[dst_i] = src_i
        return AplValue.from_array_unchecked(np.transpose(rhs.arr, inv_perm).copy())

    # Generalized diagonal transpose (repeated target axes)
    out_shape = tuple(
        min(rhs.shape[src_i] for src_i, dst_i in enumerate(axes) if dst_i == out_i)
        for out_i in range(out_rank)
    )
    if any(d == 0 for d in out_shape):
        return AplValue.from_array_unchecked(np.empty(out_shape, dtype=rhs.arr.dtype))

    grids = np.indices(out_shape)
    src_indices = tuple(grids[dst_i] for dst_i in axes)
    res = rhs.arr[src_indices].copy()
    return AplValue.from_array_unchecked(res)
