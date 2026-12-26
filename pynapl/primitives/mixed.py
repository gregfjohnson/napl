"""Minimal Milestone 1 mixed & structural primitives (⍴, ⍳, ,).

Expanded into full mixed.py and struct.py in Milestone 2.
"""

from __future__ import annotations

import math

import numpy as np

from ..env import Env
from ..errors import AplDomainError, AplLengthError, AplRankError
from ..values import AplValue, CHAR_DTYPE, NUM_DTYPE


def apply_mixed_monadic(op: str, rhs: AplValue, env: Env) -> AplValue:
    if op == "⍴":
        # Shape: returns 1D numeric vector of dimensions (empty vector for scalar)
        if rhs.rank == 0:
            return AplValue.empty_num((0,))
        return AplValue.vector_num(rhs.shape)

    if op == "⍳":
        # Index generator: scalar or 1-element vector n >= 0
        n = rhs.as_int_scalar(env.ct)
        if n < 0:
            raise AplDomainError("index generator argument must be non-negative")
        arr = np.arange(env.io, env.io + n, dtype=NUM_DTYPE)
        return AplValue.from_array_unchecked(arr)

    if op == ",":
        # Ravel: flatten to 1D vector (preserves dtype)
        arr = rhs.arr.reshape((-1,)).copy()
        return AplValue.from_array_unchecked(arr)

    raise AplDomainError(f"monadic primitive {op!r} not implemented yet (Milestone 2)")


def apply_mixed_dyadic(op: str, lhs: AplValue, rhs: AplValue, env: Env) -> AplValue:
    if op == "⍴":
        # Reshape: lhs is shape vector (non-negative ints)
        dims = lhs.as_int_vector(env.ct)
        if any(d < 0 for d in dims):
            raise AplDomainError("reshape dimensions must be non-negative")
        target_shape = tuple(dims)
        total = math.prod(target_shape) if target_shape else 1
        dtype = NUM_DTYPE if rhs.is_numeric else CHAR_DTYPE

        if total == 0:
            arr = np.empty(target_shape, dtype=dtype)
            return AplValue.from_array_unchecked(arr)

        if rhs.size == 0:
            # Fill element when reshaping an empty array into non-empty target
            arr = np.full(target_shape, rhs.fill_element, dtype=dtype)
            return AplValue.from_array_unchecked(arr)

        flat = rhs.arr.ravel()
        reps = (total + flat.size - 1) // flat.size
        tiled = np.tile(flat, reps)[:total].reshape(target_shape)
        return AplValue.from_array_unchecked(tiled.copy())

    if op == ",":
        # Catenate along last axis (full axis-spec & laminate in Milestone 2)
        if lhs.is_char != rhs.is_char:
            raise AplDomainError("cannot catenate character and numeric arrays")

        if lhs.rank == 0 and rhs.rank == 0:
            arr = np.array([lhs.arr.item(), rhs.arr.item()], dtype=lhs.arr.dtype)
            return AplValue.from_array_unchecked(arr)

        a_arr, b_arr = lhs.arr, rhs.arr
        if a_arr.ndim == 0:
            target = list(b_arr.shape)
            target[-1] = 1
            a_arr = np.full(tuple(target), a_arr.item(), dtype=a_arr.dtype)
        elif b_arr.ndim == 0:
            target = list(a_arr.shape)
            target[-1] = 1
            b_arr = np.full(tuple(target), b_arr.item(), dtype=b_arr.dtype)
        elif a_arr.ndim == b_arr.ndim - 1:
            a_arr = np.expand_dims(a_arr, axis=-1)
        elif b_arr.ndim == a_arr.ndim - 1:
            b_arr = np.expand_dims(b_arr, axis=-1)
        elif a_arr.ndim != b_arr.ndim:
            raise AplRankError("catenate ranks differ by more than 1")

        if a_arr.shape[:-1] != b_arr.shape[:-1]:
            raise AplLengthError("catenate leading dimensions do not match")

        res = np.concatenate((a_arr, b_arr), axis=-1)
        return AplValue.from_array_unchecked(res)

    raise AplDomainError(f"dyadic primitive {op!r} not implemented yet (Milestone 2)")
