# Copyright (C) 2026 Greg Johnson
# SPDX-License-Identifier: GPL-2.0-only

r"""First-class APL callables: primitive wrappers, operators, and tacit trains.

Every derived function and tacit train inherits from `AplCallable` (`napl.env`)
so it can be stored in `SymbolKind.FN`, composed with any operator (`⍨`, `∘`,
`⍤`, `⍣`, `/`, `\`, `.`), grouped into trains, or invoked directly from Python
via `Session.call` / `session.v.<name>`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import numpy as np

from ..env import AplCallable, Env, PyFunc, TradFunc
from ..errors import (
    AplDomainError,
    AplLengthError,
    AplSyntaxError,
    AplValueError,
)
from ..values import AplValue, CHAR_DTYPE, NUM_DTYPE
from .operators import (
    apply_inner_product,
    apply_outer_product,
    apply_reduce,
    apply_scan,
    resolve_axis,
)
from .scalar import SCALAR_DYADIC_OPS


# ---------------------------------------------------------------------------
# Flat-array cell assembly helper (for ⍤, general f/, general ∘.g, etc.)
# ---------------------------------------------------------------------------


def _assemble_cells(
    frame_shape: Tuple[int, ...], results: List[Any]
) -> AplValue:
    """Assemble flat-array cell results into `frame_shape + cell_shape`.

    Uniform cell shapes take a fast stacked NumPy path; ragged cell shapes
    are padded with fill elements (`0.0` or `' '`) to the maximal rank and shape.
    """
    if not results:
        return AplValue.empty_num(frame_shape)

    vals: List[AplValue] = []
    for r in results:
        if not isinstance(r, AplValue):
            raise AplValueError("cell evaluation returned no array value")
        vals.append(r)

    first = vals[0]
    is_char = first.is_char
    for v in vals[1:]:
        if v.is_char != is_char:
            raise AplDomainError(
                "cannot mix character and numeric cell results in flat array"
            )

    first_shape = first.shape
    if all(v.shape == first_shape for v in vals):
        stacked = np.stack([v.arr for v in vals], axis=0).reshape(
            frame_shape + first_shape
        )
        if is_char:
            return AplValue.from_array_unchecked(
                stacked.astype(CHAR_DTYPE, copy=False)
            )
        return AplValue.from_numeric_array(stacked)

    # Ragged cell shapes: pad leading 1s to max_rank, then right-pad with fill
    max_rank = max(v.rank for v in vals)
    padded_shapes = [((1,) * (max_rank - v.rank)) + v.shape for v in vals]
    max_cell = tuple(
        max(s[d] for s in padded_shapes) for d in range(max_rank)
    )
    out_shape = frame_shape + max_cell
    if is_char:
        common_dtype = CHAR_DTYPE
        fill: Any = " "
    else:
        common_dtype = np.result_type(*(v.arr.dtype for v in vals))
        fill = 0.0

    out = np.full(out_shape, fill, dtype=common_dtype)
    flat_out = out.reshape((-1,) + max_cell)
    for flat_idx, (v, pshape) in enumerate(zip(vals, padded_shapes)):
        if v.size == 0:
            continue
        slices = tuple(slice(0, d) for d in pshape)
        flat_out[(flat_idx,) + slices] = v.arr.reshape(pshape)

    if is_char:
        return AplValue.from_array_unchecked(out)
    return AplValue.from_numeric_array(out)


# ---------------------------------------------------------------------------
# Base adapters: PrimitiveFunc, TradFuncAdapter, ConstantFunc
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PrimitiveFunc(AplCallable):
    """First-class wrapper around a canonical APL primitive symbol."""

    op: str
    axis_val: Optional[AplValue] = None

    def call(
        self, env: Env, lhs: Optional[AplValue], rhs: AplValue
    ) -> Any:
        from ..evaluator import (
            MONADIC_ONLY_OPS,
            _apply_primitive_dyadic,
            _apply_primitive_monadic,
            eval_tokens,
        )
        from ..lexer import tokenize

        if lhs is None:
            if self.op == "⍎":
                if self.axis_val is not None:
                    raise AplSyntaxError(
                        "execute (B@J) does not accept an axis specifier"
                    )
                rhs.require_char()
                if rhs.rank > 1:
                    raise AplDomainError(
                        "execute argument must be a character scalar or vector"
                    )
                src = "".join(rhs.arr.ravel().tolist())
                res = eval_tokens(tokenize(src, arrow_assign=env.arrow_assign), env)
                return res.value
            return _apply_primitive_monadic(
                self.op, rhs, env, axis_val=self.axis_val
            )

        if self.op in MONADIC_ONLY_OPS:
            raise AplSyntaxError(
                f"monadic primitive {self.op!r} does not take a left operand"
            )
        return _apply_primitive_dyadic(
            self.op, lhs, rhs, env, axis_val=self.axis_val
        )


@dataclass(frozen=True)
class TradFuncAdapter(AplCallable):
    """Wraps a TradFunc or PyFunc as an AplCallable for operators and trains."""

    fn_obj: TradFunc | PyFunc

    def call(
        self, env: Env, lhs: Optional[AplValue], rhs: AplValue
    ) -> Any:
        from ..evaluator import call_function

        if lhs is None:
            if self.fn_obj.valence != 1:
                raise AplSyntaxError(
                    f"function '{self.fn_obj.name}' expects {self.fn_obj.valence} argument(s), got 1"
                )
            return call_function(self.fn_obj, (rhs,), env)

        if self.fn_obj.valence != 2:
            raise AplSyntaxError(
                f"function '{self.fn_obj.name}' expects {self.fn_obj.valence} argument(s), got 2"
            )
        return call_function(self.fn_obj, (lhs, rhs), env)


@dataclass(frozen=True)
class ConstantFunc(AplCallable):
    """Constant derived function `v ⍨`: ignores arguments and returns `val`."""

    val: AplValue

    def call(
        self, env: Env, lhs: Optional[AplValue], rhs: AplValue
    ) -> AplValue:
        return self.val


# ---------------------------------------------------------------------------
# Derived Operators: /, ⌿, \, ⍀, ., ∘., ⍨, ∘, ⍤, ⍣
# ---------------------------------------------------------------------------


def _fold_1d_rtl(fn: AplCallable, vec: np.ndarray, env: Env) -> AplValue:
    """Right-to-left reduction of a non-empty 1D array using an arbitrary callable."""
    n = vec.shape[0]
    dtype = vec.dtype
    acc: Any = AplValue.from_array_unchecked(
        np.array(vec[n - 1], dtype=dtype).reshape(())
    )
    for k in range(n - 2, -1, -1):
        elem = AplValue.from_array_unchecked(
            np.array(vec[k], dtype=dtype).reshape(())
        )
        acc = fn.call(env, elem, acc)
        if not isinstance(acc, AplValue):
            raise AplValueError("reduction function returned no value")
    return acc


@dataclass(frozen=True)
class DerivedReduce(AplCallable):
    """Reduction `f/` / `f⌿` (monadic) and N-wise windowed reduction `n f/` (dyadic)."""

    fn: AplCallable
    axis_val: Optional[AplValue] = None
    default_axis: int = -1

    def call(
        self, env: Env, lhs: Optional[AplValue], rhs: AplValue
    ) -> AplValue:
        # Dyadic: N-wise windowed reduction `n f/ rhs`
        if lhs is not None:
            w_raw = lhs.as_int_scalar(env.ct)
            w = abs(w_raw)
            reverse_win = w_raw < 0
            if w == 0:
                raise AplDomainError(
                    "N-wise reduction window size cannot be 0"
                )

            if rhs.rank == 0:
                if self.axis_val is not None:
                    resolve_axis(self.axis_val, 0, 0, env)
                arr = rhs.arr.reshape((1,))
                axis = 0
            else:
                axis = resolve_axis(
                    self.axis_val, rhs.rank, self.default_axis, env
                )
                arr = rhs.arr

            n = arr.shape[axis]
            out_len = n - w + 1
            if out_len < 0:
                raise AplLengthError(
                    f"N-wise window {w} exceeds axis length {n}"
                )
            if out_len == 0:
                empty_shape = arr.shape[:axis] + (0,) + arr.shape[axis + 1 :]
                return (
                    AplValue.empty_char(empty_shape)
                    if rhs.is_char
                    else AplValue.empty_num(empty_shape)
                )

            # sliding_window_view places the window dimension at the end (-1)
            win_arr = np.lib.stride_tricks.sliding_window_view(
                arr, w, axis=axis
            )
            if reverse_win:
                win_arr = win_arr[..., ::-1]
            win_val = AplValue.from_array_unchecked(win_arr.copy())
            return DerivedReduce(
                self.fn, axis_val=None, default_axis=-1
            ).call(env, None, win_val)

        # Monadic: fast path for scalar dyadic primitives
        if (
            isinstance(self.fn, PrimitiveFunc)
            and self.fn.axis_val is None
            and self.fn.op in SCALAR_DYADIC_OPS
        ):
            return apply_reduce(
                self.fn.op,
                rhs,
                axis_val=self.axis_val,
                default_axis=self.default_axis,
                env=env,
            )

        # General monadic reduction over arbitrary AplCallable
        if rhs.rank == 0:
            if self.axis_val is not None:
                resolve_axis(self.axis_val, 0, 0, env)
            return rhs

        axis = resolve_axis(self.axis_val, rhs.rank, self.default_axis, env)
        n = rhs.shape[axis]
        if n == 0:
            raise AplDomainError(
                "no identity element for general reduction on empty axis"
            )
        if n == 1:
            return AplValue.from_array_unchecked(
                np.squeeze(rhs.arr, axis=axis).copy()
            )

        if rhs.rank == 1:
            return _fold_1d_rtl(self.fn, rhs.arr, env)

        moved = np.moveaxis(rhs.arr, axis, -1)
        frame_shape = moved.shape[:-1]
        if 0 in frame_shape:
            return (
                AplValue.empty_char(frame_shape)
                if rhs.is_char
                else AplValue.empty_num(frame_shape)
            )
        results: List[AplValue] = [
            _fold_1d_rtl(self.fn, moved[idx], env)
            for idx in np.ndindex(frame_shape)
        ]
        return _assemble_cells(frame_shape, results)


@dataclass(frozen=True)
class DerivedScan(AplCallable):
    """Prefix scan `f\\` / `f⍀` over any AplCallable."""

    fn: AplCallable
    axis_val: Optional[AplValue] = None
    default_axis: int = -1

    def call(
        self, env: Env, lhs: Optional[AplValue], rhs: AplValue
    ) -> AplValue:
        if lhs is not None:
            raise AplSyntaxError("scan does not accept a left operand")

        if (
            isinstance(self.fn, PrimitiveFunc)
            and self.fn.axis_val is None
            and self.fn.op in SCALAR_DYADIC_OPS
        ):
            return apply_scan(
                self.fn.op,
                rhs,
                axis_val=self.axis_val,
                default_axis=self.default_axis,
                env=env,
            )

        if rhs.rank == 0:
            if self.axis_val is not None:
                resolve_axis(self.axis_val, 0, 0, env)
            return rhs

        axis = resolve_axis(self.axis_val, rhs.rank, self.default_axis, env)
        n = rhs.shape[axis]
        if n == 0:
            return rhs

        moved = np.moveaxis(rhs.arr, axis, -1)
        frame_shape = moved.shape[:-1]
        if 0 in frame_shape:
            return rhs

        results: List[AplValue] = []
        for idx in np.ndindex(frame_shape):
            row = moved[idx]
            for k in range(n):
                results.append(_fold_1d_rtl(self.fn, row[: k + 1], env))

        assembled = _assemble_cells(frame_shape + (n,), results)
        # Restore scan axis back to its original position
        scan_pos = len(frame_shape)
        if scan_pos != axis:
            restored = np.moveaxis(assembled.arr, scan_pos, axis).copy()
            return (
                AplValue.from_array_unchecked(restored)
                if assembled.is_char
                else AplValue.from_numeric_array(restored)
            )
        return assembled


@dataclass(frozen=True)
class DerivedOuter(AplCallable):
    """Outer product `∘.g` over any dyadic AplCallable."""

    g: AplCallable

    def call(
        self, env: Env, lhs: Optional[AplValue], rhs: AplValue
    ) -> AplValue:
        if lhs is None:
            raise AplSyntaxError("outer product requires a left operand")

        if (
            isinstance(self.g, PrimitiveFunc)
            and self.g.axis_val is None
            and self.g.op in SCALAR_DYADIC_OPS
        ):
            return apply_outer_product(self.g.op, lhs, rhs, env)

        out_frame = lhs.shape + rhs.shape
        if 0 in out_frame:
            return (
                AplValue.empty_char(out_frame)
                if (lhs.is_char and rhs.is_char)
                else AplValue.empty_num(out_frame)
            )

        results: List[Any] = []
        for a_idx in np.ndindex(lhs.shape):
            a_el = AplValue.from_array_unchecked(
                np.array(lhs.arr[a_idx], dtype=lhs.arr.dtype).reshape(())
            )
            for b_idx in np.ndindex(rhs.shape):
                b_el = AplValue.from_array_unchecked(
                    np.array(rhs.arr[b_idx], dtype=rhs.arr.dtype).reshape(())
                )
                results.append(self.g.call(env, a_el, b_el))
        return _assemble_cells(out_frame, results)


@dataclass(frozen=True)
class DerivedInner(AplCallable):
    """Inner product `f.g` over any dyadic AplCallables."""

    f: AplCallable
    g: AplCallable

    def call(
        self, env: Env, lhs: Optional[AplValue], rhs: AplValue
    ) -> AplValue:
        if lhs is None:
            raise AplSyntaxError("inner product requires a left operand")

        if (
            isinstance(self.f, PrimitiveFunc)
            and self.f.axis_val is None
            and self.f.op in SCALAR_DYADIC_OPS
            and isinstance(self.g, PrimitiveFunc)
            and self.g.axis_val is None
            and self.g.op in SCALAR_DYADIC_OPS
        ):
            return apply_inner_product(self.f.op, self.g.op, lhs, rhs, env)

        # General inner product
        if lhs.rank == 0 and rhs.rank == 0:
            res = self.g.call(env, lhs, rhs)
            if not isinstance(res, AplValue):
                raise AplValueError("inner product right function returned no value")
            return res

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
        out_frame = lead_shape + trail_shape
        if k == 0:
            raise AplDomainError(
                "no identity element for general inner product on length-0 axis"
            )
        if 0 in out_frame:
            return AplValue.empty_num(out_frame)

        results: List[Any] = []
        for l_idx in np.ndindex(lead_shape):
            a_vec = a_arr[l_idx]
            for r_idx in np.ndindex(trail_shape):
                b_vec = b_arr[(slice(None),) + r_idx]
                # Fold right-to-left over j = k-1 .. 0
                a_el = AplValue.from_array_unchecked(
                    np.array(a_vec[k - 1], dtype=a_arr.dtype).reshape(())
                )
                b_el = AplValue.from_array_unchecked(
                    np.array(b_vec[k - 1], dtype=b_arr.dtype).reshape(())
                )
                acc = self.g.call(env, a_el, b_el)
                if not isinstance(acc, AplValue):
                    raise AplValueError("inner product returned no value")
                for j in range(k - 2, -1, -1):
                    a_j = AplValue.from_array_unchecked(
                        np.array(a_vec[j], dtype=a_arr.dtype).reshape(())
                    )
                    b_j = AplValue.from_array_unchecked(
                        np.array(b_vec[j], dtype=b_arr.dtype).reshape(())
                    )
                    g_j = self.g.call(env, a_j, b_j)
                    if not isinstance(g_j, AplValue):
                        raise AplValueError("inner product returned no value")
                    acc = self.f.call(env, g_j, acc)
                    if not isinstance(acc, AplValue):
                        raise AplValueError("inner product returned no value")
                results.append(acc)
        return _assemble_cells(out_frame, results)


@dataclass(frozen=True)
class CommuteFunc(AplCallable):
    """Commute / selfie operator `f ⍨` (`f ~@:`).

    Monadic: `(f ⍨) w`  ≡  `w f w`
    Dyadic:  `a (f ⍨) w` ≡ `w f a`
    """

    fn: AplCallable

    def call(
        self, env: Env, lhs: Optional[AplValue], rhs: AplValue
    ) -> Any:
        if lhs is None:
            return self.fn.call(env, rhs, rhs)
        return self.fn.call(env, rhs, lhs)


@dataclass(frozen=True)
class BindFunc(AplCallable):
    """Currying / partial application `a ∘ f` or `f ∘ w` (`a J f` or `f J w`)."""

    fn: AplCallable
    left_val: Optional[AplValue] = None
    right_val: Optional[AplValue] = None

    def call(
        self, env: Env, lhs: Optional[AplValue], rhs: AplValue
    ) -> Any:
        if lhs is not None:
            raise AplSyntaxError("bound function (∘) is monadic")
        if self.left_val is not None:
            return self.fn.call(env, self.left_val, rhs)
        assert self.right_val is not None
        return self.fn.call(env, rhs, self.right_val)


@dataclass(frozen=True)
class BesideFunc(AplCallable):
    """Beside composition `f ∘ g` (`f J g`).

    Monadic: `(f ∘ g) w`   ≡ `f (g w)`
    Dyadic:  `a (f ∘ g) w` ≡ `a f (g w)`
    """

    f: AplCallable
    g: AplCallable

    def call(
        self, env: Env, lhs: Optional[AplValue], rhs: AplValue
    ) -> Any:
        g_res = self.g.call(env, None, rhs)
        if not isinstance(g_res, AplValue):
            raise AplValueError("right function of ∘ returned no value")
        return self.f.call(env, lhs, g_res)


@dataclass(frozen=True)
class PowerFunc(AplCallable):
    """Power operator `f ⍣ n` or `f ⍣ g` (`f *@: n` or `f *@: g`).

    Integer `n >= 0`: apply `w ← a f w` (or `f w`) `n` times.
    Callable `g`: iterate `nxt ← a f cur` until `nxt g cur` is truthy `1`.
    """

    f: AplCallable
    right_op: AplValue | AplCallable

    def call(
        self, env: Env, lhs: Optional[AplValue], rhs: AplValue
    ) -> AplValue:
        if isinstance(self.right_op, AplValue):
            n = self.right_op.as_int_scalar(env.ct)
            if n < 0:
                raise AplDomainError(
                    "negative power count (function inverse) is not supported"
                )
            cur = rhs
            for _ in range(n):
                nxt = self.f.call(env, lhs, cur)
                if not isinstance(nxt, AplValue):
                    raise AplValueError("power operand returned no value")
                cur = nxt
            return cur

        cur = rhs
        while True:
            nxt = self.f.call(env, lhs, cur)
            if not isinstance(nxt, AplValue):
                raise AplValueError("power left operand returned no value")
            cond = self.right_op.call(env, nxt, cur)
            if not isinstance(cond, AplValue):
                raise AplDomainError(
                    "power condition must return a boolean scalar"
                )
            b = cond.as_bool_array(env.ct)
            if b.size != 1:
                raise AplLengthError(
                    "power condition must return a scalar boolean"
                )
            if bool(b.reshape(()).item()):
                return nxt
            cur = nxt


def _parse_rank_spec(spec: AplValue, env: Env) -> Tuple[int, int, int]:
    """Parse rank right operand into (monadic_rank, left_rank, right_rank)."""
    arr = spec.as_int_array(env.ct).ravel().tolist()
    if len(arr) == 1:
        k = arr[0]
        return k, k, k
    if len(arr) == 2:
        p, q = arr[0], arr[1]
        return q, p, q
    if len(arr) == 3:
        return arr[0], arr[1], arr[2]
    raise AplLengthError(
        f"rank right operand must have 1, 2, or 3 elements, got {len(arr)}"
    )


def _effective_rank(r: int, arr_rank: int) -> int:
    if r >= 0:
        return min(r, arr_rank)
    return max(0, arr_rank + r)


@dataclass(frozen=True)
class RankFunc(AplCallable):
    """Rank operator `f ⍤ k` (`f J@: k`).

    Slices argument(s) into cells of specified rank(s), aligns frames (with
    scalar/prefix frame extension), applies `f` to each cell, and assembles
    the flat homogeneous result array.
    """

    f: AplCallable
    rank_spec: AplValue

    def call(
        self, env: Env, lhs: Optional[AplValue], rhs: AplValue
    ) -> AplValue:
        mon_r, left_r, right_r = _parse_rank_spec(self.rank_spec, env)

        if lhs is None:
            cr = _effective_rank(mon_r, rhs.rank)
            frame_shape = rhs.shape[: rhs.rank - cr]
            cell_shape = rhs.shape[rhs.rank - cr :]
            if frame_shape == ():
                res = self.f.call(env, None, rhs)
                if not isinstance(res, AplValue):
                    raise AplValueError("rank operand returned no value")
                return res
            if 0 in frame_shape:
                return (
                    AplValue.empty_char(frame_shape)
                    if rhs.is_char
                    else AplValue.empty_num(frame_shape)
                )
            results = [
                self.f.call(
                    env,
                    None,
                    AplValue.from_array_unchecked(
                        np.array(rhs.arr[idx], dtype=rhs.arr.dtype).reshape(
                            cell_shape
                        )
                    ),
                )
                for idx in np.ndindex(frame_shape)
            ]
            return _assemble_cells(frame_shape, results)

        lcr = _effective_rank(left_r, lhs.rank)
        rcr = _effective_rank(right_r, rhs.rank)
        l_frame = lhs.shape[: lhs.rank - lcr]
        r_frame = rhs.shape[: rhs.rank - rcr]
        l_cell = lhs.shape[lhs.rank - lcr :]
        r_cell = rhs.shape[rhs.rank - rcr :]

        if l_frame == r_frame:
            out_frame = l_frame
        elif l_frame == ():
            out_frame = r_frame
        elif r_frame == ():
            out_frame = l_frame
        elif len(l_frame) < len(r_frame) and r_frame[: len(l_frame)] == l_frame:
            out_frame = r_frame
        elif len(r_frame) < len(l_frame) and l_frame[: len(r_frame)] == r_frame:
            out_frame = l_frame
        else:
            raise AplLengthError(
                f"rank frame mismatch ({l_frame} vs {r_frame})"
            )

        if out_frame == ():
            res = self.f.call(env, lhs, rhs)
            if not isinstance(res, AplValue):
                raise AplValueError("rank operand returned no value")
            return res
        if 0 in out_frame:
            return (
                AplValue.empty_char(out_frame)
                if (lhs.is_char and rhs.is_char)
                else AplValue.empty_num(out_frame)
            )

        results_dy: List[Any] = []
        for idx in np.ndindex(out_frame):
            if l_frame == ():
                lc = lhs
            else:
                l_idx = idx[: len(l_frame)]
                lc = AplValue.from_array_unchecked(
                    np.array(lhs.arr[l_idx], dtype=lhs.arr.dtype).reshape(
                        l_cell
                    )
                )
            if r_frame == ():
                rc = rhs
            else:
                r_idx = idx[: len(r_frame)]
                rc = AplValue.from_array_unchecked(
                    np.array(rhs.arr[r_idx], dtype=rhs.arr.dtype).reshape(
                        r_cell
                    )
                )
            results_dy.append(self.f.call(env, lc, rc))
        return _assemble_cells(out_frame, results_dy)


# ---------------------------------------------------------------------------
# Tacit Trains: 2-train Atop `(f g)` and 3-train Fork `(f g h)` / `(a g h)`
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AtopTrain(AplCallable):
    """2-train atop `(f g)` (also `f ⍤ g`).

    Monadic: `(f g) w`   ≡ `f (g w)`
    Dyadic:  `a (f g) w` ≡ `f (a g w)`
    """

    f: AplCallable
    g: AplCallable

    def call(
        self, env: Env, lhs: Optional[AplValue], rhs: AplValue
    ) -> Any:
        g_res = self.g.call(env, lhs, rhs)
        if not isinstance(g_res, AplValue):
            raise AplValueError("right tine of atop train returned no value")
        return self.f.call(env, None, g_res)


@dataclass(frozen=True)
class ForkTrain(AplCallable):
    """3-train fork `(f g h)` where `f` may be an AplCallable or constant AplValue.

    Monadic: `(f g h) w`   ≡ `(f w) g (h w)`  (or `f g (h w)` if `f` is constant)
    Dyadic:  `a (f g h) w` ≡ `(a f w) g (a h w)` (or `f g (a h w)` if `f` is constant)
    """

    f: AplCallable | AplValue
    g: AplCallable
    h: AplCallable

    def call(
        self, env: Env, lhs: Optional[AplValue], rhs: AplValue
    ) -> Any:
        # Strict APL right-to-left evaluation of tines
        hr = self.h.call(env, lhs, rhs)
        if not isinstance(hr, AplValue):
            raise AplValueError("right tine of fork train returned no value")
        if isinstance(self.f, AplValue):
            fl = self.f
        else:
            fl = self.f.call(env, lhs, rhs)
            if not isinstance(fl, AplValue):
                raise AplValueError("left tine of fork train returned no value")
        return self.g.call(env, fl, hr)


def build_train(terms: List[AplCallable | AplValue]) -> AplCallable:
    """Group a left-to-right list of train tines into right-grouped Fork/Atop callables.

    Rules (ISO / Dyalog APL):
    - 1 term:  `[f]`       -> `f` (must be AplCallable)
    - 2 terms: `[f, g]`    -> `AtopTrain(f, g)` (both must be AplCallable)
    - >=3:     pop rightmost `(f, g, h)` -> `ForkTrain(f, g, h)` (`g, h` AplCallable,
               `f` AplCallable or constant AplValue) and repeat until <= 2 terms remain.
    """
    if not terms:
        raise AplSyntaxError("empty function train")

    stack: List[AplCallable | AplValue] = list(terms)
    while len(stack) >= 3:
        h = stack.pop()
        g = stack.pop()
        f = stack.pop()
        if not isinstance(g, AplCallable) or not isinstance(h, AplCallable):
            raise AplSyntaxError("invalid function train")
        stack.append(ForkTrain(f=f, g=g, h=h))

    if len(stack) == 2:
        g = stack.pop()
        f = stack.pop()
        if not isinstance(f, AplCallable) or not isinstance(g, AplCallable):
            raise AplSyntaxError("invalid 2-train (both tines must be functions)")
        return AtopTrain(f=f, g=g)

    only = stack[0]
    if not isinstance(only, AplCallable):
        raise AplSyntaxError("expected function expression")
    return only
