# Copyright (C) 2026 Greg Johnson
# SPDX-License-Identifier: GPL-2.0-only

"""Live right-to-left APL evaluator with explicit Frame stack & ExprMachine trampoline.

Core Invariants (DESIGN.md Sections 4 & 5):
1. Live Right-to-Left Evaluation Loop Invariant:
   At the start of each step of `SliceTask(tokens, lo, hi)` with cursor `i`,
   every token in `tokens[i:hi]` has been completely evaluated, including all
   side effects (assignments, quad I/O, PyFunc/TradFunc calls, Lfx/Lcr, ⍎).
   Querying `env.symtab` for `tokens[i - 1] = IDENT(name)` therefore observes
   the exact live runtime valence (LV / NF / MF / DF).
2. Explicit Frame Stack (Zero Python Recursion for TradFunc calls):
   Every TradFunc invocation pushes a `Frame` onto `env.frames` (saving prior
   bindings in `frame.saved_bindings`) and steps inside a flat trampoline loop.
   Deeply recursive APL functions never hit Python's call-stack limit.
3. Suspended State Indicator (si):
   An `AplError` raised inside an active TradFunc marks `env.frames[-1].suspended = True`
   and leaves all frames and shadowed locals intact until resumed (`}line`), dropped
   (`}`), cleared (`)sic`), or unwound at a Python boundary (`Session.call`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Tuple

import numpy as np

from .env import (
    AplCallable,
    Dfn,
    Env,
    Frame,
    LexicalScope,
    PyFunc,
    SymEntry,
    SymbolKind,
    TradFunc,
)
from .errors import (
    AplDomainError,
    AplError,
    AplIndexError,
    AplLengthError,
    AplLimitError,
    AplRankError,
    AplSyntaxError,
    AplValueError,
)
from .fuzz import fuzz_to_int
from .lexer import Token, TokenKind, tokenize
from .primitives import (
    AtopTrain,
    BesideFunc,
    BindFunc,
    CommuteFunc,
    ConstantFunc,
    DerivedInner,
    DerivedOuter,
    DerivedReduce,
    DerivedScan,
    ForkTrain,
    PowerFunc,
    PrimitiveFunc,
    RankFunc,
    SCALAR_DYADIC_OPS,
    SCALAR_MONADIC_OPS,
    TradFuncAdapter,
    apply_base,
    apply_catenate_first,
    apply_catenate_laminate,
    apply_compress,
    apply_deal,
    apply_depth,
    apply_domino_dyadic,
    apply_domino_monadic,
    apply_drop,
    apply_expand,
    apply_find,
    apply_format_dyadic,
    apply_format_monadic,
    apply_grade,
    apply_inner_product,
    apply_intersection,
    apply_interval_index,
    apply_iota_dyadic,
    apply_iota_monadic,
    apply_match,
    apply_membership,
    apply_not_match,
    apply_outer_product,
    apply_ravel,
    apply_reduce,
    apply_rep,
    apply_reshape,
    apply_reverse,
    apply_roll,
    apply_rotate,
    apply_scalar_dyadic,
    apply_scalar_monadic,
    apply_scan,
    apply_shape,
    apply_table,
    apply_take,
    apply_tally,
    apply_transpose_dyadic,
    apply_transpose_monadic,
    apply_union,
    apply_unique,
    apply_where,
    apply_without,
    build_train,
    format_value,
)
from .userfunc import strip_line_labels
from .values import AplValue

# Primitive valence classification (classic aplette + modern flat-array primitives)
MONADIC_ONLY_OPS = frozenset({"⍎", "⍋", "⍒"})
DYADIC_ONLY_OPS = frozenset({
    "<", "≤", "=", "≥", ">", "≠",
    "∧", "∨", "⍲", "⍱",
    "↑", "↓", "⊤", "∈",
    "∩", "⍷",
})
AMBIVALENT_OPS = frozenset({
    "+", "-", "×", "÷", "*", "|", "⌊", "⌈", "⍟", "○", "!", "~",
    "⍴", "⍳", ",", "?", "⌽", "⊖", "⍉", "⊥", "⌹", "⍕", "⌶",
    "≢", "≡", "⍸", "⍪", "∪", "⊢", "⊣",
})

AXIS_MONADIC_OPS = frozenset({"⍋", "⍒", "⌽", "⊖"})
AXIS_DYADIC_OPS = frozenset({",", "⍪", "⌽", "⊖"})


@dataclass
class EvalResult:
    """Result of evaluating a top-level APL statement."""

    value: Any  # Optional[AplValue | AplCallable]
    should_print: bool


# ---------------------------------------------------------------------------
# Trampoline control signals returned by ExprMachine.step()
# ---------------------------------------------------------------------------


@dataclass
class _CallRequest:
    func: TradFunc
    left_val: Optional[AplValue] = None
    right_val: Optional[AplValue] = None


@dataclass
class _StmtDone:
    value: Optional[AplValue]
    should_print: bool


@dataclass
class _BranchDone:
    target_line: Optional[int]  # None = empty-vector no-op; <=0 or >N = exit frame


@dataclass
class _SliceDone:
    value: Any
    last_was_assign: bool


# ---------------------------------------------------------------------------
# Token helpers
# ---------------------------------------------------------------------------


def _find_matching_open(tokens: List[Token], close_idx: int) -> int:
    close_kind = tokens[close_idx].kind
    open_map = {
        TokenKind.RPAR: TokenKind.LPAR,
        TokenKind.RBKT: TokenKind.LBKT,
        TokenKind.RBRACE: TokenKind.LBRACE,
    }
    open_kind = open_map[close_kind]
    depth = 0
    for idx in range(close_idx, -1, -1):
        k = tokens[idx].kind
        if k == close_kind:
            depth += 1
        elif k == open_kind:
            depth -= 1
            if depth == 0:
                return idx
    raise AplSyntaxError("unmatched closing delimiter")


def _split_top_level(
    tokens: List[Token], lo: int, hi: int, sep: TokenKind
) -> List[Tuple[int, int]]:
    segments: List[Tuple[int, int]] = []
    depth = 0
    seg_start = lo
    for idx in range(lo, hi):
        k = tokens[idx].kind
        if k in (TokenKind.LPAR, TokenKind.LBKT, TokenKind.LBRACE):
            depth += 1
        elif k in (TokenKind.RPAR, TokenKind.RBKT, TokenKind.RBRACE):
            depth -= 1
        elif k == sep and depth == 0:
            segments.append((seg_start, idx))
            seg_start = idx + 1
    segments.append((seg_start, hi))
    return segments


def _split_top_level_semis(tokens: List[Token], lo: int, hi: int) -> List[Tuple[int, int]]:
    return _split_top_level(tokens, lo, hi, TokenKind.SEMI)


def _split_top_level_diamonds(tokens: List[Token], lo: int, hi: int) -> List[Tuple[int, int]]:
    return _split_top_level(tokens, lo, hi, TokenKind.DIAMOND)


def _find_top_level_colon(tokens: List[Token], lo: int, hi: int) -> Optional[int]:
    """Find first top-level ':' (dfn guard separator) outside (), [], {}."""
    depth = 0
    for idx in range(lo, hi):
        k = tokens[idx].kind
        if k in (TokenKind.LPAR, TokenKind.LBKT, TokenKind.LBRACE):
            depth += 1
        elif k in (TokenKind.RPAR, TokenKind.RBKT, TokenKind.RBRACE):
            depth -= 1
        elif k == TokenKind.COLON and depth == 0:
            return idx
    return None


def _lookup_symbol(
    name: str, env: Env, lex_scope: Optional[LexicalScope]
) -> Optional[SymEntry]:
    if lex_scope is not None:
        local = lex_scope.lookup(name)
        if local is not None:
            return local
    return env.symtab.get(name)


def _assign_symbol(
    name: str,
    val: Any,
    env: Env,
    lex_scope: Optional[LexicalScope],
) -> Any:
    """Bind `name` to `val` (AplValue or AplCallable) in lexical scope (dfn) or live symtab.

    In a dfn, `A ← default` / `⍺ ← default` only binds when called monadically;
    if already bound (dyadic call), it is a no-op returning the existing left arg.
    """
    if lex_scope is not None:
        if name in ("A", "⍺"):
            existing = lex_scope.bindings.get("A")
            if existing is not None:
                return existing.value
            entry = (
                SymEntry(SymbolKind.FN, val)
                if isinstance(val, AplCallable)
                else SymEntry(SymbolKind.LV, val)
            )
            lex_scope.set_local("A", entry)
            lex_scope.set_local("⍺", entry)
            return val
        entry = (
            SymEntry(SymbolKind.FN, val)
            if isinstance(val, AplCallable)
            else SymEntry(SymbolKind.LV, val)
        )
        lex_scope.set_local(name, entry)
        return val

    if isinstance(val, AplCallable):
        env.symtab.set_callable(name, val)
    else:
        assert isinstance(val, AplValue)
        env.symtab.set_var(name, val)
    return val


# ---------------------------------------------------------------------------
# Quad variable I/O
# ---------------------------------------------------------------------------


def _read_qvar(name: str, env: Env) -> AplValue:
    if name == "io":
        return AplValue.scalar_num(env.io)
    if name == "ct":
        return AplValue.scalar_num(env.ct)
    if name == "pp":
        return AplValue.scalar_num(env.pp)
    if name == "pw":
        return AplValue.scalar_num(env.pw)
    if name == "av":
        return env.av
    if name == "lx":
        return env.lx
    if name == "ts":
        now = time.localtime()
        ms = int((time.time() % 1.0) * 1000)
        return AplValue.vector_num([
            now.tm_year, now.tm_mon, now.tm_mday,
            now.tm_hour, now.tm_min, now.tm_sec, ms,
        ])
    if name == "argv":
        if not env.argv:
            return AplValue.empty_char((0, 0))
        width = max(len(s) for s in env.argv)
        rows = [list(s.ljust(width)) for s in env.argv]
        return AplValue.from_array_unchecked(np.array(rows, dtype="U1"))
    if name == "ai":
        return AplValue.vector_num([0, 0, 0, 0])
    raise AplValueError(f"unsupported quad variable L{name}")


def _write_qvar(name: str, val: AplValue, env: Env) -> None:
    if name == "io":
        env.io = val.as_int_scalar(env.ct)
    elif name == "ct":
        env.ct = val.as_scalar_num()
    elif name == "pp":
        env.pp = val.as_int_scalar(env.ct)
    elif name == "pw":
        env.pw = val.as_int_scalar(env.ct)
    elif name == "lx":
        val.require_char()
        if val.rank > 1:
            raise AplRankError("Llx must be a character vector")
        env.lx = val
    elif name in ("av", "ts", "argv", "ai"):
        raise AplDomainError(f"cannot assign to read-only quad variable L{name}")
    else:
        raise AplValueError(f"unsupported quad variable L{name}")


# ---------------------------------------------------------------------------
# Indexing & Copy-on-Write Indexed Assignment
# ---------------------------------------------------------------------------


def _normalize_index_slots(
    base_shape: Tuple[int, ...],
    slots: List[Optional[AplValue]],
    env: Env,
) -> Tuple[List[np.ndarray], Tuple[int, ...]]:
    rank = len(base_shape)
    if rank == 0:
        raise AplRankError("cannot index a scalar")
    if len(slots) != rank:
        raise AplRankError(
            f"index slot count {len(slots)} does not match array rank {rank}"
        )

    idx_arrays: List[np.ndarray] = []
    out_shape_parts: List[int] = []

    for ax, (slot, dim) in enumerate(zip(slots, base_shape)):
        if slot is None:
            idx_arrays.append(np.arange(dim, dtype=np.intp))
            out_shape_parts.append(dim)
        else:
            arr_i = slot.as_int_array(env.ct) - env.io
            if arr_i.size > 0 and np.any((arr_i < 0) | (arr_i >= dim)):
                bad = int(arr_i[(arr_i < 0) | (arr_i >= dim)][0])
                raise AplIndexError(
                    f"index {bad + env.io} out of bounds for axis {ax + env.io} of length {dim}"
                )
            idx_arrays.append(arr_i)
            out_shape_parts.extend(slot.shape)

    return idx_arrays, tuple(out_shape_parts)


def _build_broadcast_index_tuple(
    idx_arrays: List[np.ndarray], out_shape: Tuple[int, ...]
) -> Tuple[np.ndarray, ...]:
    total_dims = len(out_shape)
    reshaped: List[np.ndarray] = []
    offset = 0
    for arr_i in idx_arrays:
        nd = arr_i.ndim
        new_shape = (1,) * offset + arr_i.shape + (1,) * (total_dims - offset - nd)
        reshaped.append(arr_i.reshape(new_shape))
        offset += nd
    return tuple(reshaped)


def _apply_index_read(
    base: AplValue, slots: List[Optional[AplValue]], env: Env
) -> AplValue:
    idx_arrays, out_shape = _normalize_index_slots(base.shape, slots, env)
    if any(d == 0 for d in out_shape):
        return (
            AplValue.empty_num(out_shape)
            if base.is_numeric
            else AplValue.empty_char(out_shape)
        )
    fancy = _build_broadcast_index_tuple(idx_arrays, out_shape)
    res = base.arr[fancy]
    if out_shape == ():
        return AplValue.from_array_unchecked(np.array(res, dtype=base.arr.dtype).reshape(()))
    return AplValue.from_array_unchecked(np.array(res, dtype=base.arr.dtype).reshape(out_shape))


def _apply_index_write(
    base: AplValue,
    slots: List[Optional[AplValue]],
    rhs: AplValue,
    env: Env,
) -> AplValue:
    if base.is_char != rhs.is_char:
        raise AplDomainError("indexed assignment type mismatch (char vs numeric)")

    idx_arrays, target_shape = _normalize_index_slots(base.shape, slots, env)

    common_dtype = base.arr.dtype if base.is_char else np.result_type(base.arr.dtype, rhs.arr.dtype)
    if rhs.rank == 0 or (rhs.rank == 1 and rhs.size == 1 and target_shape != (1,)):
        src_arr = np.full(target_shape, rhs.arr.reshape(()).item(), dtype=common_dtype)
    elif rhs.shape == target_shape:
        src_arr = rhs.arr.astype(common_dtype, copy=False)
    else:
        if rhs.rank != len(target_shape):
            raise AplRankError(
                f"indexed assignment rank mismatch ({rhs.rank} vs {len(target_shape)})"
            )
        raise AplLengthError(
            f"indexed assignment shape mismatch ({rhs.shape} vs {target_shape})"
        )

    new_buf = base.arr.astype(common_dtype, copy=True)
    if all(d > 0 for d in target_shape):
        fancy = _build_broadcast_index_tuple(idx_arrays, target_shape)
        if target_shape == ():
            new_buf[fancy] = src_arr.reshape(())
        else:
            new_buf[fancy] = src_arr
    return AplValue.from_array_unchecked(new_buf) if base.is_char else AplValue.from_numeric_array(new_buf)


# ---------------------------------------------------------------------------
# PyFunc & Primitive dispatch
# ---------------------------------------------------------------------------


def _call_pyfunc(pf: PyFunc, args: Tuple[AplValue, ...]) -> Optional[AplValue]:
    raw_args = tuple(a.arr for a in args)
    try:
        res = pf.fn(*raw_args)
    except AplError:
        raise
    except Exception as exc:
        raise AplDomainError(
            f"Python function '{pf.name}' raised {type(exc).__name__}: {exc}"
        ) from exc
    if res is None:
        return None
    return AplValue.from_python(res)


def _apply_primitive_monadic(
    op: str, rhs: AplValue, env: Env, *, axis_val: Optional[AplValue] = None
) -> Optional[AplValue]:
    if axis_val is not None and op not in AXIS_MONADIC_OPS:
        raise AplSyntaxError(f"monadic operator {op!r} does not accept an axis specifier")

    if op in SCALAR_MONADIC_OPS:
        return apply_scalar_monadic(op, rhs, env)
    if op == "⍴":
        return apply_shape(rhs)
    if op == "⍳":
        return apply_iota_monadic(rhs, env)
    if op == ",":
        return apply_ravel(rhs)
    if op == "⌽":
        return apply_reverse(rhs, axis_val=axis_val, default_axis=-1, env=env)
    if op == "⊖":
        return apply_reverse(rhs, axis_val=axis_val, default_axis=0, env=env)
    if op == "⍉":
        return apply_transpose_monadic(rhs)
    if op == "⍋":
        return apply_grade(rhs, descending=False, axis_val=axis_val, env=env)
    if op == "⍒":
        return apply_grade(rhs, descending=True, axis_val=axis_val, env=env)
    if op == "?":
        return apply_roll(rhs, env)
    if op == "⌹":
        return apply_domino_monadic(rhs, env)
    if op == "⍕":
        return apply_format_monadic(rhs, env)
    if op == "≢":
        return apply_tally(rhs)
    if op == "≡":
        return apply_depth(rhs)
    if op == "⍸":
        return apply_where(rhs, env)
    if op == "⍪":
        return apply_table(rhs)
    if op == "∪":
        return apply_unique(rhs, env)
    if op in ("⊢", "⊣"):
        return rhs
    if op in DYADIC_ONLY_OPS:
        raise AplSyntaxError(f"operator {op!r} requires a left operand")
    raise AplDomainError(f"monadic primitive {op!r} is not implemented")


def _apply_primitive_dyadic(
    op: str,
    lhs: AplValue,
    rhs: AplValue,
    env: Env,
    *,
    axis_val: Optional[AplValue] = None,
) -> AplValue:
    if axis_val is not None and op not in AXIS_DYADIC_OPS:
        raise AplSyntaxError(f"dyadic operator {op!r} does not accept an axis specifier")

    if op in SCALAR_DYADIC_OPS:
        return apply_scalar_dyadic(op, lhs, rhs, env)
    if op == "⍴":
        return apply_reshape(lhs, rhs, env)
    if op == "⍳":
        return apply_iota_dyadic(lhs, rhs, env)
    if op == "∈":
        return apply_membership(lhs, rhs, env)
    if op == ",":
        return apply_catenate_laminate(lhs, rhs, axis_val=axis_val, env=env)
    if op == "↑":
        return apply_take(lhs, rhs, env)
    if op == "↓":
        return apply_drop(lhs, rhs, env)
    if op == "⌽":
        return apply_rotate(lhs, rhs, axis_val=axis_val, default_axis=-1, env=env)
    if op == "⊖":
        return apply_rotate(lhs, rhs, axis_val=axis_val, default_axis=0, env=env)
    if op == "⍉":
        return apply_transpose_dyadic(lhs, rhs, env)
    if op == "⊥":
        return apply_base(lhs, rhs, env)
    if op == "⊤":
        return apply_rep(lhs, rhs, env)
    if op == "?":
        return apply_deal(lhs, rhs, env)
    if op == "⌹":
        return apply_domino_dyadic(lhs, rhs, env)
    if op == "⍕":
        return apply_format_dyadic(lhs, rhs, env)
    if op == "≢":
        return apply_not_match(lhs, rhs, env)
    if op == "≡":
        return apply_match(lhs, rhs, env)
    if op == "⍸":
        return apply_interval_index(lhs, rhs, env)
    if op == "⍪":
        return apply_catenate_first(lhs, rhs, axis_val=axis_val, env=env)
    if op == "∪":
        return apply_union(lhs, rhs, env)
    if op == "∩":
        return apply_intersection(lhs, rhs, env)
    if op == "~":
        return apply_without(lhs, rhs, env)
    if op == "⍷":
        return apply_find(lhs, rhs, env)
    if op == "⊢":
        return rhs
    if op == "⊣":
        return lhs
    raise AplDomainError(f"dyadic primitive {op!r} is not implemented")


def _can_end_e1(
    tokens: List[Token],
    idx: int,
    lo: int,
    env: Env,
    lex_scope: Optional[LexicalScope] = None,
) -> bool:
    if idx < lo:
        return False
    tok = tokens[idx]
    if tok.kind in (
        TokenKind.VALUE,
        TokenKind.RPAR,
        TokenKind.RBKT,
        TokenKind.QUAD,
        TokenKind.QQUAD,
        TokenKind.QVAR,
    ):
        return True
    if tok.kind == TokenKind.IDENT:
        entry = _lookup_symbol(str(tok.value), env, lex_scope)
        if entry is None:
            return True
        return entry.kind in (SymbolKind.LV, SymbolKind.NF, SymbolKind.LBL)
    return False


# ---------------------------------------------------------------------------
# First-class derived function & tacit train parser (right-to-left, L-to-R ops)
# ---------------------------------------------------------------------------

_DYADIC_OPERATORS = frozenset({
    TokenKind.DOT,
    TokenKind.JOT,
    TokenKind.RANK,
    TokenKind.POWER,
})

_ARRAY_RIGHT_DYADIC_OPS = frozenset({
    TokenKind.JOT,
    TokenKind.RANK,
    TokenKind.POWER,
})

_SLASH_KINDS = frozenset({
    TokenKind.SLASH,
    TokenKind.SLASHBAR,
    TokenKind.BSLASH,
    TokenKind.BSLASHBAR,
})


def _find_e1_start(tokens: List[Token], lo: int, hi: int) -> Optional[int]:
    """Pure syntactic start index of an atomic array e1 ending at `hi`, or None."""
    if hi <= lo:
        return None
    cur = hi
    if tokens[cur - 1].kind == TokenKind.RBKT:
        lbkt = _find_matching_open(tokens, cur - 1)
        if lbkt <= lo:
            return None
        cur = lbkt
    tok = tokens[cur - 1]
    if tok.kind in (
        TokenKind.VALUE,
        TokenKind.IDENT,
        TokenKind.QVAR,
        TokenKind.QUAD,
        TokenKind.QQUAD,
    ):
        return cur - 1
    if tok.kind == TokenKind.RPAR:
        lpar = _find_matching_open(tokens, cur - 1)
        return lpar if lpar >= lo else None
    return None


def _starts_function_mode(
    tokens: List[Token],
    lo: int,
    hi: int,
    env: Env,
    lex_scope: Optional[LexicalScope],
) -> bool:
    """Return True if tokens[lo:hi] syntactically ends with a function/operator expression."""
    if hi <= lo:
        return False
    tok = tokens[hi - 1]
    if tok.kind in (
        TokenKind.OP,
        TokenKind.COMMUTE,
        TokenKind.SLASH,
        TokenKind.SLASHBAR,
        TokenKind.BSLASH,
        TokenKind.BSLASHBAR,
        TokenKind.RBRACE,
    ):
        return True
    if tok.kind == TokenKind.DEL and lex_scope is not None:
        return True
    if tok.kind == TokenKind.IDENT:
        entry = _lookup_symbol(str(tok.value), env, lex_scope)
        if entry is not None and entry.kind in (
            SymbolKind.FN,
            SymbolKind.MF,
            SymbolKind.DF,
        ):
            return True
    if tok.kind == TokenKind.RBKT:
        lbkt = _find_matching_open(tokens, hi - 1)
        if lbkt - 1 >= lo and (
            tokens[lbkt - 1].kind == TokenKind.OP
            or tokens[lbkt - 1].kind in _SLASH_KINDS
        ):
            return True
    # Array E1 immediately preceded by a dyadic operator (∘, ⍤, ⍣): e.g. `% J 2`, `+/ J@: 1`
    if tok.kind != TokenKind.RPAR:
        e1_s = _find_e1_start(tokens, lo, hi)
        if (
            e1_s is not None
            and e1_s - 1 >= lo
            and tokens[e1_s - 1].kind in _ARRAY_RIGHT_DYADIC_OPS
        ):
            return True
    return False


def _eval_axis_spec(
    tokens: List[Token],
    lbkt: int,
    rbkt: int,
    env: Env,
    lex_scope: Optional[LexicalScope],
) -> AplValue:
    if lbkt + 1 >= rbkt:
        raise AplSyntaxError("empty axis specifier '[]'")
    segs = _split_top_level_semis(tokens, lbkt + 1, rbkt)
    if len(segs) != 1:
        raise AplSyntaxError("axis specifier cannot contain ';'")
    axis_val, _ = _eval_slice_in_scope(tokens, lbkt + 1, rbkt, env, lex_scope)
    if not isinstance(axis_val, AplValue):
        raise AplValueError("axis specifier returned no value")
    return axis_val


def _parse_derived_fn(
    tokens: List[Token],
    lo: int,
    hi: int,
    env: Env,
    lex_scope: Optional[LexicalScope],
    *,
    pre_eval: Optional[Tuple[int, Any]] = None,
) -> Optional[Tuple[int, AplCallable]]:
    """Parse the longest derived function ending at `hi` (exclusive) within tokens[lo:hi].

    Enforces left-to-right operator associativity (long left scope, short right scope)
    and never double-evaluates parenthesized sub-expressions.
    """
    if hi <= lo:
        return None

    r_start: int
    r_obj: Any

    if pre_eval is not None:
        r_start, r_obj = pre_eval
    else:
        tok = tokens[hi - 1]

        # Monadic operator: commute / selfie / constant (`⍨` / `~@:`)
        if tok.kind == TokenKind.COMMUTE:
            left_fn = _parse_derived_fn(tokens, lo, hi - 1, env, lex_scope)
            if left_fn is not None:
                return left_fn[0], CommuteFunc(left_fn[1])
            e1_s = _find_e1_start(tokens, lo, hi - 1)
            if e1_s is not None and _can_end_e1(tokens, hi - 2, lo, env, lex_scope):
                val, _ = _eval_slice_in_scope(tokens, e1_s, hi - 1, env, lex_scope)
                if isinstance(val, AplCallable):
                    return e1_s, CommuteFunc(val)
                if isinstance(val, AplValue):
                    return e1_s, ConstantFunc(val)
            raise AplSyntaxError("commute operator (~@:) requires left operand")

        # Monadic operator: reduce / scan (`/`, `⌿`, `\`, `⍀`), with optional `[axis]`
        slash_idx: Optional[int] = None
        slash_axis_bounds: Optional[Tuple[int, int]] = None
        if tok.kind in _SLASH_KINDS:
            slash_idx = hi - 1
        elif tok.kind == TokenKind.RBKT:
            lbkt = _find_matching_open(tokens, hi - 1)
            if lbkt - 1 >= lo and tokens[lbkt - 1].kind in _SLASH_KINDS:
                slash_idx = lbkt - 1
                slash_axis_bounds = (lbkt, hi - 1)

        if slash_idx is not None:
            if slash_idx <= lo:
                return None
            # Reject plain array left operand (compress/expand) without evaluating it
            prev_tok = tokens[slash_idx - 1]
            if prev_tok.kind != TokenKind.RPAR:
                is_plain_array = (
                    prev_tok.kind
                    in (TokenKind.VALUE, TokenKind.QVAR, TokenKind.QUAD, TokenKind.QQUAD)
                    or (
                        prev_tok.kind == TokenKind.IDENT
                        and (
                            (ent := _lookup_symbol(str(prev_tok.value), env, lex_scope))
                            is None
                            or ent.kind in (SymbolKind.LV, SymbolKind.NF, SymbolKind.LBL)
                        )
                    )
                    or (
                        prev_tok.kind == TokenKind.RBKT
                        and (lb := _find_matching_open(tokens, slash_idx - 1)) - 1 >= lo
                        and tokens[lb - 1].kind != TokenKind.OP
                        and tokens[lb - 1].kind not in _SLASH_KINDS
                    )
                )
                if is_plain_array:
                    e1_s = _find_e1_start(tokens, lo, slash_idx)
                    if not (
                        e1_s is not None
                        and e1_s - 1 >= lo
                        and tokens[e1_s - 1].kind in _ARRAY_RIGHT_DYADIC_OPS
                    ):
                        return None

            axis_val: Optional[AplValue] = None
            if slash_axis_bounds is not None:
                axis_val = _eval_axis_spec(
                    tokens, slash_axis_bounds[0], slash_axis_bounds[1], env, lex_scope
                )
            left_fn = _parse_derived_fn(tokens, lo, slash_idx, env, lex_scope)
            if left_fn is None:
                return None
            op_kind = tokens[slash_idx].kind
            is_slash = op_kind in (TokenKind.SLASH, TokenKind.SLASHBAR)
            default_axis = (
                0 if op_kind in (TokenKind.SLASHBAR, TokenKind.BSLASHBAR) else -1
            )
            derived: AplCallable = (
                DerivedReduce(left_fn[1], axis_val=axis_val, default_axis=default_axis)
                if is_slash
                else DerivedScan(left_fn[1], axis_val=axis_val, default_axis=default_axis)
            )
            return left_fn[0], derived

        # Simple F_atom or short array E1 right operand
        if tok.kind == TokenKind.OP:
            r_start = hi - 1
            r_obj = PrimitiveFunc(str(tok.value))
        elif tok.kind == TokenKind.RBKT:
            lbkt = _find_matching_open(tokens, hi - 1)
            if lbkt - 1 >= lo and tokens[lbkt - 1].kind == TokenKind.OP:
                axis_val = _eval_axis_spec(tokens, lbkt, hi - 1, env, lex_scope)
                r_start = lbkt - 1
                r_obj = PrimitiveFunc(str(tokens[lbkt - 1].value), axis_val=axis_val)
            else:
                # Could be an indexed array `a[i]` as right operand of ∘/⍤/⍣
                e1_s = _find_e1_start(tokens, lo, hi)
                if (
                    e1_s is None
                    or e1_s - 1 < lo
                    or tokens[e1_s - 1].kind not in _ARRAY_RIGHT_DYADIC_OPS
                ):
                    return None
                r_obj, _ = _eval_slice_in_scope(tokens, e1_s, hi, env, lex_scope)
                r_start = e1_s
        elif tok.kind == TokenKind.RBRACE:
            lbrace = _find_matching_open(tokens, hi - 1)
            if lbrace < lo:
                raise AplSyntaxError("unmatched '}'")
            r_start = lbrace
            r_obj = Dfn(
                body_tokens=tokens[lbrace + 1 : hi - 1],
                captured_scope=lex_scope,
            )
        elif tok.kind == TokenKind.DEL and lex_scope is not None:
            self_entry = lex_scope.lookup("∇")
            if self_entry is None or not isinstance(self_entry.value, AplCallable):
                return None
            r_start = hi - 1
            r_obj = self_entry.value
        elif tok.kind == TokenKind.IDENT:
            name = str(tok.value)
            entry = _lookup_symbol(name, env, lex_scope)
            if entry is not None and entry.kind == SymbolKind.FN:
                assert isinstance(entry.value, AplCallable)
                r_start = hi - 1
                r_obj = entry.value
            elif entry is not None and entry.kind in (SymbolKind.MF, SymbolKind.DF):
                assert isinstance(entry.value, (TradFunc, PyFunc))
                r_start = hi - 1
                r_obj = TradFuncAdapter(entry.value)
            else:
                # Variable / NF / LBL: only valid here as right operand of ∘/⍤/⍣
                if (
                    hi - 2 < lo
                    or tokens[hi - 2].kind not in _ARRAY_RIGHT_DYADIC_OPS
                ):
                    return None
                r_obj, _ = _eval_slice_in_scope(tokens, hi - 1, hi, env, lex_scope)
                r_start = hi - 1
        elif tok.kind == TokenKind.RPAR:
            lpar = _find_matching_open(tokens, hi - 1)
            if lpar < lo:
                raise AplSyntaxError("unmatched ')'")
            if lpar + 1 == hi - 1:
                raise AplSyntaxError("empty parentheses")
            r_obj, _ = _eval_slice_in_scope(tokens, lpar + 1, hi - 1, env, lex_scope)
            r_start = lpar
        else:
            # VALUE / QVAR / QUAD / QQUAD: only valid as right operand of ∘/⍤/⍣
            e1_s = _find_e1_start(tokens, lo, hi)
            if (
                e1_s is None
                or e1_s - 1 < lo
                or tokens[e1_s - 1].kind not in _ARRAY_RIGHT_DYADIC_OPS
            ):
                return None
            r_obj, _ = _eval_slice_in_scope(tokens, e1_s, hi, env, lex_scope)
            r_start = e1_s

    # Step B: check for a dyadic operator immediately to the left of r_start
    if r_start - 1 >= lo and tokens[r_start - 1].kind in _DYADIC_OPERATORS:
        dop_idx = r_start - 1
        dop_kind = tokens[dop_idx].kind

        if dop_kind == TokenKind.DOT:
            if not isinstance(r_obj, AplCallable):
                raise AplSyntaxError("right operand of '.' must be a function")
            if dop_idx - 1 < lo:
                raise AplSyntaxError("incomplete product operator '.'")
            if tokens[dop_idx - 1].kind == TokenKind.JOT:
                return dop_idx - 1, DerivedOuter(r_obj)
            left_fn = _parse_derived_fn(tokens, lo, dop_idx, env, lex_scope)
            if left_fn is None:
                raise AplSyntaxError("left operand of '.' must be a function")
            return left_fn[0], DerivedInner(left_fn[1], r_obj)

        if dop_kind == TokenKind.JOT:
            if isinstance(r_obj, AplValue):
                left_fn = _parse_derived_fn(tokens, lo, dop_idx, env, lex_scope)
                if left_fn is None:
                    raise AplSyntaxError(
                        "left operand of bind (J / ∘) must be a function"
                    )
                return left_fn[0], BindFunc(left_fn[1], right_val=r_obj)
            if not isinstance(r_obj, AplCallable):
                raise AplSyntaxError("invalid right operand for bind/beside (J / ∘)")

            # Right operand is a function: left operand may be a function (beside) or array (bind)
            if dop_idx - 1 >= lo and tokens[dop_idx - 1].kind == TokenKind.RPAR:
                lpar = _find_matching_open(tokens, dop_idx - 1)
                if lpar < lo:
                    raise AplSyntaxError("unmatched ')'")
                l_obj, _ = _eval_slice_in_scope(
                    tokens, lpar + 1, dop_idx - 1, env, lex_scope
                )
                if isinstance(l_obj, AplCallable) or (
                    isinstance(l_obj, AplValue)
                    and lpar - 1 >= lo
                    and tokens[lpar - 1].kind in _ARRAY_RIGHT_DYADIC_OPS
                ):
                    left_fn = _parse_derived_fn(
                        tokens, lo, dop_idx, env, lex_scope, pre_eval=(lpar, l_obj)
                    )
                    assert left_fn is not None
                    return left_fn[0], BesideFunc(left_fn[1], r_obj)
                if isinstance(l_obj, AplValue):
                    return lpar, BindFunc(r_obj, left_val=l_obj)
                raise AplSyntaxError("invalid left operand for bind/beside (J / ∘)")

            left_fn = _parse_derived_fn(tokens, lo, dop_idx, env, lex_scope)
            if left_fn is not None:
                return left_fn[0], BesideFunc(left_fn[1], r_obj)
            e1_s = _find_e1_start(tokens, lo, dop_idx)
            if e1_s is None:
                raise AplSyntaxError("missing left operand for bind/beside (J / ∘)")
            l_val, _ = _eval_slice_in_scope(tokens, e1_s, dop_idx, env, lex_scope)
            if not isinstance(l_val, AplValue):
                raise AplSyntaxError("invalid left operand for bind (J / ∘)")
            return e1_s, BindFunc(r_obj, left_val=l_val)

        if dop_kind == TokenKind.RANK:
            left_fn = _parse_derived_fn(tokens, lo, dop_idx, env, lex_scope)
            if left_fn is None:
                raise AplSyntaxError("left operand of rank (J@: / ⍤) must be a function")
            if isinstance(r_obj, AplValue):
                return left_fn[0], RankFunc(left_fn[1], r_obj)
            if isinstance(r_obj, AplCallable):
                return left_fn[0], AtopTrain(left_fn[1], r_obj)
            raise AplSyntaxError("invalid right operand for rank (J@: / ⍤)")

        if dop_kind == TokenKind.POWER:
            left_fn = _parse_derived_fn(tokens, lo, dop_idx, env, lex_scope)
            if left_fn is None:
                raise AplSyntaxError("left operand of power (*@: / ⍣) must be a function")
            if isinstance(r_obj, (AplValue, AplCallable)):
                return left_fn[0], PowerFunc(left_fn[1], r_obj)
            raise AplSyntaxError("invalid right operand for power (*@: / ⍣)")

    if isinstance(r_obj, AplCallable):
        return r_start, r_obj
    return None


def _eval_fn_or_train(
    tokens: List[Token],
    lo: int,
    hi: int,
    env: Env,
    lex_scope: Optional[LexicalScope],
    *,
    pre_eval: Optional[Tuple[int, Any]] = None,
) -> Tuple[AplCallable, bool]:
    """Evaluate a standalone function, derived operator, tacit train, or fn assignment."""
    first = _parse_derived_fn(tokens, lo, hi, env, lex_scope, pre_eval=pre_eval)
    if first is None:
        raise AplSyntaxError("invalid function expression")

    i, first_fn = first
    terms_rtl: List[AplCallable | AplValue] = [first_fn]
    last_was_assign = False

    while i > lo:
        tok = tokens[i - 1]

        if tok.kind == TokenKind.ASSIGN:
            if i - 2 < lo or tokens[i - 2].kind != TokenKind.IDENT:
                raise AplSyntaxError("function assignment target must be an identifier")
            fn_val = build_train(list(reversed(terms_rtl)))
            _assign_symbol(str(tokens[i - 2].value), fn_val, env, lex_scope)
            terms_rtl = [fn_val]
            i -= 2
            last_was_assign = True
            continue

        if tok.kind == TokenKind.RPAR:
            lpar = _find_matching_open(tokens, i - 1)
            if lpar < lo:
                raise AplSyntaxError("unmatched ')'")
            if lpar + 1 == i - 1:
                raise AplSyntaxError("empty parentheses")
            inner_obj, _ = _eval_slice_in_scope(tokens, lpar + 1, i - 1, env, lex_scope)
            derived = _parse_derived_fn(
                tokens, lo, i, env, lex_scope, pre_eval=(lpar, inner_obj)
            )
            if derived is not None:
                i, fn_tine = derived
                terms_rtl.append(fn_tine)
            elif isinstance(inner_obj, AplValue):
                i = lpar
                terms_rtl.append(inner_obj)
            else:
                raise AplSyntaxError("invalid tine in function train")
            last_was_assign = False
            continue

        derived = _parse_derived_fn(tokens, lo, i, env, lex_scope)
        if derived is not None:
            i, fn_tine = derived
            terms_rtl.append(fn_tine)
            last_was_assign = False
            continue

        e1_s = _find_e1_start(tokens, lo, i)
        if e1_s is not None:
            val_tine, _ = _eval_slice_in_scope(tokens, e1_s, i, env, lex_scope)
            if isinstance(val_tine, AplValue):
                i = e1_s
                terms_rtl.append(val_tine)
                last_was_assign = False
                continue

        raise AplSyntaxError(f"unexpected token {tok.value!r} in function expression")

    return build_train(list(reversed(terms_rtl))), last_was_assign


# ---------------------------------------------------------------------------
# Explicit ExprMachine tasks (zero Python recursion for nested exprs & TradFuncs)
# ---------------------------------------------------------------------------


@dataclass
class _StatementTask:
    tokens: List[Token]
    is_execute: bool = False  # True when pushed by monadic ⍎ (B@J)
    stage: str = "START"
    diamonds: List[Tuple[int, int]] = field(default_factory=list)
    dia_idx: int = 0
    segments: List[Tuple[int, int]] = field(default_factory=list)
    seg_idx: int = 0
    parts: List[str] = field(default_factory=list)
    last_val: Any = None


@dataclass
class _SliceTask:
    tokens: List[Token]
    lo: int
    hi: int
    i: int = 0
    val: Any = None
    last_was_assign: bool = False
    stage: str = "START"
    pending: Any = None


@dataclass
class _E1Task:
    tokens: List[Token]
    lo: int
    hi: int
    stage: str = "START"
    lbkt_idx: int = 0
    slots: List[Optional[AplValue]] = field(default_factory=list)


@dataclass
class _E2Task:
    tokens: List[Token]
    lo: int
    hi: int
    stage: str = "START"
    lpar_idx: int = 0


@dataclass
class _IndexSlotsTask:
    tokens: List[Token]
    segs: List[Tuple[int, int]]
    cur_idx: int
    results: List[Optional[AplValue]]
    waiting: bool = False


class ExprMachine:
    """Explicit stack-based expression state machine stored per Frame (or Dfn call)."""

    __slots__ = ("stack", "delivered", "lex_scope")

    def __init__(
        self, root_task: Any, *, lex_scope: Optional[LexicalScope] = None
    ) -> None:
        self.stack: List[Any] = [root_task]
        self.delivered: Any = None
        self.lex_scope: Optional[LexicalScope] = lex_scope

    def receive_call_return(self, ret_val: Optional[AplValue]) -> None:
        """Deliver a returning TradFunc's result to the waiting task."""
        self.delivered = (ret_val,)

    def step(self, env: Env) -> Any:
        """Advance the state machine until it finishes or requests a TradFunc call.

        Returns:
            _CallRequest  — trampoline must push a TradFunc Frame
            _StmtDone     — root statement finished
            _BranchDone   — root branch statement finished
        """
        while self.stack:
            task = self.stack[-1]

            if isinstance(task, _StatementTask):
                sig = self._step_statement(task, env)
                if sig is not None:
                    return sig
            elif isinstance(task, _SliceTask):
                sig = self._step_slice(task, env)
                if sig is not None:
                    return sig
            elif isinstance(task, _E1Task):
                self._step_e1(task, env)
            elif isinstance(task, _E2Task):
                sig = self._step_e2(task, env)
                if sig is not None:
                    return sig
            elif isinstance(task, _IndexSlotsTask):
                self._step_index_slots(task, env)
            else:
                raise RuntimeError(f"unknown ExprMachine task {task!r}")

        val, last_was_assign = self.delivered
        self.delivered = None
        return _SliceDone(value=val, last_was_assign=last_was_assign)

    # ------------------------------------------------------------------
    # _StatementTask (supports top-level ⋄ / <@> diamond statement chains)
    # ------------------------------------------------------------------

    def _start_diamond_clause(self, task: _StatementTask) -> Any:
        tokens = task.tokens
        while task.dia_idx < len(task.diamonds):
            d_lo, d_hi = task.diamonds[task.dia_idx]
            if d_lo >= d_hi:
                task.dia_idx += 1
                continue
            # Branch statement: `->` or `-> expr`
            if tokens[d_lo].kind == TokenKind.BRANCH:
                if task.is_execute:
                    raise AplSyntaxError("branch not supported inside execute (B@J)")
                if d_lo + 1 == d_hi:
                    self.stack.pop()
                    return _BranchDone(target_line=0)
                task.stage = "AFTER_BRANCH"
                self.stack.append(_SliceTask(tokens=tokens, lo=d_lo + 1, hi=d_hi))
                return None

            task.segments = _split_top_level_semis(tokens, d_lo, d_hi)
            if len(task.segments) == 1:
                lo, hi = task.segments[0]
                task.stage = "AFTER_SINGLE"
                self.stack.append(_SliceTask(tokens=tokens, lo=lo, hi=hi))
                return None

            task.seg_idx = 0
            task.parts = []
            lo, hi = task.segments[0]
            if lo >= hi:
                raise AplSyntaxError("empty expression in semicolon output")
            task.stage = "AFTER_SEMI_SEG"
            self.stack.append(_SliceTask(tokens=tokens, lo=lo, hi=hi))
            return None

        self.stack.pop()
        if task.is_execute:
            self.delivered = (task.last_val,)
            return None
        return _StmtDone(value=task.last_val, should_print=False)

    def _step_statement(self, task: _StatementTask, env: Env) -> Any:
        tokens = task.tokens

        if task.stage == "START":
            if not tokens:
                self.stack.pop()
                if task.is_execute:
                    self.delivered = (None,)
                    return None
                return _StmtDone(value=None, should_print=False)

            task.diamonds = _split_top_level_diamonds(tokens, 0, len(tokens))
            task.dia_idx = 0
            return self._start_diamond_clause(task)

        if task.stage == "AFTER_BRANCH":
            val, _ = self.delivered
            self.delivered = None
            if val is None:
                raise AplValueError("branch expression returned no value")
            if not isinstance(val, AplValue):
                raise AplDomainError("branch target must be numeric")
            if val.size == 0:
                # Empty vector branch is a no-op: continue to next diamond clause if any
                task.dia_idx += 1
                if task.dia_idx < len(task.diamonds):
                    return self._start_diamond_clause(task)
                self.stack.pop()
                return _BranchDone(target_line=None)
            val.require_numeric()
            target = fuzz_to_int(float(val.require_real(env.ct).ravel()[0]), env.ct)
            self.stack.pop()
            return _BranchDone(target_line=target)

        if task.stage == "AFTER_SINGLE":
            val, last_was_assign = self.delivered
            self.delivered = None
            task.last_val = val
            should_print = isinstance(val, AplValue) and (not last_was_assign)
            has_more = any(
                lo < hi for lo, hi in task.diamonds[task.dia_idx + 1 :]
            )
            if has_more:
                if should_print and not task.is_execute:
                    env.stdout.write(
                        format_value(val, pp=env.pp, pw=env.pw, plain=env.plain_output) + "\n"
                    )
                    env.stdout.flush()
                task.dia_idx += 1
                return self._start_diamond_clause(task)

            self.stack.pop()
            if task.is_execute:
                self.delivered = (val,)
                return None
            return _StmtDone(value=val, should_print=should_print)

        if task.stage == "AFTER_SEMI_SEG":
            val, _ = self.delivered
            self.delivered = None
            if not isinstance(val, AplValue):
                raise AplValueError("expression returned no value")
            task.parts.append(
                format_value(val, pp=env.pp, pw=env.pw, plain=env.plain_output)
            )
            task.last_val = val
            task.seg_idx += 1
            if task.seg_idx < len(task.segments):
                lo, hi = task.segments[task.seg_idx]
                if lo >= hi:
                    raise AplSyntaxError("empty expression in semicolon output")
                self.stack.append(_SliceTask(tokens=tokens, lo=lo, hi=hi))
                return None

            env.stdout.write("".join(task.parts) + "\n")
            env.stdout.flush()
            has_more = any(
                lo < hi for lo, hi in task.diamonds[task.dia_idx + 1 :]
            )
            if has_more:
                task.dia_idx += 1
                return self._start_diamond_clause(task)
            self.stack.pop()
            if task.is_execute:
                self.delivered = (task.last_val,)
                return None
            return _StmtDone(value=task.last_val, should_print=False)

        raise RuntimeError(f"bad _StatementTask stage {task.stage!r}")

    # ------------------------------------------------------------------
    # _SliceTask
    # ------------------------------------------------------------------

    def _step_slice(self, task: _SliceTask, env: Env) -> Any:
        tokens = task.tokens

        if task.stage == "START":
            if task.lo >= task.hi:
                raise AplSyntaxError("empty expression")
            if _starts_function_mode(tokens, task.lo, task.hi, env, self.lex_scope):
                fn_val, last_was_assign = _eval_fn_or_train(
                    tokens, task.lo, task.hi, env, self.lex_scope
                )
                self.stack.pop()
                self.delivered = (fn_val, last_was_assign)
                return None
            task.stage = "AFTER_RHS_E1"
            self.stack.append(_E1Task(tokens=tokens, lo=task.lo, hi=task.hi))
            return None

        if task.stage == "AFTER_RHS_E1":
            new_i, val = self.delivered
            self.delivered = None
            if isinstance(val, AplCallable) or (
                isinstance(val, AplValue)
                and new_i - 1 >= task.lo
                and tokens[new_i - 1].kind in _ARRAY_RIGHT_DYADIC_OPS
            ):
                fn_val, last_was_assign = _eval_fn_or_train(
                    tokens,
                    task.lo,
                    task.hi,
                    env,
                    self.lex_scope,
                    pre_eval=(new_i, val),
                )
                self.stack.pop()
                self.delivered = (fn_val, last_was_assign)
                return None
            task.i = new_i
            task.val = val
            task.last_was_assign = False
            task.stage = "LOOP"

        elif task.stage == "AFTER_INDEX_ASSIGN":
            (slots,) = self.delivered
            self.delivered = None
            var_name, next_i = task.pending
            task.pending = None
            entry = _lookup_symbol(var_name, env, self.lex_scope)
            if entry is None or entry.kind != SymbolKind.LV or not isinstance(entry.value, AplValue):
                raise AplValueError(f"undefined variable '{var_name}'")
            assert isinstance(task.val, AplValue)
            updated = _apply_index_write(entry.value, slots, task.val, env)
            _assign_symbol(var_name, updated, env, self.lex_scope)
            task.i = next_i
            task.last_was_assign = True
            task.stage = "LOOP"

        elif task.stage == "AFTER_MOD_INDEX_ASSIGN":
            (slots,) = self.delivered
            self.delivered = None
            var_name, next_i, mod_op = task.pending
            task.pending = None
            entry = _lookup_symbol(var_name, env, self.lex_scope)
            if entry is None or entry.kind != SymbolKind.LV or not isinstance(entry.value, AplValue):
                raise AplValueError(f"undefined variable '{var_name}'")
            assert isinstance(task.val, AplValue)
            cur_slice = _apply_index_read(entry.value, slots, env)
            new_slice = _apply_mod_assign_op(mod_op, cur_slice, task.val, env)
            updated = _apply_index_write(entry.value, slots, new_slice, env)
            _assign_symbol(var_name, updated, env, self.lex_scope)
            task.val = new_slice
            task.i = next_i
            task.last_was_assign = True
            task.stage = "LOOP"

        elif task.stage == "AFTER_TRADFUNC_CALL":
            (ret_val,) = self.delivered
            self.delivered = None
            task.val = ret_val
            task.stage = "LOOP"

        elif task.stage == "AFTER_DF_LHS":
            new_i, lhs = self.delivered
            self.delivered = None
            if not isinstance(lhs, AplValue):
                raise AplValueError("left operand returned no value")
            fn_obj, rhs_val = task.pending
            task.pending = None
            task.i = new_i
            task.last_was_assign = False
            if isinstance(fn_obj, PyFunc):
                task.val = _call_pyfunc(fn_obj, (lhs, rhs_val))
                task.stage = "LOOP"
            elif isinstance(fn_obj, AplCallable):
                task.val = fn_obj.call(env, lhs, rhs_val)
                task.stage = "LOOP"
            else:
                assert isinstance(fn_obj, TradFunc)
                task.stage = "AFTER_TRADFUNC_CALL"
                return _CallRequest(func=fn_obj, left_val=lhs, right_val=rhs_val)

        elif task.stage == "AFTER_QFUNC_LHS":
            new_i, lhs = self.delivered
            self.delivered = None
            if lhs is None:
                raise AplValueError("left operand returned no value")
            fn, rhs_val = task.pending
            task.pending = None
            task.val = fn(env, lhs, rhs_val)
            task.i = new_i
            task.last_was_assign = False
            task.stage = "LOOP"

        elif task.stage == "AFTER_AXIS":
            axis_val, _ = self.delivered
            self.delivered = None
            if axis_val is None:
                raise AplValueError("axis specifier returned no value")
            op_idx = task.pending
            task.pending = None
            op_tok = tokens[op_idx]
            assert task.val is not None
            if op_tok.kind in _SLASH_KINDS:
                self._dispatch_slash_or_bslash(task, op_tok.kind, op_idx, axis_val, env)
                return None
            if op_tok.kind == TokenKind.OP:
                if op_idx - 1 >= task.lo and tokens[op_idx - 1].kind in _DYADIC_OPERATORS:
                    derived = _parse_derived_fn(
                        tokens,
                        task.lo,
                        task.i,
                        env,
                        self.lex_scope,
                        pre_eval=(op_idx, PrimitiveFunc(str(op_tok.value), axis_val=axis_val)),
                    )
                    if derived is not None:
                        self._apply_callable_in_slice(task, derived[0], derived[1], env)
                        return None
                self._dispatch_op(task, str(op_tok.value), op_idx, axis_val, env)
                return None
            raise AplSyntaxError(
                f"axis specifier not allowed on {op_tok.value!r} at column {op_tok.pos}"
            )

        elif task.stage == "AFTER_OP_LHS":
            new_i, lhs = self.delivered
            self.delivered = None
            if not isinstance(lhs, AplValue):
                raise AplSyntaxError("left operand must be an array value")
            apply_fn = task.pending
            task.pending = None
            task.val = apply_fn(lhs)
            task.i = new_i
            task.last_was_assign = False
            task.stage = "LOOP"

        elif task.stage == "AFTER_EXECUTE":
            (exec_val,) = self.delivered
            self.delivered = None
            task.val = exec_val
            task.last_was_assign = False
            task.stage = "LOOP"

        # Now run LOOP step(s)
        while task.stage == "LOOP":
            if task.i <= task.lo:
                self.stack.pop()
                self.delivered = (task.val, task.last_was_assign)
                return None

            if task.val is None:
                raise AplValueError("expression returned no value")

            tok = tokens[task.i - 1]

            # 1. Assignment & Modified Assignment (`a { v`, `a +{ v`, `a[i] +{ v`)
            if tok.kind == TokenKind.ASSIGN:
                if task.i - 2 < task.lo:
                    raise AplSyntaxError("missing assignment target")
                target = tokens[task.i - 2]

                # Modified assignment: `<var> <op> ← val` or `<var>[i] <op> ← val`
                if target.kind == TokenKind.OP and task.i - 3 >= task.lo:
                    mod_op = str(target.value)
                    lhs_target = tokens[task.i - 3]
                    if lhs_target.kind == TokenKind.IDENT:
                        var_name = str(lhs_target.value)
                        cur_entry = _lookup_symbol(var_name, env, self.lex_scope)
                        if (
                            cur_entry is None
                            or cur_entry.kind != SymbolKind.LV
                            or not isinstance(cur_entry.value, AplValue)
                        ):
                            raise AplValueError(f"undefined variable '{var_name}'")
                        if not isinstance(task.val, AplValue):
                            raise AplDomainError("modified assignment requires array value")
                        new_val = _apply_mod_assign_op(mod_op, cur_entry.value, task.val, env)
                        task.val = _assign_symbol(var_name, new_val, env, self.lex_scope)
                        task.i -= 3
                        task.last_was_assign = True
                        continue
                    if lhs_target.kind == TokenKind.RBKT:
                        lbkt_idx = _find_matching_open(tokens, task.i - 3)
                        if lbkt_idx - 1 < task.lo or tokens[lbkt_idx - 1].kind != TokenKind.IDENT:
                            raise AplSyntaxError("indexed assignment target must be a variable name")
                        var_name = str(tokens[lbkt_idx - 1].value)
                        segs = _split_top_level_semis(tokens, lbkt_idx + 1, task.i - 3)
                        task.pending = (var_name, lbkt_idx - 1, mod_op)
                        task.stage = "AFTER_MOD_INDEX_ASSIGN"
                        self.stack.append(
                            _IndexSlotsTask(
                                tokens=tokens,
                                segs=segs,
                                cur_idx=len(segs) - 1,
                                results=[None] * len(segs),
                            )
                        )
                        return None

                if target.kind == TokenKind.IDENT:
                    task.val = _assign_symbol(str(target.value), task.val, env, self.lex_scope)
                    task.i -= 2
                    task.last_was_assign = True
                    continue
                if target.kind == TokenKind.RBKT:
                    lbkt_idx = _find_matching_open(tokens, task.i - 2)
                    if lbkt_idx - 1 < task.lo or tokens[lbkt_idx - 1].kind != TokenKind.IDENT:
                        raise AplSyntaxError("indexed assignment target must be a variable name")
                    var_name = str(tokens[lbkt_idx - 1].value)
                    segs = _split_top_level_semis(tokens, lbkt_idx + 1, task.i - 2)
                    task.pending = (var_name, lbkt_idx - 1)
                    task.stage = "AFTER_INDEX_ASSIGN"
                    self.stack.append(
                        _IndexSlotsTask(
                            tokens=tokens,
                            segs=segs,
                            cur_idx=len(segs) - 1,
                            results=[None] * len(segs),
                        )
                    )
                    return None
                if target.kind == TokenKind.QUAD:
                    if not isinstance(task.val, AplValue):
                        raise AplDomainError("cannot print function to quad")
                    env.stdout.write(
                        format_value(task.val, pp=env.pp, pw=env.pw, plain=env.plain_output) + "\n"
                    )
                    env.stdout.flush()
                    task.i -= 2
                    task.last_was_assign = True
                    continue
                if target.kind == TokenKind.QVAR:
                    if not isinstance(task.val, AplValue):
                        raise AplDomainError("quad variable requires array value")
                    _write_qvar(str(target.value), task.val, env)
                    task.i -= 2
                    task.last_was_assign = True
                    continue
                if target.kind == TokenKind.QQUAD:
                    if not isinstance(task.val, AplValue) or not task.val.is_char:
                        raise AplDomainError("assign value not character")
                    if task.val.rank > 1:
                        raise AplRankError("rank of assign value too large")
                    if env.quote_quad_prompt != "":
                        raise AplLimitError("quote quad prompt not empty")
                    text = "".join(task.val.arr.ravel().tolist())
                    if len(text) > 40:
                        raise AplLimitError("assign value too long")
                    env.quote_quad_prompt = text
                    task.i -= 2
                    task.last_was_assign = True
                    continue
                raise AplSyntaxError(f"invalid assignment target at column {target.pos}")

            # 1b. Commute / selfie operator (`~@:` / `⍨`) applied to RHS value
            if tok.kind == TokenKind.COMMUTE:
                derived = _parse_derived_fn(tokens, task.lo, task.i, env, self.lex_scope)
                if derived is None:
                    raise AplSyntaxError("invalid commute (~@:) expression")
                self._apply_callable_in_slice(task, derived[0], derived[1], env)
                if task.stage != "LOOP":
                    return None
                continue

            # 1c. Parenthesized function / train OR parenthesized right operand of ∘/⍤/⍣
            if tok.kind == TokenKind.RPAR:
                lpar_idx = _find_matching_open(tokens, task.i - 1)
                if lpar_idx < task.lo:
                    raise AplSyntaxError("unmatched ')'")
                if lpar_idx + 1 == task.i - 1:
                    raise AplSyntaxError("empty parentheses")
                inner_obj, _ = _eval_slice_in_scope(
                    tokens, lpar_idx + 1, task.i - 1, env, self.lex_scope
                )
                derived = _parse_derived_fn(
                    tokens,
                    task.lo,
                    task.i,
                    env,
                    self.lex_scope,
                    pre_eval=(lpar_idx, inner_obj),
                )
                if derived is None:
                    raise AplSyntaxError(
                        f"unexpected expression before operand at column {tok.pos}"
                    )
                self._apply_callable_in_slice(task, derived[0], derived[1], env)
                if task.stage != "LOOP":
                    return None
                continue

            # 1d. Inline Dfn (possibly right operand of ∘/⍤/⍣/.) applied to RHS value
            if tok.kind == TokenKind.RBRACE:
                derived = _parse_derived_fn(tokens, task.lo, task.i, env, self.lex_scope)
                if derived is None:
                    raise AplSyntaxError("invalid dfn expression")
                self._apply_callable_in_slice(task, derived[0], derived[1], env)
                if task.stage != "LOOP":
                    return None
                continue

            # 1e. Self-recursion inside a dfn (`G` / `∇`)
            if tok.kind == TokenKind.DEL and self.lex_scope is not None:
                derived = _parse_derived_fn(tokens, task.lo, task.i, env, self.lex_scope)
                if derived is None:
                    raise AplSyntaxError("del self-reference only valid inside a dfn")
                self._apply_callable_in_slice(task, derived[0], derived[1], env)
                if task.stage != "LOOP":
                    return None
                continue

            # 2. Live identifier lookup (MF, DF, ambivalent FN, or right operand of ∘/⍤/⍣/.)
            if tok.kind == TokenKind.IDENT:
                if (
                    task.i - 2 >= task.lo
                    and tokens[task.i - 2].kind in _DYADIC_OPERATORS
                ):
                    derived = _parse_derived_fn(
                        tokens, task.lo, task.i, env, self.lex_scope
                    )
                    if derived is not None:
                        self._apply_callable_in_slice(task, derived[0], derived[1], env)
                        if task.stage != "LOOP":
                            return None
                        continue

                name = str(tok.value)
                entry = _lookup_symbol(name, env, self.lex_scope)
                if entry is None:
                    raise AplValueError(f"undefined symbol '{name}'")
                if entry.kind == SymbolKind.FN:
                    assert isinstance(entry.value, AplCallable)
                    self._apply_callable_in_slice(task, task.i - 1, entry.value, env)
                    if task.stage != "LOOP":
                        return None
                    continue
                if entry.kind == SymbolKind.MF:
                    fn_obj = entry.value
                    task.i -= 1
                    task.last_was_assign = False
                    if isinstance(fn_obj, PyFunc):
                        task.val = _call_pyfunc(fn_obj, (task.val,))
                        continue
                    assert isinstance(fn_obj, TradFunc)
                    task.stage = "AFTER_TRADFUNC_CALL"
                    return _CallRequest(func=fn_obj, left_val=None, right_val=task.val)
                if entry.kind == SymbolKind.DF:
                    fn_obj = entry.value
                    assert isinstance(fn_obj, (TradFunc, PyFunc))
                    task.pending = (fn_obj, task.val)
                    task.stage = "AFTER_DF_LHS"
                    self.stack.append(_E1Task(tokens=tokens, lo=task.lo, hi=task.i - 1))
                    return None
                raise AplSyntaxError(f"unexpected identifier '{name}' at column {tok.pos}")

            # 3. Pluggable quad function
            if tok.kind == TokenKind.QFUNC:
                qname = str(tok.value)
                qentry = env.quad_funcs.get(qname)
                if qentry is None:
                    raise AplDomainError(f"quad function L{qname} is not implemented")
                valence, fn = qentry
                if valence == 1:
                    task.val = fn(env, task.val)
                    task.i -= 1
                    task.last_was_assign = False
                    continue
                if valence == 2:
                    task.pending = (fn, task.val)
                    task.stage = "AFTER_QFUNC_LHS"
                    self.stack.append(_E1Task(tokens=tokens, lo=task.lo, hi=task.i - 1))
                    return None
                raise AplDomainError(f"invalid quad function valence for L{qname}")

            # 4. Axis specifier `[k]` OR indexed array right operand `a[i]` of ∘/⍤/⍣
            if tok.kind == TokenKind.RBKT:
                lbkt_idx = _find_matching_open(tokens, task.i - 1)
                if lbkt_idx - 1 < task.lo:
                    raise AplSyntaxError("misplaced axis specifier '[...]'")
                if (
                    tokens[lbkt_idx - 1].kind != TokenKind.OP
                    and tokens[lbkt_idx - 1].kind not in _SLASH_KINDS
                ):
                    e1_s = _find_e1_start(tokens, task.lo, task.i)
                    if (
                        e1_s is not None
                        and e1_s - 1 >= task.lo
                        and tokens[e1_s - 1].kind in _ARRAY_RIGHT_DYADIC_OPS
                    ):
                        derived = _parse_derived_fn(
                            tokens, task.lo, task.i, env, self.lex_scope
                        )
                        if derived is not None:
                            self._apply_callable_in_slice(
                                task, derived[0], derived[1], env
                            )
                            if task.stage != "LOOP":
                                return None
                            continue
                if lbkt_idx + 1 >= task.i - 1:
                    raise AplSyntaxError("empty axis specifier '[]'")
                segs = _split_top_level_semis(tokens, lbkt_idx + 1, task.i - 1)
                if len(segs) != 1:
                    raise AplSyntaxError("axis specifier cannot contain ';'")
                task.pending = lbkt_idx - 1
                task.stage = "AFTER_AXIS"
                self.stack.append(_SliceTask(tokens=tokens, lo=lbkt_idx + 1, hi=task.i - 1))
                return None

            # 5. Slash / backslash operators
            if tok.kind in _SLASH_KINDS:
                self._dispatch_slash_or_bslash(task, tok.kind, task.i - 1, None, env)
                if task.stage != "LOOP":
                    return None
                continue

            # 6. Primitive operator (or right operand of ./∘/⍤/⍣)
            if tok.kind == TokenKind.OP:
                if (
                    task.i - 2 >= task.lo
                    and tokens[task.i - 2].kind in _DYADIC_OPERATORS
                ):
                    derived = _parse_derived_fn(
                        tokens, task.lo, task.i, env, self.lex_scope
                    )
                    if derived is not None:
                        self._apply_callable_in_slice(task, derived[0], derived[1], env)
                        if task.stage != "LOOP":
                            return None
                        continue
                self._dispatch_op(task, str(tok.value), task.i - 1, None, env)
                if task.stage != "LOOP":
                    return None
                continue

            # 7. Array literal / quad var right operand of ∘/⍤/⍣ (e.g., `+/ J@: 1 m`, `% J 2 x`)
            if tok.kind in (
                TokenKind.VALUE,
                TokenKind.QVAR,
                TokenKind.QUAD,
                TokenKind.QQUAD,
            ):
                if (
                    task.i - 2 >= task.lo
                    and tokens[task.i - 2].kind in _ARRAY_RIGHT_DYADIC_OPS
                ):
                    derived = _parse_derived_fn(
                        tokens, task.lo, task.i, env, self.lex_scope
                    )
                    if derived is not None:
                        self._apply_callable_in_slice(task, derived[0], derived[1], env)
                        if task.stage != "LOOP":
                            return None
                        continue

            raise AplSyntaxError(f"unexpected token {tok.value!r} at column {tok.pos}")

        return None

    def _apply_callable_in_slice(
        self,
        task: _SliceTask,
        fn_start: int,
        fn_obj: AplCallable,
        env: Env,
        *,
        allow_dyadic: bool = True,
    ) -> None:
        """Apply `fn_obj` starting at `fn_start` to `task.val` (dyadic if LHS e1 exists)."""
        if not isinstance(task.val, AplValue):
            raise AplSyntaxError("function expects array right operand")
        if allow_dyadic and _can_end_e1(
            task.tokens, fn_start - 1, task.lo, env, self.lex_scope
        ):
            task.pending = (fn_obj, task.val)
            task.stage = "AFTER_DF_LHS"
            self.stack.append(_E1Task(tokens=task.tokens, lo=task.lo, hi=fn_start))
            return
        task.val = fn_obj.call(env, None, task.val)
        task.i = fn_start
        task.last_was_assign = False
        task.stage = "LOOP"

    def _dispatch_slash_or_bslash(
        self,
        task: _SliceTask,
        op_kind: TokenKind,
        op_idx: int,
        axis_val: Optional[AplValue],
        env: Env,
    ) -> None:
        tokens = task.tokens
        assert task.val is not None
        rhs = task.val
        is_slash = op_kind in (TokenKind.SLASH, TokenKind.SLASHBAR)
        default_axis = 0 if op_kind in (TokenKind.SLASHBAR, TokenKind.BSLASHBAR) else -1

        # Handle parenthesized left operand once (could be compress mask OR derived fn)
        if op_idx - 1 >= task.lo and tokens[op_idx - 1].kind == TokenKind.RPAR:
            lpar = _find_matching_open(tokens, op_idx - 1)
            if lpar < task.lo:
                raise AplSyntaxError("unmatched ')'")
            if lpar + 1 == op_idx - 1:
                raise AplSyntaxError("empty parentheses")
            obj, _ = _eval_slice_in_scope(
                tokens, lpar + 1, op_idx - 1, env, self.lex_scope
            )
            if isinstance(obj, AplValue) and not (
                lpar - 1 >= task.lo
                and tokens[lpar - 1].kind in _ARRAY_RIGHT_DYADIC_OPS
            ):
                if is_slash:
                    task.val = apply_compress(
                        obj, rhs, axis_val=axis_val, default_axis=default_axis, env=env
                    )
                else:
                    task.val = apply_expand(
                        obj, rhs, axis_val=axis_val, default_axis=default_axis, env=env
                    )
                task.i = lpar
                task.last_was_assign = False
                task.stage = "LOOP"
                return
            left_fn = _parse_derived_fn(
                tokens, task.lo, op_idx, env, self.lex_scope, pre_eval=(lpar, obj)
            )
            if left_fn is None:
                raise AplSyntaxError(
                    f"invalid left operand for {tokens[op_idx].value!r}"
                )
            derived: AplCallable = (
                DerivedReduce(left_fn[1], axis_val=axis_val, default_axis=default_axis)
                if is_slash
                else DerivedScan(left_fn[1], axis_val=axis_val, default_axis=default_axis)
            )
            self._apply_callable_in_slice(
                task, left_fn[0], derived, env, allow_dyadic=is_slash
            )
            return

        # Check if left operand is a function / derived function (reduction or scan)
        if op_idx - 1 >= task.lo:
            left_fn = _parse_derived_fn(tokens, task.lo, op_idx, env, self.lex_scope)
            if left_fn is not None:
                derived = (
                    DerivedReduce(
                        left_fn[1], axis_val=axis_val, default_axis=default_axis
                    )
                    if is_slash
                    else DerivedScan(
                        left_fn[1], axis_val=axis_val, default_axis=default_axis
                    )
                )
                self._apply_callable_in_slice(
                    task, left_fn[0], derived, env, allow_dyadic=is_slash
                )
                return

        if not _can_end_e1(tokens, op_idx - 1, task.lo, env, self.lex_scope):
            raise AplSyntaxError(f"missing left operand for {tokens[op_idx].value!r}")

        def _apply(lhs: AplValue) -> AplValue:
            if is_slash:
                return apply_compress(
                    lhs, rhs, axis_val=axis_val, default_axis=default_axis, env=env
                )
            return apply_expand(
                lhs, rhs, axis_val=axis_val, default_axis=default_axis, env=env
            )

        task.pending = _apply
        task.stage = "AFTER_OP_LHS"
        self.stack.append(_E1Task(tokens=tokens, lo=task.lo, hi=op_idx))

    def _dispatch_op(
        self,
        task: _SliceTask,
        op_sym: str,
        op_idx: int,
        axis_val: Optional[AplValue],
        env: Env,
    ) -> None:
        tokens = task.tokens
        assert task.val is not None
        rhs = task.val

        # Inner / outer product
        if axis_val is None and op_idx - 1 >= task.lo and tokens[op_idx - 1].kind == TokenKind.DOT:
            if op_idx - 2 < task.lo:
                raise AplSyntaxError("incomplete product operator '.'")
            left_op_tok = tokens[op_idx - 2]
            if left_op_tok.kind == TokenKind.JOT:
                task.pending = lambda lhs: apply_outer_product(op_sym, lhs, rhs, env)
                task.stage = "AFTER_OP_LHS"
                self.stack.append(_E1Task(tokens=tokens, lo=task.lo, hi=op_idx - 2))
                return
            if left_op_tok.kind == TokenKind.OP:
                f_sym = str(left_op_tok.value)
                task.pending = lambda lhs: apply_inner_product(f_sym, op_sym, lhs, rhs, env)
                task.stage = "AFTER_OP_LHS"
                self.stack.append(_E1Task(tokens=tokens, lo=task.lo, hi=op_idx - 2))
                return
            raise AplSyntaxError(f"invalid left operand to '.' at column {left_op_tok.pos}")

        # Monadic execute `⍎` (runs inside this ExprMachine / trampoline!)
        if op_sym == "⍎":
            if axis_val is not None:
                raise AplSyntaxError("execute (B@J) does not accept an axis specifier")
            rhs.require_char()
            if rhs.rank > 1:
                raise AplRankError("execute argument must be a character scalar or vector")
            src = "".join(rhs.arr.ravel().tolist())
            sub_tokens = tokenize(src, arrow_assign=env.arrow_assign)
            task.i = op_idx
            task.stage = "AFTER_EXECUTE"
            self.stack.append(_StatementTask(tokens=sub_tokens, is_execute=True))
            return

        if op_sym in MONADIC_ONLY_OPS:
            task.val = _apply_primitive_monadic(op_sym, rhs, env, axis_val=axis_val)
            task.i = op_idx
            task.last_was_assign = False
            task.stage = "LOOP"
            return

        if op_sym in DYADIC_ONLY_OPS:
            if not _can_end_e1(tokens, op_idx - 1, task.lo, env, self.lex_scope):
                raise AplSyntaxError(f"operator {op_sym!r} requires a left operand")
            task.pending = lambda lhs: _apply_primitive_dyadic(
                op_sym, lhs, rhs, env, axis_val=axis_val
            )
            task.stage = "AFTER_OP_LHS"
            self.stack.append(_E1Task(tokens=tokens, lo=task.lo, hi=op_idx))
            return

        if op_sym in AMBIVALENT_OPS:
            if _can_end_e1(tokens, op_idx - 1, task.lo, env, self.lex_scope):
                task.pending = lambda lhs: _apply_primitive_dyadic(
                    op_sym, lhs, rhs, env, axis_val=axis_val
                )
                task.stage = "AFTER_OP_LHS"
                self.stack.append(_E1Task(tokens=tokens, lo=task.lo, hi=op_idx))
                return
            task.val = _apply_primitive_monadic(op_sym, rhs, env, axis_val=axis_val)
            task.i = op_idx
            task.last_was_assign = False
            task.stage = "LOOP"
            return

        raise AplSyntaxError(f"unknown operator {op_sym!r}")

    # ------------------------------------------------------------------
    # _E1Task
    # ------------------------------------------------------------------

    def _step_e1(self, task: _E1Task, env: Env) -> None:
        tokens = task.tokens
        if task.stage == "START":
            if task.hi <= task.lo:
                raise AplSyntaxError("missing operand")
            if tokens[task.hi - 1].kind == TokenKind.RBKT:
                lbkt_idx = _find_matching_open(tokens, task.hi - 1)
                if lbkt_idx < task.lo:
                    raise AplSyntaxError("unmatched ']'")
                segs = _split_top_level_semis(tokens, lbkt_idx + 1, task.hi - 1)
                task.lbkt_idx = lbkt_idx
                task.stage = "AFTER_SLOTS"
                self.stack.append(
                    _IndexSlotsTask(
                        tokens=tokens,
                        segs=segs,
                        cur_idx=len(segs) - 1,
                        results=[None] * len(segs),
                    )
                )
                return
            # Tail-replace with E2Task
            self.stack[-1] = _E2Task(tokens=tokens, lo=task.lo, hi=task.hi)
            return

        if task.stage == "AFTER_SLOTS":
            (slots,) = self.delivered
            self.delivered = None
            task.slots = slots
            task.stage = "AFTER_BASE"
            self.stack.append(_E2Task(tokens=tokens, lo=task.lo, hi=task.lbkt_idx))
            return

        if task.stage == "AFTER_BASE":
            new_i, base_val = self.delivered
            self.delivered = None
            if base_val is None:
                raise AplValueError("indexed expression returned no value")
            res = _apply_index_read(base_val, task.slots, env)
            self.stack.pop()
            self.delivered = (new_i, res)
            return

        raise RuntimeError(f"bad _E1Task stage {task.stage!r}")

    # ------------------------------------------------------------------
    # _E2Task
    # ------------------------------------------------------------------

    def _step_e2(self, task: _E2Task, env: Env) -> Any:
        tokens = task.tokens
        if task.stage == "START":
            if task.hi <= task.lo:
                raise AplSyntaxError("missing operand")
            tok = tokens[task.hi - 1]

            if tok.kind == TokenKind.VALUE:
                assert isinstance(tok.value, AplValue)
                self.stack.pop()
                self.delivered = (task.hi - 1, tok.value)
                return None

            if tok.kind == TokenKind.RPAR:
                lpar_idx = _find_matching_open(tokens, task.hi - 1)
                if lpar_idx < task.lo:
                    raise AplSyntaxError("unmatched ')'")
                if lpar_idx + 1 == task.hi - 1:
                    raise AplSyntaxError("empty parentheses")
                task.lpar_idx = lpar_idx
                task.stage = "AFTER_PARENS"
                self.stack.append(_SliceTask(tokens=tokens, lo=lpar_idx + 1, hi=task.hi - 1))
                return None

            if tok.kind == TokenKind.QVAR:
                self.stack.pop()
                self.delivered = (task.hi - 1, _read_qvar(str(tok.value), env))
                return None

            if tok.kind == TokenKind.QUAD:
                line = env.stdin.readline()
                if line == "":
                    raise AplValueError("EOF on quad input")
                q_tokens = tokenize(line, arrow_assign=env.arrow_assign)
                if not q_tokens:
                    raise AplSyntaxError("empty quad input")
                task.lpar_idx = task.hi - 1
                task.stage = "AFTER_PARENS"
                self.stack.append(_SliceTask(tokens=q_tokens, lo=0, hi=len(q_tokens)))
                return None

            if tok.kind == TokenKind.QQUAD:
                is_tty = hasattr(env.stdin, "isatty") and env.stdin.isatty()
                if is_tty and env.quote_quad_prompt:
                    env.stdout.write(env.quote_quad_prompt)
                    env.stdout.flush()
                env.quote_quad_prompt = ""
                line = env.stdin.readline()
                line = line.rstrip("\r\n")
                self.stack.pop()
                self.delivered = (task.hi - 1, AplValue.from_str(line))
                return None

            if tok.kind == TokenKind.RBRACE:
                lbrace_idx = _find_matching_open(tokens, task.hi - 1)
                if lbrace_idx < task.lo:
                    raise AplSyntaxError("unmatched '}'")
                dfn = Dfn(
                    body_tokens=tokens[lbrace_idx + 1 : task.hi - 1],
                    captured_scope=self.lex_scope,
                )
                self.stack.pop()
                self.delivered = (lbrace_idx, dfn)
                return None

            if tok.kind == TokenKind.IDENT:
                name = str(tok.value)
                entry = _lookup_symbol(name, env, self.lex_scope)
                if entry is None:
                    raise AplValueError(f"undefined symbol '{name}'")
                if entry.kind in (SymbolKind.LV, SymbolKind.LBL):
                    assert isinstance(entry.value, AplValue)
                    self.stack.pop()
                    self.delivered = (task.hi - 1, entry.value)
                    return None
                if entry.kind == SymbolKind.NF:
                    fn_obj = entry.value
                    if isinstance(fn_obj, PyFunc):
                        self.stack.pop()
                        self.delivered = (task.hi - 1, _call_pyfunc(fn_obj, ()))
                        return None
                    assert isinstance(fn_obj, TradFunc)
                    task.stage = "AFTER_NF_CALL"
                    return _CallRequest(func=fn_obj)
                raise AplSyntaxError(f"function '{name}' requires right operand")

            raise AplSyntaxError(f"unexpected token {tok.value!r} at column {tok.pos}")

        if task.stage == "AFTER_PARENS":
            inner_val, _ = self.delivered
            self.delivered = None
            self.stack.pop()
            self.delivered = (task.lpar_idx, inner_val)
            return None

        if task.stage == "AFTER_NF_CALL":
            (ret_val,) = self.delivered
            self.delivered = None
            self.stack.pop()
            self.delivered = (task.hi - 1, ret_val)
            return None

        raise RuntimeError(f"bad _E2Task stage {task.stage!r}")

    # ------------------------------------------------------------------
    # _IndexSlotsTask
    # ------------------------------------------------------------------

    def _step_index_slots(self, task: _IndexSlotsTask, env: Env) -> None:
        if task.waiting:
            val, _ = self.delivered
            self.delivered = None
            if val is None:
                raise AplValueError("index expression returned no value")
            task.results[task.cur_idx] = val
            task.cur_idx -= 1
            task.waiting = False

        while task.cur_idx >= 0:
            s_lo, s_hi = task.segs[task.cur_idx]
            if s_lo == s_hi:
                task.results[task.cur_idx] = None
                task.cur_idx -= 1
                continue
            task.waiting = True
            self.stack.append(_SliceTask(tokens=task.tokens, lo=s_lo, hi=s_hi))
            return

        self.stack.pop()
        self.delivered = (task.results,)


# ---------------------------------------------------------------------------
# Explicit Frame Stack Trampoline
# ---------------------------------------------------------------------------


def _run_trampoline(
    env: Env,
    target_depth: int,
    top_machine: Optional[ExprMachine] = None,
) -> Optional[EvalResult]:
    """Step frames & expressions in a flat loop until returning to `target_depth`.

    On AplError while len(env.frames) > target_depth, marks the top frame
    suspended and leaves the Frame stack intact (for si inspection/resumption).
    """
    while True:
        # Case 1: back at caller depth
        if len(env.frames) == target_depth:
            if top_machine is None:
                return None
            sig = top_machine.step(env)
            if isinstance(sig, _CallRequest):
                env.push_frame(
                    sig.func, left_val=sig.left_val, right_val=sig.right_val
                )
                continue
            if isinstance(sig, _StmtDone):
                return EvalResult(value=sig.value, should_print=sig.should_print)
            if isinstance(sig, _SliceDone):
                return EvalResult(value=sig.value, should_print=not sig.last_was_assign)
            if isinstance(sig, _BranchDone):
                # Top-level immediate branch: handled by caller (`handle_immediate_branch`)
                return EvalResult(
                    value=None if sig.target_line is None else AplValue.scalar_num(sig.target_line),
                    should_print=False,
                )
            raise RuntimeError(f"unexpected top signal {sig!r}")

        # Case 2: stepping an active TradFunc frame
        frame: Frame = env.frames[-1]
        n_lines = len(frame.func.body_lines)

        try:
            # Start next body line if no expression is currently active
            if frame.expr_state is None:
                if frame.funlc < 1 or frame.funlc > n_lines:
                    _, ret_val = env.pop_frame()
                    if len(env.frames) > target_depth:
                        caller_frame = env.frames[-1]
                        if caller_frame.expr_state is not None:
                            caller_frame.expr_state.receive_call_return(ret_val)
                        else:
                            # Resumed frame returned into an outer suspended frame
                            caller_frame.funlc += 1
                    elif top_machine is not None:
                        top_machine.receive_call_return(ret_val)
                    else:
                        return EvalResult(value=ret_val, should_print=False)
                    continue

                raw_line = frame.func.body_lines[frame.funlc - 1]
                toks = tokenize(raw_line, arrow_assign=env.arrow_assign)
                if not toks or (len(toks) == 1 and toks[0].kind == TokenKind.DEL):
                    frame.funlc += 1
                    continue
                _, stmt_toks = strip_line_labels(toks)
                if not stmt_toks:
                    frame.funlc += 1
                    continue
                frame.line_tokens = stmt_toks
                frame.expr_state = ExprMachine(_StatementTask(tokens=stmt_toks))

            sig = frame.expr_state.step(env)

            if isinstance(sig, _CallRequest):
                env.push_frame(
                    sig.func, left_val=sig.left_val, right_val=sig.right_val
                )
                continue

            if isinstance(sig, _BranchDone):
                frame.expr_state = None
                frame.line_tokens = None
                if sig.target_line is None:
                    frame.funlc += 1
                else:
                    frame.funlc = sig.target_line
                continue

            if isinstance(sig, _StmtDone):
                if sig.should_print and sig.value is not None:
                    env.stdout.write(
                        format_value(sig.value, pp=env.pp, pw=env.pw, plain=env.plain_output) + "\n"
                    )
                    env.stdout.flush()
                frame.expr_state = None
                frame.line_tokens = None
                frame.funlc += 1
                continue

            raise RuntimeError(f"unexpected frame signal {sig!r}")

        except AplError:
            # Freeze the failing frame on si with its shadowed locals live
            if len(env.frames) > target_depth:
                env.frames[-1].suspended = True
                env.frames[-1].expr_state = None
            raise


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def eval_tokens(tokens: List[Token], env: Env) -> EvalResult:
    """Evaluate a tokenized immediate-mode line (supports TradFunc calls & si)."""
    if not tokens:
        return EvalResult(value=None, should_print=False)

    # Top-level branch `}` or `} expr` controls suspended si stack
    if tokens[0].kind == TokenKind.BRANCH:
        return _handle_immediate_branch(tokens, env)

    target_depth = len(env.frames)
    machine = ExprMachine(_StatementTask(tokens=tokens))
    res = _run_trampoline(env, target_depth, top_machine=machine)
    assert res is not None
    return res


def _handle_immediate_branch(tokens: List[Token], env: Env) -> EvalResult:
    """Handle `}` (drop top suspended frame) or `} line` (resume top suspended frame)."""
    if not env.frames:
        # Nothing suspended on si
        if len(tokens) == 1:
            return EvalResult(value=None, should_print=False)
        # Still evaluate expr to catch syntax/value errors, then no-op
        target_depth = 0
        machine = ExprMachine(_StatementTask(tokens=tokens))
        _run_trampoline(env, target_depth, top_machine=machine)
        return EvalResult(value=None, should_print=False)

    if len(tokens) == 1:
        # Bare `}`: drop top suspended frame and restore its saved_bindings
        env.pop_frame()
        return EvalResult(value=None, should_print=False)

    # `} expr`: evaluate expr in the suspended frame's live dynamic scope
    entry_depth = len(env.frames)
    machine = ExprMachine(_StatementTask(tokens=tokens))
    branch_res = _run_trampoline(env, entry_depth, top_machine=machine)
    assert branch_res is not None
    if branch_res.value is None:
        # Empty vector branch: stay suspended
        return EvalResult(value=None, should_print=False)

    target_line = fuzz_to_int(float(branch_res.value.arr.reshape(())), env.ct)
    top_frame = env.frames[-1]
    top_frame.suspended = False
    top_frame.expr_state = None
    top_frame.funlc = target_line

    # Resume execution of the frame stack down to depth 0 (or until next suspension)
    _run_trampoline(env, target_depth=0, top_machine=None)
    return EvalResult(value=None, should_print=False)


def _apply_mod_assign_op(
    op_sym: str, lhs: AplValue, rhs: AplValue, env: Env
) -> AplValue:
    return _apply_primitive_dyadic(op_sym, lhs, rhs, env)


def _eval_slice_in_scope(
    tokens: List[Token],
    lo: int,
    hi: int,
    env: Env,
    lex_scope: Optional[LexicalScope],
) -> Tuple[Any, bool]:
    """Evaluate tokens[lo:hi] in `lex_scope` using the standard trampoline."""
    target_depth = len(env.frames)
    machine = ExprMachine(_SliceTask(tokens=tokens, lo=lo, hi=hi), lex_scope=lex_scope)
    res = _run_trampoline(env, target_depth=target_depth, top_machine=machine)
    assert res is not None
    return res.value, (not res.should_print)


def eval_dfn(
    dfn: Dfn,
    env: Env,
    lhs: Optional[AplValue],
    rhs: AplValue,
) -> Any:
    """Evaluate a lexically-scoped Dfn (`{@{ ... }@}` / `{@{ ... }`).

    Bindings installed in fresh `LexicalScope(parent=dfn.captured_scope)`:
        W, ⍵ -> right argument
        A, ⍺ -> left argument (when dyadic; `A ← default` sets default when monadic)
        ∇    -> self (also accessed via `G`)
    Supports `⋄`/`<@>` statements, `cond : expr` guards, nested lexical closures,
    and direct tail-call optimization for self-recursive `G`/`∇` calls.
    """
    cur_lhs = lhs
    cur_rhs = rhs
    stmts = _split_top_level_diamonds(dfn.body_tokens, 0, len(dfn.body_tokens))

    while True:
        lex = LexicalScope(parent=dfn.captured_scope)
        w_entry = SymEntry(SymbolKind.LV, cur_rhs)
        lex.set_local("W", w_entry)
        lex.set_local("⍵", w_entry)
        lex.set_local("∇", SymEntry(SymbolKind.FN, dfn))
        if cur_lhs is not None:
            a_entry = SymEntry(SymbolKind.LV, cur_lhs)
            lex.set_local("A", a_entry)
            lex.set_local("⍺", a_entry)

        last_val: Any = None
        tail_called = False

        for s_lo, s_hi in stmts:
            if s_lo >= s_hi:
                continue

            colon_idx = _find_top_level_colon(dfn.body_tokens, s_lo, s_hi)
            if colon_idx is not None:
                cond_val, _ = _eval_slice_in_scope(
                    dfn.body_tokens, s_lo, colon_idx, env, lex
                )
                if not isinstance(cond_val, AplValue):
                    raise AplDomainError("dfn guard condition must be boolean")
                b_arr = cond_val.as_bool_array(env.ct)
                if b_arr.size != 1:
                    raise AplLengthError("dfn guard condition must be scalar or 1-element")
                if bool(b_arr.reshape(()).item()):
                    if colon_idx + 1 >= s_hi:
                        return None
                    # Check tail self-recursion inside guard body
                    tco = _try_tail_self_call(dfn.body_tokens, colon_idx + 1, s_hi, env, lex)
                    if tco is not None:
                        cur_lhs, cur_rhs = tco
                        tail_called = True
                        break
                    val, _ = _eval_slice_in_scope(
                        dfn.body_tokens, colon_idx + 1, s_hi, env, lex
                    )
                    return val
                continue

            # Regular dfn statement: check tail self-recursion first
            tco = _try_tail_self_call(dfn.body_tokens, s_lo, s_hi, env, lex)
            if tco is not None:
                cur_lhs, cur_rhs = tco
                tail_called = True
                break

            val, last_was_assign = _eval_slice_in_scope(
                dfn.body_tokens, s_lo, s_hi, env, lex
            )
            if not last_was_assign:
                return val
            last_val = val

        if not tail_called:
            return last_val


def _try_tail_self_call(
    tokens: List[Token],
    lo: int,
    hi: int,
    env: Env,
    lex: LexicalScope,
) -> Optional[Tuple[Optional[AplValue], AplValue]]:
    """Detect direct tail self-call `∇ rhs` or `lhs ∇ rhs` to avoid Python recursion limits."""
    # Find a top-level DEL token at lo (monadic tail call: `G expr`)
    # or preceded by a single e1 (dyadic tail call: `(a) G expr` or `x G expr`)
    if lo < hi and tokens[lo].kind == TokenKind.DEL and lo + 1 < hi:
        # Ensure no other operator is left of DEL (it IS at `lo`!)
        new_rhs, _ = _eval_slice_in_scope(tokens, lo + 1, hi, env, lex)
        if not isinstance(new_rhs, AplValue):
            raise AplValueError("tail self-call right argument returned no value")
        return None, new_rhs

    # Check dyadic tail call `<e1> G <rhs>` where `<e1>` spans exactly [lo .. del_idx)
    del_idx: Optional[int] = None
    depth = 0
    for idx in range(lo, hi):
        k = tokens[idx].kind
        if k in (TokenKind.LPAR, TokenKind.LBKT, TokenKind.LBRACE):
            depth += 1
        elif k in (TokenKind.RPAR, TokenKind.RBKT, TokenKind.RBRACE):
            depth -= 1
        elif k == TokenKind.DEL and depth == 0:
            del_idx = idx
            break
    if del_idx is not None and del_idx > lo and del_idx + 1 < hi:
        # Verify tokens[lo:del_idx] is a single atomic e1 (paren expr, single VALUE, or single IDENT)
        is_single_e1 = (
            (del_idx - lo == 1 and tokens[lo].kind in (TokenKind.VALUE, TokenKind.IDENT))
            or (
                tokens[del_idx - 1].kind == TokenKind.RPAR
                and _find_matching_open(tokens, del_idx - 1) == lo
            )
        )
        if is_single_e1:
            # Evaluate right-to-left: rhs first, then lhs!
            new_rhs, _ = _eval_slice_in_scope(tokens, del_idx + 1, hi, env, lex)
            new_lhs, _ = _eval_slice_in_scope(tokens, lo, del_idx, env, lex)
            if not isinstance(new_rhs, AplValue) or not isinstance(new_lhs, AplValue):
                raise AplValueError("tail self-call argument returned no value")
            return new_lhs, new_rhs
    return None


def call_function(
    fn_obj: TradFunc | PyFunc | AplCallable,
    args: Tuple[AplValue, ...],
    env: Env,
) -> Any:
    """Invoke a TradFunc, PyFunc, or AplCallable directly (used by Session.call)."""
    if isinstance(fn_obj, PyFunc):
        return _call_pyfunc(fn_obj, args)
    if isinstance(fn_obj, AplCallable):
        if len(args) == 1:
            return fn_obj.call(env, None, args[0])
        if len(args) == 2:
            return fn_obj.call(env, args[0], args[1])
        raise AplSyntaxError("ambivalent APL function expects 1 or 2 arguments")

    left_val = args[0] if fn_obj.valence == 2 else None
    right_val = args[-1] if fn_obj.valence >= 1 else None
    entry_depth = len(env.frames)
    env.push_frame(fn_obj, left_val=left_val, right_val=right_val)
    res = _run_trampoline(env, target_depth=entry_depth, top_machine=None)
    return None if res is None else res.value
