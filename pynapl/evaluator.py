"""Live right-to-left APL evaluator (Milestone 2: full primitives, operators, indexing).

Core Loop Invariant (DESIGN.md Section 4):
    At the start of each step of `_eval_expr_slice(tokens, lo, hi, env)` with cursor `i`,
    every token in `tokens[i:hi]` has been completely evaluated, including all side
    effects (assignments, quad I/O, PyFunc/TradFunc calls, Qfx/Qex, ⍎ execute).
    Therefore, when inspecting `tokens[i - 1] = IDENT(name)`, querying the live symbol
    table `env.symtab` observes the exact runtime valence (LV / NF / MF / DF) required
    by APL's right-to-left semantics.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .env import Env, PyFunc, SymbolKind, TradFunc
from .errors import (
    AplDomainError,
    AplError,
    AplIndexError,
    AplLengthError,
    AplRankError,
    AplSyntaxError,
    AplValueError,
)
from .fuzz import fuzz_to_int
from .lexer import Token, TokenKind, tokenize
from .primitives import (
    SCALAR_DYADIC_OPS,
    SCALAR_MONADIC_OPS,
    apply_base,
    apply_catenate_laminate,
    apply_compress,
    apply_deal,
    apply_domino_dyadic,
    apply_domino_monadic,
    apply_drop,
    apply_expand,
    apply_format_dyadic,
    apply_format_monadic,
    apply_grade,
    apply_inner_product,
    apply_iota_dyadic,
    apply_iota_monadic,
    apply_membership,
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
    apply_take,
    apply_transpose_dyadic,
    apply_transpose_monadic,
    format_value,
)
from .values import AplValue

# Primitive valence classification (from aplette/source/parser/table_oper.c)
MONADIC_ONLY_OPS = frozenset({"~", "⍎", "⍋", "⍒"})
DYADIC_ONLY_OPS = frozenset({
    "<", "≤", "=", "≥", ">", "≠",
    "∧", "∨", "⍲", "⍱",
    "↑", "↓", "⊤", "∈",
})
AMBIVALENT_OPS = frozenset({
    "+", "-", "×", "÷", "*", "|", "⌊", "⌈", "⍟", "○", "!",
    "⍴", "⍳", ",", "?", "⌽", "⊖", "⍉", "⊥", "⌹", "⍕", "⌶",
})

# Primitives that accept an optional [axis] specifier
AXIS_MONADIC_OPS = frozenset({"⍋", "⍒", "⌽", "⊖"})
AXIS_DYADIC_OPS = frozenset({",", "⌽", "⊖"})


@dataclass
class EvalResult:
    """Result of evaluating a top-level APL statement."""

    value: Optional[AplValue]
    should_print: bool


def _find_matching_open(tokens: List[Token], close_idx: int) -> int:
    """Given index of ')' or ']', scan left to find its matching '(' or '['."""
    close_kind = tokens[close_idx].kind
    open_kind = TokenKind.LPAR if close_kind == TokenKind.RPAR else TokenKind.LBKT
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


def _split_top_level_semis(tokens: List[Token], lo: int, hi: int) -> List[Tuple[int, int]]:
    """Split tokens[lo:hi] on top-level ';' (outside parens and brackets)."""
    segments: List[Tuple[int, int]] = []
    depth = 0
    seg_start = lo
    for idx in range(lo, hi):
        k = tokens[idx].kind
        if k in (TokenKind.LPAR, TokenKind.LBKT):
            depth += 1
        elif k in (TokenKind.RPAR, TokenKind.RBKT):
            depth -= 1
        elif k == TokenKind.SEMI and depth == 0:
            segments.append((seg_start, idx))
            seg_start = idx + 1
    segments.append((seg_start, hi))
    return segments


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


def _eval_index_slots(
    tokens: List[Token], lbkt_idx: int, rbkt_idx: int, env: Env
) -> List[Optional[AplValue]]:
    """Evaluate `;`-separated bracket slots strictly right-to-left."""
    segs = _split_top_level_semis(tokens, lbkt_idx + 1, rbkt_idx)
    results: List[Optional[AplValue]] = [None] * len(segs)
    for idx in range(len(segs) - 1, -1, -1):
        s_lo, s_hi = segs[idx]
        if s_lo == s_hi:
            results[idx] = None
        else:
            val, _ = _eval_expr_slice(tokens, s_lo, s_hi, env)
            if val is None:
                raise AplValueError("index expression returned no value")
            results[idx] = val
    return results


def _normalize_index_slots(
    base_shape: Tuple[int, ...],
    slots: List[Optional[AplValue]],
    env: Env,
) -> Tuple[List[np.ndarray], Tuple[int, ...]]:
    """Validate and convert APL index slots to 0-based intp index arrays + output shape."""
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
            slot.require_numeric()
            flat_ints = [fuzz_to_int(float(x), env.ct) - env.io for x in slot.arr.ravel()]
            for k in flat_ints:
                if k < 0 or k >= dim:
                    raise AplIndexError(
                        f"index {k + env.io} out of bounds for axis {ax + env.io} of length {dim}"
                    )
            arr_i = np.array(flat_ints, dtype=np.intp).reshape(slot.shape)
            idx_arrays.append(arr_i)
            out_shape_parts.extend(slot.shape)

    return idx_arrays, tuple(out_shape_parts)


def _build_broadcast_index_tuple(
    idx_arrays: List[np.ndarray], out_shape: Tuple[int, ...]
) -> Tuple[np.ndarray, ...]:
    """Build NumPy fancy-index tuple whose broadcast shape equals `out_shape`."""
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
        return AplValue.from_array_unchecked(np.empty(out_shape, dtype=base.arr.dtype))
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
    """Copy-on-write indexed assignment returning a brand-new frozen AplValue."""
    if base.is_char != rhs.is_char:
        raise AplDomainError("indexed assignment type mismatch (char vs numeric)")

    idx_arrays, target_shape = _normalize_index_slots(base.shape, slots, env)

    if rhs.rank == 0 or (rhs.rank == 1 and rhs.size == 1 and target_shape != (1,)):
        src_arr = np.full(target_shape, rhs.arr.reshape(()).item(), dtype=base.arr.dtype)
    elif rhs.shape == target_shape:
        src_arr = rhs.arr
    else:
        if rhs.rank != len(target_shape):
            raise AplRankError(
                f"indexed assignment rank mismatch ({rhs.rank} vs {len(target_shape)})"
            )
        raise AplLengthError(
            f"indexed assignment shape mismatch ({rhs.shape} vs {target_shape})"
        )

    new_buf = base.arr.copy()
    if all(d > 0 for d in target_shape):
        fancy = _build_broadcast_index_tuple(idx_arrays, target_shape)
        if target_shape == ():
            new_buf[fancy] = src_arr.reshape(())
        else:
            new_buf[fancy] = src_arr
    return AplValue.from_array_unchecked(new_buf)


# ---------------------------------------------------------------------------
# User functions & Execute (⍎)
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


def _call_user_func(
    fn_obj: TradFunc | PyFunc,
    args: Tuple[AplValue, ...],
    env: Env,
) -> Optional[AplValue]:
    if isinstance(fn_obj, PyFunc):
        return _call_pyfunc(fn_obj, args)
    raise AplDomainError(
        f"TradFunc '{fn_obj.name}' execution is implemented in Milestone 3"
    )


def _apply_execute(rhs: AplValue, env: Env) -> Optional[AplValue]:
    """Monadic `⍎` (B@J): evaluate character scalar/vector in live env."""
    rhs.require_char()
    if rhs.rank > 1:
        raise AplRankError("execute argument must be a character scalar or vector")
    src = "".join(rhs.arr.ravel().tolist())
    sub_tokens = tokenize(src)
    if not sub_tokens:
        return None
    res = eval_tokens(sub_tokens, env)
    return res.value


# ---------------------------------------------------------------------------
# Primitive dispatch
# ---------------------------------------------------------------------------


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
    if op == "⍎":
        return _apply_execute(rhs, env)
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
    raise AplDomainError(f"dyadic primitive {op!r} is not implemented")


# ---------------------------------------------------------------------------
# Right-to-left expression evaluator
# ---------------------------------------------------------------------------


def _can_end_e1(tokens: List[Token], idx: int, lo: int, env: Env) -> bool:
    """True iff tokens[idx] can end an `e1` operand immediately left of a function."""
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
        entry = env.symtab.get(str(tok.value))
        if entry is None:
            return True
        return entry.kind in (SymbolKind.LV, SymbolKind.NF, SymbolKind.LBL)
    return False


def _eval_e2_right(
    tokens: List[Token], lo: int, hi: int, env: Env
) -> Tuple[int, Optional[AplValue]]:
    """Evaluate a single non-indexed atom `e2` ending at `hi`."""
    if hi <= lo:
        raise AplSyntaxError("missing operand")

    tok = tokens[hi - 1]

    if tok.kind == TokenKind.VALUE:
        assert isinstance(tok.value, AplValue)
        return hi - 1, tok.value

    if tok.kind == TokenKind.RPAR:
        lpar_idx = _find_matching_open(tokens, hi - 1)
        if lpar_idx < lo:
            raise AplSyntaxError("unmatched ')'")
        if lpar_idx + 1 == hi - 1:
            raise AplSyntaxError("empty parentheses")
        inner_val, _ = _eval_expr_slice(tokens, lpar_idx + 1, hi - 1, env)
        return lpar_idx, inner_val

    if tok.kind == TokenKind.QVAR:
        return hi - 1, _read_qvar(str(tok.value), env)

    if tok.kind == TokenKind.QUAD:
        line = env.stdin.readline()
        if line == "":
            raise AplValueError("EOF on quad input")
        q_tokens = tokenize(line)
        if not q_tokens:
            raise AplSyntaxError("empty quad input")
        q_val, _ = _eval_expr_slice(q_tokens, 0, len(q_tokens), env)
        return hi - 1, q_val

    if tok.kind == TokenKind.QQUAD:
        line = env.stdin.readline()
        if line.endswith("\n"):
            line = line[:-1]
        env.quote_quad_prompt = ""
        return hi - 1, AplValue.from_str(line)

    if tok.kind == TokenKind.IDENT:
        name = str(tok.value)
        entry = env.symtab.get(name)
        if entry is None:
            raise AplValueError(f"undefined symbol '{name}'")
        if entry.kind in (SymbolKind.LV, SymbolKind.LBL):
            assert isinstance(entry.value, AplValue)
            return hi - 1, entry.value
        if entry.kind == SymbolKind.NF:
            assert isinstance(entry.value, (TradFunc, PyFunc))
            return hi - 1, _call_user_func(entry.value, (), env)
        raise AplSyntaxError(f"function '{name}' requires right operand")

    raise AplSyntaxError(f"unexpected token {tok.value!r} at column {tok.pos}")


def _eval_e1_right(
    tokens: List[Token], lo: int, hi: int, env: Env
) -> Tuple[int, Optional[AplValue]]:
    """Evaluate `e1 := e2 | e2 '[' subs ']'` ending at `hi`."""
    if hi <= lo:
        raise AplSyntaxError("missing operand")

    if tokens[hi - 1].kind == TokenKind.RBKT:
        lbkt_idx = _find_matching_open(tokens, hi - 1)
        if lbkt_idx < lo:
            raise AplSyntaxError("unmatched ']'")
        # Evaluate index expressions right-to-left first, then evaluate base e2
        slots = _eval_index_slots(tokens, lbkt_idx, hi - 1, env)
        new_i, base_val = _eval_e2_right(tokens, lo, lbkt_idx, env)
        if base_val is None:
            raise AplValueError("indexed expression returned no value")
        return new_i, _apply_index_read(base_val, slots, env)

    return _eval_e2_right(tokens, lo, hi, env)


def _eval_axis_spec(
    tokens: List[Token], lbkt_idx: int, rbkt_idx: int, env: Env
) -> AplValue:
    """Evaluate a single `[expr]` operator/function axis specifier."""
    if lbkt_idx + 1 >= rbkt_idx:
        raise AplSyntaxError("empty axis specifier '[]'")
    segs = _split_top_level_semis(tokens, lbkt_idx + 1, rbkt_idx)
    if len(segs) != 1:
        raise AplSyntaxError("axis specifier cannot contain ';'")
    axis_val, _ = _eval_expr_slice(tokens, lbkt_idx + 1, rbkt_idx, env)
    if axis_val is None:
        raise AplValueError("axis specifier returned no value")
    return axis_val


def _apply_slash_or_bslash(
    op_kind: TokenKind,
    op_idx: int,
    lo: int,
    tokens: List[Token],
    val: AplValue,
    axis_val: Optional[AplValue],
    env: Env,
) -> Tuple[int, AplValue]:
    """Handle `/`, `⌿`, `\\`, `⍀` (with optional `[k]`): reduce/scan OR compress/expand."""
    is_slash = op_kind in (TokenKind.SLASH, TokenKind.SLASHBAR)
    default_axis = 0 if op_kind in (TokenKind.SLASHBAR, TokenKind.BSLASHBAR) else -1

    # Check if immediately preceded by a primitive scalar dyadic OP -> reduce or scan
    if op_idx - 1 >= lo and tokens[op_idx - 1].kind == TokenKind.OP:
        fn_sym = str(tokens[op_idx - 1].value)
        if fn_sym not in SCALAR_DYADIC_OPS:
            raise AplSyntaxError(
                f"operator {tokens[op_idx].value!r} requires scalar dyadic primitive, got {fn_sym!r}"
            )
        if is_slash:
            res = apply_reduce(fn_sym, val, axis_val=axis_val, default_axis=default_axis, env=env)
        else:
            res = apply_scan(fn_sym, val, axis_val=axis_val, default_axis=default_axis, env=env)
        return op_idx - 1, res

    # Otherwise dyadic compress/replicate or expand: require left e1
    if not _can_end_e1(tokens, op_idx - 1, lo, env):
        raise AplSyntaxError(f"missing left operand for {tokens[op_idx].value!r}")
    new_i, lhs = _eval_e1_right(tokens, lo, op_idx, env)
    if lhs is None:
        raise AplValueError("left operand returned no value")

    if is_slash:
        res = apply_compress(lhs, val, axis_val=axis_val, default_axis=default_axis, env=env)
    else:
        res = apply_expand(lhs, val, axis_val=axis_val, default_axis=default_axis, env=env)
    return new_i, res


def _apply_op_token(
    op_sym: str,
    op_idx: int,
    lo: int,
    tokens: List[Token],
    val: AplValue,
    axis_val: Optional[AplValue],
    env: Env,
) -> Tuple[int, Optional[AplValue]]:
    """Handle primitive OP (and inner/outer products `f.g` / `∘.g`) ending at `op_idx`."""
    # Check for outer product `∘.g` or inner product `f.g` (only when no axis on g)
    if axis_val is None and op_idx - 1 >= lo and tokens[op_idx - 1].kind == TokenKind.DOT:
        if op_idx - 2 < lo:
            raise AplSyntaxError("incomplete product operator '.'")
        left_op_tok = tokens[op_idx - 2]
        if left_op_tok.kind == TokenKind.JOT:
            # Outer product: lhs ∘.op_sym val
            new_i, lhs = _eval_e1_right(tokens, lo, op_idx - 2, env)
            if lhs is None:
                raise AplValueError("outer product left operand returned no value")
            return new_i, apply_outer_product(op_sym, lhs, val, env)
        if left_op_tok.kind == TokenKind.OP:
            # Inner product: lhs f.g val
            f_sym = str(left_op_tok.value)
            new_i, lhs = _eval_e1_right(tokens, lo, op_idx - 2, env)
            if lhs is None:
                raise AplValueError("inner product left operand returned no value")
            return new_i, apply_inner_product(f_sym, op_sym, lhs, val, env)
        raise AplSyntaxError(f"invalid left operand to '.' at column {left_op_tok.pos}")

    # Monadic-only primitive
    if op_sym in MONADIC_ONLY_OPS:
        return op_idx, _apply_primitive_monadic(op_sym, val, env, axis_val=axis_val)

    # Dyadic-only primitive
    if op_sym in DYADIC_ONLY_OPS:
        if not _can_end_e1(tokens, op_idx - 1, lo, env):
            raise AplSyntaxError(f"operator {op_sym!r} requires a left operand")
        new_i, lhs = _eval_e1_right(tokens, lo, op_idx, env)
        if lhs is None:
            raise AplValueError("left operand returned no value")
        return new_i, _apply_primitive_dyadic(op_sym, lhs, val, env, axis_val=axis_val)

    # Ambivalent primitive: dyadic iff preceded by an e1-ending token
    if op_sym in AMBIVALENT_OPS:
        if _can_end_e1(tokens, op_idx - 1, lo, env):
            new_i, lhs = _eval_e1_right(tokens, lo, op_idx, env)
            if lhs is None:
                raise AplValueError("left operand returned no value")
            return new_i, _apply_primitive_dyadic(op_sym, lhs, val, env, axis_val=axis_val)
        return op_idx, _apply_primitive_monadic(op_sym, val, env, axis_val=axis_val)

    raise AplSyntaxError(f"unknown operator {op_sym!r}")


def _eval_expr_slice(
    tokens: List[Token], lo: int, hi: int, env: Env
) -> Tuple[Optional[AplValue], bool]:
    """Evaluate tokens[lo:hi] right-to-left.

    Returns (result_value_or_none, last_action_was_assignment).
    """
    if lo >= hi:
        raise AplSyntaxError("empty expression")

    # Step 1: evaluate the rightmost e1
    i, val = _eval_e1_right(tokens, lo, hi, env)
    last_was_assign = False

    # Core Loop Invariant:
    #   All tokens in tokens[i:hi] have been completely evaluated, including
    #   all side effects. `val` is the value produced by tokens[i:hi].
    while i > lo:
        if val is None:
            raise AplValueError("expression returned no value")

        tok = tokens[i - 1]

        # 1. Assignment: <target> ← val  (incl. indexed assignment A[i;j] ← val)
        if tok.kind == TokenKind.ASSIGN:
            if i - 2 < lo:
                raise AplSyntaxError("missing assignment target")
            target = tokens[i - 2]
            if target.kind == TokenKind.IDENT:
                env.symtab.set_var(str(target.value), val)
                i -= 2
            elif target.kind == TokenKind.RBKT:
                lbkt_idx = _find_matching_open(tokens, i - 2)
                if lbkt_idx - 1 < lo or tokens[lbkt_idx - 1].kind != TokenKind.IDENT:
                    raise AplSyntaxError("indexed assignment target must be a variable name")
                var_name = str(tokens[lbkt_idx - 1].value)
                # Evaluate index slots right-to-left BEFORE reading & rebinding var_name
                slots = _eval_index_slots(tokens, lbkt_idx, i - 2, env)
                entry = env.symtab.get(var_name)
                if entry is None or entry.kind != SymbolKind.LV or not isinstance(entry.value, AplValue):
                    raise AplValueError(f"undefined variable '{var_name}'")
                updated = _apply_index_write(entry.value, slots, val, env)
                env.symtab.set_var(var_name, updated)
                i = lbkt_idx - 1
            elif target.kind == TokenKind.QUAD:
                env.stdout.write(format_value(val, pp=env.pp, pw=env.pw) + "\n")
                env.stdout.flush()
                i -= 2
            elif target.kind == TokenKind.QVAR:
                _write_qvar(str(target.value), val, env)
                i -= 2
            elif target.kind == TokenKind.QQUAD:
                val.require_char()
                if val.rank > 1:
                    raise AplRankError("rank of assign value too large")
                text = "".join(val.arr.ravel().tolist())
                env.quote_quad_prompt = text
                env.stdout.write(text)
                env.stdout.flush()
                i -= 2
            else:
                raise AplSyntaxError(f"invalid assignment target at column {target.pos}")
            last_was_assign = True
            continue

        # 2. Live identifier resolution (MF or DF)
        if tok.kind == TokenKind.IDENT:
            name = str(tok.value)
            entry = env.symtab.get(name)
            if entry is None:
                raise AplValueError(f"undefined symbol '{name}'")
            if entry.kind == SymbolKind.MF:
                assert isinstance(entry.value, (TradFunc, PyFunc))
                val = _call_user_func(entry.value, (val,), env)
                i -= 1
                last_was_assign = False
                continue
            if entry.kind == SymbolKind.DF:
                assert isinstance(entry.value, (TradFunc, PyFunc))
                new_i, lhs = _eval_e1_right(tokens, lo, i - 1, env)
                if lhs is None:
                    raise AplValueError("left operand returned no value")
                val = _call_user_func(entry.value, (lhs, val), env)
                i = new_i
                last_was_assign = False
                continue
            raise AplSyntaxError(f"unexpected identifier '{name}' at column {tok.pos}")

        # 3. Pluggable quad function
        if tok.kind == TokenKind.QFUNC:
            qname = str(tok.value)
            qentry = env.quad_funcs.get(qname)
            if qentry is None:
                raise AplDomainError(f"quad function L{qname} is not implemented")
            valence, fn = qentry
            if valence == 1:
                val = fn(env, val)
                i -= 1
            elif valence == 2:
                new_i, lhs = _eval_e1_right(tokens, lo, i - 1, env)
                if lhs is None:
                    raise AplValueError("left operand returned no value")
                val = fn(env, lhs, val)
                i = new_i
            else:
                raise AplDomainError(f"invalid quad function valence for L{qname}")
            last_was_assign = False
            continue

        # 4. Axis specifier `[k]` attached to a preceding operator/primitive
        if tok.kind == TokenKind.RBKT:
            lbkt_idx = _find_matching_open(tokens, i - 1)
            if lbkt_idx - 1 < lo:
                raise AplSyntaxError("misplaced axis specifier '[...]'")
            axis_val = _eval_axis_spec(tokens, lbkt_idx, i - 1, env)
            op_idx = lbkt_idx - 1
            op_tok = tokens[op_idx]
            if op_tok.kind in (TokenKind.SLASH, TokenKind.BSLASH):
                i, val = _apply_slash_or_bslash(
                    op_tok.kind, op_idx, lo, tokens, val, axis_val, env
                )
            elif op_tok.kind == TokenKind.OP:
                i, val = _apply_op_token(
                    str(op_tok.value), op_idx, lo, tokens, val, axis_val, env
                )
            else:
                raise AplSyntaxError(
                    f"axis specifier not allowed on {op_tok.value!r} at column {op_tok.pos}"
                )
            last_was_assign = False
            continue

        # 5. Slash / backslash operators (reduce, scan, compress, expand)
        if tok.kind in (
            TokenKind.SLASH,
            TokenKind.SLASHBAR,
            TokenKind.BSLASH,
            TokenKind.BSLASHBAR,
        ):
            i, val = _apply_slash_or_bslash(tok.kind, i - 1, lo, tokens, val, None, env)
            last_was_assign = False
            continue

        # 6. Primitive operator (and inner/outer products `f.g` / `∘.g`)
        if tok.kind == TokenKind.OP:
            i, val = _apply_op_token(str(tok.value), i - 1, lo, tokens, val, None, env)
            last_was_assign = False
            continue

        raise AplSyntaxError(f"unexpected token {tok.value!r} at column {tok.pos}")

    return val, last_was_assign


def eval_tokens(tokens: List[Token], env: Env) -> EvalResult:
    """Evaluate a complete tokenized top-level statement (including ';' output)."""
    if not tokens:
        return EvalResult(value=None, should_print=False)

    segments = _split_top_level_semis(tokens, 0, len(tokens))

    if len(segments) == 1:
        lo, hi = segments[0]
        val, last_was_assign = _eval_expr_slice(tokens, lo, hi, env)
        should_print = (val is not None) and (not last_was_assign)
        return EvalResult(value=val, should_print=should_print)

    parts: List[str] = []
    last_val: Optional[AplValue] = None
    for lo, hi in segments:
        if lo >= hi:
            raise AplSyntaxError("empty expression in semicolon output")
        val, _ = _eval_expr_slice(tokens, lo, hi, env)
        if val is None:
            raise AplValueError("expression returned no value")
        parts.append(format_value(val, pp=env.pp, pw=env.pw))
        last_val = val

    env.stdout.write("".join(parts) + "\n")
    env.stdout.flush()
    return EvalResult(value=last_val, should_print=False)
