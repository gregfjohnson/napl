"""Live right-to-left APL evaluator (Milestone 1 vertical slice).

Core Loop Invariant (DESIGN.md Section 4):
    At the start of each step of `eval_expr(tokens, lo, hi, env)` with cursor `i`,
    every token in `tokens[i:hi]` has been completely evaluated, including all side
    effects (assignments, quad I/O, PyFunc/TradFunc calls, Qfx/Qex). Therefore,
    when inspecting `tokens[i - 1] = IDENT(name)`, querying the live symbol table
    `env.symtab` observes the exact runtime valence (LV / NF / MF / DF) required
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
    AplLengthError,
    AplRankError,
    AplSyntaxError,
    AplValueError,
)
from .lexer import Token, TokenKind, tokenize
from .primitives.format import format_value
from .primitives.mixed import apply_mixed_dyadic, apply_mixed_monadic
from .primitives.scalar import (
    SCALAR_DYADIC_OPS,
    SCALAR_MONADIC_OPS,
    apply_scalar_dyadic,
    apply_scalar_monadic,
)
from .values import AplValue, NUM_DTYPE

# Primitive valence classification (from aplette/source/parser/table_oper.c)
MONADIC_ONLY_OPS = frozenset({"~", "⍎", "⍋", "⍒"})
DYADIC_ONLY_OPS = frozenset({
    "<", "≤", "=", "≥", ">", "≠",
    "∧", "∨", "⍲", "⍱",
    "↑", "↓", "⊤",
})
AMBIVALENT_OPS = frozenset({
    "+", "-", "×", "÷", "*", "|", "⌊", "⌈", "⍟", "○", "!",
    "⍴", "⍳", ",", "∈", "?", "⌽", "⊖", "⍉", "⊥", "⌹", "⍕", "⌶",
})

# Identity elements for empty-array reduction (Milestone 1 basic reduce preview)
_REDUCE_IDENTITY = {
    "+": 0.0,
    "-": 0.0,
    "×": 1.0,
    "÷": 1.0,
    "*": 1.0,
    "|": 0.0,
    "∧": 1.0,
    "∨": 0.0,
    "=": 1.0,
    "≠": 0.0,
    "<": 0.0,
    "≤": 1.0,
    ">": 0.0,
    "≥": 1.0,
}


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


def _call_pyfunc(pf: PyFunc, args: Tuple[AplValue, ...]) -> Optional[AplValue]:
    """Invoke a registered PyFunc across the APL -> Python boundary.

    Receives read-only NumPy arrays; coerces/freezes non-None return values;
    wraps Python exceptions as AplError without touching the Frame stack.
    """
    raw_args = tuple(a.arr for a in args)
    try:
        res = pf.fn(*raw_args)
    except AplError:
        raise
    except Exception as exc:
        raise AplDomainError(f"Python function '{pf.name}' raised {type(exc).__name__}: {exc}") from exc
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


def _can_end_e1(tokens: List[Token], idx: int, lo: int, env: Env) -> bool:
    """True iff tokens[idx] can end an `e1` operand immediately left of an operator.

    Because of the Core Loop Invariant, every token to the right of `idx + 1` has
    already executed, so querying `env.symtab` for IDENT observes live valence.
    """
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
        # An undefined identifier is treated as an e1 candidate (will raise ValueError
        # when evaluated as lhs, matching APL syntax rather than falling back to monadic).
        if entry is None:
            return True
        return entry.kind in (SymbolKind.LV, SymbolKind.NF, SymbolKind.LBL)
    return False


def _eval_e1_right(
    tokens: List[Token], lo: int, hi: int, env: Env
) -> Tuple[int, Optional[AplValue]]:
    """Evaluate a single `e1` ending at `hi` (scanning left from `hi - 1`)."""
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

    if tok.kind == TokenKind.RBKT:
        raise AplSyntaxError("indexing is implemented in Milestone 2")

    raise AplSyntaxError(f"unexpected token {tok.value!r} at column {tok.pos}")


def _apply_primitive_monadic(op: str, rhs: AplValue, env: Env) -> AplValue:
    if op in SCALAR_MONADIC_OPS:
        return apply_scalar_monadic(op, rhs, env)
    if op in ("⍴", "⍳", ","):
        return apply_mixed_monadic(op, rhs, env)
    if op in DYADIC_ONLY_OPS:
        raise AplSyntaxError(f"operator {op!r} requires a left operand")
    raise AplDomainError(f"monadic primitive {op!r} not implemented yet (Milestone 2)")


def _apply_primitive_dyadic(op: str, lhs: AplValue, rhs: AplValue, env: Env) -> AplValue:
    if op in SCALAR_DYADIC_OPS:
        return apply_scalar_dyadic(op, lhs, rhs, env)
    if op in ("⍴", ","):
        return apply_mixed_dyadic(op, lhs, rhs, env)
    raise AplDomainError(f"dyadic primitive {op!r} not implemented yet (Milestone 2)")


def _apply_reduce(op: str, rhs: AplValue, axis: int, env: Env) -> AplValue:
    """Basic right-to-left reduction f/ along `axis` (full operators.py in Milestone 2)."""
    if op not in SCALAR_DYADIC_OPS:
        raise AplSyntaxError(f"reduction requires a scalar dyadic primitive, got {op!r}")
    if rhs.rank == 0:
        rhs.require_numeric()
        return rhs

    axis = axis % rhs.rank
    n = rhs.shape[axis]
    out_shape = rhs.shape[:axis] + rhs.shape[axis + 1 :]

    if n == 0:
        if op not in _REDUCE_IDENTITY:
            raise AplDomainError(f"no identity element for {op}/ on empty array")
        arr = np.full(out_shape, _REDUCE_IDENTITY[op], dtype=NUM_DTYPE)
        return AplValue.from_array_unchecked(arr)

    if n == 1:
        arr = np.squeeze(rhs.arr, axis=axis).copy()
        return AplValue.from_array_unchecked(arr)

    # APL reduction folds right-to-left: x[0] f (x[1] f (... f x[n-1]))
    acc = AplValue.from_array_unchecked(np.take(rhs.arr, n - 1, axis=axis).copy())
    for k in range(n - 2, -1, -1):
        elem = AplValue.from_array_unchecked(np.take(rhs.arr, k, axis=axis).copy())
        acc = apply_scalar_dyadic(op, elem, acc, env)
    return acc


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

    # Loop Invariant:
    #   All tokens in tokens[i:hi] have been completely evaluated, including
    #   all side effects. `val` is the value produced by tokens[i:hi].
    while i > lo:
        if val is None:
            raise AplValueError("expression returned no value")

        tok = tokens[i - 1]

        # Assignment: <target> ← val
        if tok.kind == TokenKind.ASSIGN:
            if i - 2 < lo:
                raise AplSyntaxError("missing assignment target")
            target = tokens[i - 2]
            if target.kind == TokenKind.IDENT:
                env.symtab.set_var(str(target.value), val)
            elif target.kind == TokenKind.QUAD:
                env.stdout.write(format_value(val, pp=env.pp, pw=env.pw) + "\n")
                env.stdout.flush()
            elif target.kind == TokenKind.QVAR:
                _write_qvar(str(target.value), val, env)
            elif target.kind == TokenKind.QQUAD:
                val.require_char()
                if val.rank > 1:
                    raise AplRankError("rank of assign value too large")
                text = "".join(val.arr.ravel().tolist())
                env.quote_quad_prompt = text
                env.stdout.write(text)
                env.stdout.flush()
            else:
                raise AplSyntaxError(f"invalid assignment target at column {target.pos}")
            i -= 2
            last_was_assign = True
            continue

        # Live identifier resolution (MF or DF)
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
            # Adjacent variable / niladic function with no operator between them
            raise AplSyntaxError(f"unexpected identifier '{name}' at column {tok.pos}")

        # Pluggable quad function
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

        # Reduction: <scalar-op>/ or <scalar-op>⌿ (Milestone 1 basic preview)
        if tok.kind in (TokenKind.SLASH, TokenKind.SLASHBAR):
            if i - 2 >= lo and tokens[i - 2].kind == TokenKind.OP:
                op_sym = str(tokens[i - 2].value)
                axis = 0 if tok.kind == TokenKind.SLASHBAR else -1
                val = _apply_reduce(op_sym, val, axis, env)
                i -= 2
                last_was_assign = False
                continue
            raise AplDomainError("compress/replicate is implemented in Milestone 2")

        # Primitive operator
        if tok.kind == TokenKind.OP:
            op_sym = str(tok.value)
            if op_sym in MONADIC_ONLY_OPS:
                val = _apply_primitive_monadic(op_sym, val, env)
                i -= 1
            elif op_sym in DYADIC_ONLY_OPS:
                if not _can_end_e1(tokens, i - 2, lo, env):
                    raise AplSyntaxError(f"operator {op_sym!r} requires a left operand")
                new_i, lhs = _eval_e1_right(tokens, lo, i - 1, env)
                if lhs is None:
                    raise AplValueError("left operand returned no value")
                val = _apply_primitive_dyadic(op_sym, lhs, val, env)
                i = new_i
            elif op_sym in AMBIVALENT_OPS:
                if _can_end_e1(tokens, i - 2, lo, env):
                    new_i, lhs = _eval_e1_right(tokens, lo, i - 1, env)
                    if lhs is None:
                        raise AplValueError("left operand returned no value")
                    val = _apply_primitive_dyadic(op_sym, lhs, val, env)
                    i = new_i
                else:
                    val = _apply_primitive_monadic(op_sym, val, env)
                    i -= 1
            else:
                raise AplSyntaxError(f"unknown operator {op_sym!r}")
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

    # Semicolon heterogeneous print: evaluate right-to-left? Wait: in aplette apl.y,
    # hprint prints segments left-to-right without trailing newlines until the last!
    # Check aplette/qa/printing.inp: `I 10 ; 300+I 12 ; ' asdf'` ->
    # `1 2 3 4 5 6 7 8 9 10301 302 303 304 305 306 307 308 309 310 311 312 asdf`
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
