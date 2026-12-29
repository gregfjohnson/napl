# Copyright (C) 2026 Greg Johnson
# SPDX-License-Identifier: GPL-2.0-only

"""User-defined APL tradfns: del header parsing, labels, Qfx (Lfx), Qcr (Lcr), )read.

Design invariants (DESIGN.md Section 5):
- Dynamic scoping via explicit Frame stack & LIFO saved_bindings.
- Labels are scanned at definition time and bound as locked LBL symbols on frame entry.
- Active/suspended functions on the si stack cannot be redefined (sichk guard).
- Qfx (Lfx) updates env.symtab immediately, enabling mid-line valence transitions.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from .env import Env, SymbolKind, TradFunc
from .errors import (
    AplBotchError,
    AplDomainError,
    AplError,
    AplImplicitError,
    AplLengthError,
    AplRankError,
    AplSyntaxError,
)
from .lexer import MAX_IDENT_LEN, Token, TokenKind, tokenize
from .values import AplValue, CHAR_DTYPE


def parse_header(
    header_line: str, *, arrow_assign: bool = True
) -> Tuple[str, int, Optional[str], Optional[str], Optional[str], List[str]]:
    """Parse a tradfn header line (with or without leading `G` / `∇`).

    Supported forms (matching aplette/source/parser/apl.y):
        [G] [res {] fn                  [; l1 ; l2 ...]  -> NF (valence 0)
        [G] [res {] fn rarg             [; l1 ; l2 ...]  -> MF (valence 1)
        [G] [res {] larg fn rarg        [; l1 ; l2 ...]  -> DF (valence 2)

    Returns:
        (fn_name, valence, result_var, left_arg, right_arg, locals_list)
    """
    tokens = tokenize(header_line, arrow_assign=arrow_assign)
    if not tokens:
        raise AplSyntaxError("empty function header")

    idx = 0
    if tokens[0].kind == TokenKind.DEL:
        idx = 1
    if idx >= len(tokens):
        raise AplSyntaxError("missing function name in header")

    # Split on ';' into signature part and local variable declarations
    semi_positions = [k for k in range(idx, len(tokens)) if tokens[k].kind == TokenKind.SEMI]
    sig_end = semi_positions[0] if semi_positions else len(tokens)
    sig_tokens = tokens[idx:sig_end]

    if not sig_tokens:
        raise AplSyntaxError("empty function signature in header")

    # Optional return variable: `<ident> ← ...`
    result_var: Optional[str] = None
    if len(sig_tokens) >= 2 and sig_tokens[1].kind == TokenKind.ASSIGN:
        if sig_tokens[0].kind != TokenKind.IDENT:
            raise AplSyntaxError("function return variable must be an identifier")
        result_var = str(sig_tokens[0].value)
        sig_tokens = sig_tokens[2:]

    if not sig_tokens or any(t.kind != TokenKind.IDENT for t in sig_tokens):
        raise AplSyntaxError("invalid function header signature")

    names = [str(t.value) for t in sig_tokens]
    if len(names) == 1:
        fn_name = names[0]
        valence = 0
        left_arg = None
        right_arg = None
    elif len(names) == 2:
        fn_name, right_arg = names
        valence = 1
        left_arg = None
    elif len(names) == 3:
        left_arg, fn_name, right_arg = names
        valence = 2
    else:
        raise AplSyntaxError("too many identifiers in function header")

    # Parse `; local1 ; local2 ...`
    locals_list: List[str] = []
    if semi_positions:
        for s_idx, pos in enumerate(semi_positions):
            next_pos = semi_positions[s_idx + 1] if s_idx + 1 < len(semi_positions) else len(tokens)
            part = tokens[pos + 1 : next_pos]
            if len(part) != 1 or part[0].kind != TokenKind.IDENT:
                raise AplSyntaxError("invalid local variable declaration in header")
            locals_list.append(str(part[0].value))

    return fn_name, valence, result_var, left_arg, right_arg, locals_list


def strip_line_labels(tokens: List[Token]) -> Tuple[List[str], List[Token]]:
    """Extract leading `label:` prefixes from a tokenized body line.

    Returns (list_of_label_names, remaining_tokens).
    """
    labels: List[str] = []
    idx = 0
    while (
        idx + 1 < len(tokens)
        and tokens[idx].kind == TokenKind.IDENT
        and tokens[idx + 1].kind == TokenKind.COLON
    ):
        labels.append(str(tokens[idx].value))
        idx += 2
    return labels, tokens[idx:]


def compile_tradfunc(
    source_lines: List[str], *, arrow_assign: bool = True
) -> TradFunc:
    """Compile header + body source lines into a TradFunc (scanning labels)."""
    if not source_lines:
        raise AplSyntaxError("empty function definition")

    cleaned = [ln.rstrip("\r\n") for ln in source_lines]
    header_raw = cleaned[0]
    fn_name, valence, result_var, left_arg, right_arg, locals_list = parse_header(
        header_raw, arrow_assign=arrow_assign
    )

    # Strip optional trailing del-only closing line if included
    body_raw = list(cleaned[1:])
    while body_raw and _is_closing_del_line(body_raw[-1]):
        body_raw.pop()

    # Scan labels across all body lines (1-indexed)
    labels: Dict[str, int] = {}
    for line_no, raw_line in enumerate(body_raw, start=1):
        try:
            toks = tokenize(raw_line, arrow_assign=arrow_assign)
        except AplError:
            # Defer syntax errors on unreached lines until runtime if needed,
            # though valid lines scan their labels cleanly.
            continue
        if not toks:
            continue
        if len(toks) == 1 and toks[0].kind == TokenKind.DEL:
            continue
        line_labels, _ = strip_line_labels(toks)
        for lbl in line_labels:
            labels[lbl] = line_no

    # Normalize stored source lines (header + body) for Lcr
    stored_lines = [header_raw] + body_raw

    return TradFunc(
        name=fn_name,
        valence=valence,
        result_var=result_var,
        left_arg=left_arg,
        right_arg=right_arg,
        locals=locals_list,
        source_lines=stored_lines,
        body_lines=body_raw,
        labels=labels,
    )


def _is_closing_del_line(line: str) -> bool:
    stripped = line.strip()
    return stripped in ("G", "∇")


def check_not_on_si(name: str, env: Env) -> None:
    """Raise an error if function `name` is currently active or suspended on si."""
    for frame in env.frames:
        if frame.func.name == name:
            raise AplError(f"si damage: function '{name}' is active/suspended -- type ')sic'")


def define_tradfunc(source_lines: List[str], env: Env) -> TradFunc:
    """Compile and install a TradFunc into `env.symtab` (respecting sichk)."""
    tf = compile_tradfunc(source_lines, arrow_assign=env.arrow_assign)
    check_not_on_si(tf.name, env)
    env.symtab.set_func(tf.name, tf)
    return tf


# ---------------------------------------------------------------------------
# Quad functions: Lfx (Qfx), Lcr (Qcr), Lchdir
# ---------------------------------------------------------------------------


def quad_fx(env: Env, rhs: AplValue) -> AplValue:
    """Monadic `Lfx` (Qfx): define a TradFunc from a 1D or 2D character array.

    Matches aplette/source/quad_func/ex_fdef.c:
    - Accepts rank 1 (single-line) or rank 2 (multi-line) char array.
    - Installs function immediately in `env.symtab`.
    - Returns empty numeric vector `I 0` (prints blank line in aplette/qa/quad_fx.ref).
    """
    if rhs.rank not in (1, 2):
        raise AplRankError("Lfx requires rank 1 or 2 character array")
    if not rhs.is_char:
        raise AplDomainError("Lfx requires character array")

    if rhs.rank == 1:
        lines = ["".join(rhs.arr.tolist()).rstrip(" ")]
    else:
        lines = ["".join(row.tolist()).rstrip(" ") for row in rhs.arr]

    if not lines or not lines[0].strip():
        raise AplImplicitError("string does not contain a valid function header")

    try:
        define_tradfunc(lines, env)
    except AplSyntaxError as exc:
        raise AplImplicitError(f"string does not contain a valid function header: {exc.detail}") from exc

    return AplValue.empty_num((0,))


def quad_cr(env: Env, rhs: AplValue) -> AplValue:
    """Monadic `Lcr` (Qcr): return 2D character representation of a TradFunc.

    Matches aplette/source/quad_func/ex_crp.c.
    """
    if rhs.size == 0 or rhs.rank > 1 or rhs.size > MAX_IDENT_LEN:
        raise AplLengthError("Lcr")
    if not rhs.is_char:
        raise AplDomainError("Lcr requires character name")

    name = "".join(rhs.arr.ravel().tolist()).strip()
    entry = env.symtab.get(name)
    if entry is None or not isinstance(entry.value, TradFunc):
        raise AplDomainError(f"Lcr: '{name}' is not a defined function")

    lines = entry.value.source_lines
    if not lines:
        return AplValue.empty_char((0, 0))

    width = max(len(ln) for ln in lines)
    grid = np.array([list(ln.ljust(width)) for ln in lines], dtype=CHAR_DTYPE)
    return AplValue.from_array_unchecked(grid)


def quad_chdir(env: Env, rhs: AplValue) -> AplValue:
    """Monadic `Lchdir`: change working directory, returning 0 on success."""
    if not rhs.is_char or rhs.rank > 1:
        raise AplDomainError("Lchdir requires character path")
    path = "".join(rhs.arr.ravel().tolist()).strip()
    try:
        os.chdir(path)
    except OSError as exc:
        raise AplDomainError(f"Lchdir failed: {exc}") from exc
    return AplValue.scalar_num(0)


def read_function_file(filename: str, env: Env) -> TradFunc:
    """Load and define a TradFunc from a text file (`)read filename`)."""
    try:
        with open(filename, "r", encoding="utf-8") as fh:
            lines = fh.read().splitlines()
    except OSError as exc:
        raise AplDomainError(f"cannot read '{filename}': {exc}") from exc
    if not lines:
        raise AplSyntaxError(f"empty function file '{filename}'")
    return define_tradfunc(lines, env)


class SessionExit(Exception):
    """Raised internally by )off or Lexit to exit the REPL / script cleanly."""

    def __init__(self, code: int = 0) -> None:
        self.code = int(code)
        super().__init__(f"exit({self.code})")


def quad_nc(env: Env, rhs: AplValue) -> AplValue:
    """Monadic `Lnc` (name class): 0=unused, 1=label, 2=var, 3=function."""
    if not rhs.is_char:
        raise AplDomainError("Lnc requires character name")
    if rhs.rank > 1 or rhs.size > MAX_IDENT_LEN:
        raise AplRankError("Lnc requires character scalar or vector")
    name = "".join(rhs.arr.ravel().tolist()).strip()
    entry = env.symtab.get(name)
    if entry is None:
        code = 0
    elif entry.kind == SymbolKind.LBL:
        code = 1
    elif entry.kind == SymbolKind.LV:
        code = 2
    elif entry.kind in (SymbolKind.NF, SymbolKind.MF, SymbolKind.DF, SymbolKind.FN):
        code = 3
    else:
        code = 4
    return AplValue.scalar_num(code)


def quad_nl(env: Env, rhs: AplValue) -> AplValue:
    """Monadic `Lnl` (name list): 1=labels, 2=vars, 3=functions -> 2D char matrix."""
    if rhs.rank > 1:
        raise AplRankError("Lnl requires scalar or vector")
    if not rhs.is_numeric:
        raise AplDomainError("Lnl requires numeric class codes")
    codes = rhs.as_int_vector(env.ct)
    wanted: set[SymbolKind] = set()
    for c in codes:
        if c == 1:
            wanted.add(SymbolKind.LBL)
        elif c == 2:
            wanted.add(SymbolKind.LV)
        elif c == 3:
            wanted.update((SymbolKind.NF, SymbolKind.MF, SymbolKind.DF, SymbolKind.FN))
        else:
            raise AplBotchError(f"invalid Lnl class code {c}")

    names = [
        n
        for n in env.symtab.all_names()
        if (entry := env.symtab.get(n)) is not None and entry.kind in wanted
    ]
    if not names:
        return AplValue.empty_char((0, 0))
    width = max(len(n) for n in names)
    grid = np.array([list(n.ljust(width)) for n in names], dtype=CHAR_DTYPE)
    return AplValue.from_array_unchecked(grid)


def quad_ex(env: Env, rhs: AplValue) -> AplValue:
    """Monadic `Lex` (expunge): erase named vars/fns, returning 1 if erased else 0."""
    if not rhs.is_char:
        raise AplDomainError("Lex requires character array")
    if rhs.rank > 2:
        raise AplRankError("Lex requires rank <= 2 character array")

    if rhs.rank < 2:
        if rhs.size > MAX_IDENT_LEN:
            raise AplLengthError("Lex name too long")
        names = ["".join(rhs.arr.ravel().tolist()).rstrip(" ")]
    else:
        if rhs.shape[1] > MAX_IDENT_LEN:
            raise AplLengthError("Lex name too long")
        names = ["".join(row.tolist()).rstrip(" ") for row in rhs.arr]

    results: List[float] = []
    for name in names:
        entry = env.symtab.get(name)
        if entry is None or entry.kind == SymbolKind.LBL:
            results.append(0.0)
            continue
        if entry.kind in (SymbolKind.NF, SymbolKind.MF, SymbolKind.DF):
            check_not_on_si(name, env)
        env.symtab.delete(name)
        results.append(1.0)
    return AplValue.vector_num(results)


def quad_exit(env: Env, rhs: AplValue) -> AplValue:
    """Monadic `Lexit`: terminate session with integer status code."""
    code = rhs.as_int_scalar(env.ct)
    raise SessionExit(code)


def register_builtin_quad_funcs(env: Env) -> None:
    """Register built-in quad functions on an Env."""
    env.register_quad_func("fx", 1, quad_fx)
    env.register_quad_func("cr", 1, quad_cr)
    env.register_quad_func("nc", 1, quad_nc)
    env.register_quad_func("nl", 1, quad_nl)
    env.register_quad_func("ex", 1, quad_ex)
    env.register_quad_func("exit", 1, quad_exit)
    env.register_quad_func("chdir", 1, quad_chdir)
