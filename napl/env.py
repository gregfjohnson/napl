# Copyright (C) 2026 Greg Johnson
# SPDX-License-Identifier: GPL-2.0-only

"""Per-session runtime environment: SymbolTable, Frame stack, quad vars, callables.

Zero module-level mutable state: every Session owns an independent Env.

Frame Shadowing Invariant:
    Entering a TradFunc saves the prior global binding (or _MISSING) of every
    parameter, localized variable, return variable, and label in
    frame.saved_bindings before installing locals. Exiting the frame — via
    normal return, ->0, ->line out of bounds, )sic, or Python-boundary error
    unwind — restores every entry of saved_bindings in exact LIFO order.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Iterable, List, Optional, TextIO, Tuple

import numpy as np

from .errors import AplDomainError, AplSyntaxError
from .fuzz import DEFAULT_CT
from .values import AplValue, CHAR_DTYPE

DEFAULT_IO: int = 1
DEFAULT_PP: int = 9
DEFAULT_PW: int = 72


class SymbolKind(Enum):
    LV = "LV"    # Variable
    NF = "NF"    # Niladic function
    MF = "MF"    # Monadic function
    DF = "DF"    # Dyadic function
    FN = "FN"    # Ambivalent first-class callable (Dfn, derived operator, train)
    LBL = "LBL"  # Locked label value


class AplCallable:
    """Base class for first-class ambivalent APL callables (Dfn, operators, trains).

    Stored cleanly outside the dynamic TradFunc Frame stack.
    """

    def call(
        self, env: Env, lhs: Optional[AplValue], rhs: AplValue
    ) -> Any:
        raise NotImplementedError


@dataclass
class LexicalScope:
    """Lexical closure scope chain for dfns (completely separate from dynamic TradFunc Frames)."""

    parent: Optional[LexicalScope] = None
    bindings: Dict[str, SymEntry] = field(default_factory=dict)

    def lookup(self, name: str) -> Optional[SymEntry]:
        scope: Optional[LexicalScope] = self
        while scope is not None:
            entry = scope.bindings.get(name)
            if entry is not None:
                return entry
            scope = scope.parent
        return None

    def set_local(self, name: str, entry: SymEntry) -> None:
        self.bindings[name] = entry


@dataclass
class Dfn(AplCallable):
    """Lexical anonymous APL function (`{@{ ... }@}` / `{@{ ... }`)."""

    body_tokens: List[Any]
    captured_scope: Optional[LexicalScope] = None
    source: str = ""

    def call(
        self, env: Env, lhs: Optional[AplValue], rhs: AplValue
    ) -> Any:
        from .evaluator import eval_dfn

        return eval_dfn(self, env, lhs, rhs)


@dataclass
class TradFunc:
    """User-defined APL tradfn."""

    name: str
    valence: int  # 0 (NF), 1 (MF), or 2 (DF)
    result_var: Optional[str] = None
    left_arg: Optional[str] = None
    right_arg: Optional[str] = None
    locals: List[str] = field(default_factory=list)
    source_lines: List[str] = field(default_factory=list)  # header + body lines
    body_lines: List[str] = field(default_factory=list)    # 0-indexed list for body lines 1..N
    labels: Dict[str, int] = field(default_factory=dict)   # label -> 1-indexed line number

    @property
    def kind(self) -> SymbolKind:
        return (SymbolKind.NF, SymbolKind.MF, SymbolKind.DF)[self.valence]

    def shadowed_names(self) -> List[str]:
        """All names shadowed on entry, preserving deterministic unique order."""
        seen: set[str] = set()
        out: List[str] = []
        for n in (
            [self.result_var, self.left_arg, self.right_arg]
            + list(self.locals)
            + list(self.labels.keys())
        ):
            if n and n not in seen:
                seen.add(n)
                out.append(n)
        return out


@dataclass
class PyFunc:
    """Opaque Python callable registered in the APL symbol table.

    Never touches the tradfn Frame stack or saved_bindings.
    """

    name: str
    fn: Callable[..., Any]
    valence: int  # 0, 1, or 2

    def __post_init__(self) -> None:
        if self.valence not in (0, 1, 2):
            raise ValueError(f"PyFunc valence must be 0, 1, or 2, got {self.valence!r}")

    @property
    def kind(self) -> SymbolKind:
        return (SymbolKind.NF, SymbolKind.MF, SymbolKind.DF)[self.valence]


@dataclass
class SymEntry:
    kind: SymbolKind
    value: AplValue | TradFunc | PyFunc | AplCallable | None


_MISSING: object = object()


@dataclass
class Frame:
    """Activation frame for an active or suspended TradFunc call."""

    func: TradFunc
    funlc: int = 1
    line_tokens: Any = None
    expr_state: Any = None
    suspended: bool = False
    saved_bindings: Dict[str, Any] = field(default_factory=dict)


class SymbolTable:
    """Live dynamic symbol table owned by a single Session/Env."""

    def __init__(self) -> None:
        self._entries: Dict[str, SymEntry] = {}

    def get(self, name: str) -> Optional[SymEntry]:
        return self._entries.get(name)

    def __contains__(self, name: str) -> bool:
        return name in self._entries

    def set_var(self, name: str, value: AplValue) -> None:
        existing = self._entries.get(name)
        if existing is not None and existing.kind in (
            SymbolKind.NF,
            SymbolKind.MF,
            SymbolKind.DF,
            SymbolKind.FN,
        ):
            raise AplSyntaxError(f"cannot assign variable over function '{name}'")
        if existing is not None and existing.kind == SymbolKind.LBL:
            raise AplSyntaxError(f"cannot assign to label '{name}'")
        self._entries[name] = SymEntry(SymbolKind.LV, value)

    def set_callable(self, name: str, fn: AplCallable) -> None:
        existing = self._entries.get(name)
        if existing is not None and existing.kind == SymbolKind.LBL:
            raise AplSyntaxError(f"cannot assign to label '{name}'")
        self._entries[name] = SymEntry(SymbolKind.FN, fn)

    def set_func(self, name: str, func: TradFunc | PyFunc) -> None:
        self._entries[name] = SymEntry(func.kind, func)

    def set_label(self, name: str, line_no: int) -> None:
        self._entries[name] = SymEntry(SymbolKind.LBL, AplValue.scalar_num(line_no))

    def set_raw(self, name: str, entry: SymEntry) -> None:
        """Install an entry directly (used by Frame prolog/epilog)."""
        self._entries[name] = entry

    def delete(self, name: str) -> bool:
        return self._entries.pop(name, None) is not None

    def clear(self) -> None:
        self._entries.clear()

    def var_names(self) -> List[str]:
        return sorted(
            k for k, v in self._entries.items() if v.kind == SymbolKind.LV
        )

    def fn_names(self) -> List[str]:
        return sorted(
            k
            for k, v in self._entries.items()
            if v.kind in (SymbolKind.NF, SymbolKind.MF, SymbolKind.DF, SymbolKind.FN)
        )

    def all_names(self) -> List[str]:
        return sorted(self._entries.keys())


def _make_atomic_vector() -> AplValue:
    """Create Qav / Lav as chr(0..255) with dtype='U1' (locked in DESIGN.md)."""
    arr = np.array([chr(i) for i in range(256)], dtype=CHAR_DTYPE)
    return AplValue.from_array_unchecked(arr)


# Immutable read-only constant shared safely because AplValue is strictly immutable
ATOMIC_VECTOR: AplValue = _make_atomic_vector()


class Env:
    """Complete per-Session runtime state (zero global mutable state)."""

    def __init__(
        self,
        *,
        io: int = DEFAULT_IO,
        ct: float = DEFAULT_CT,
        pp: int = DEFAULT_PP,
        pw: int = DEFAULT_PW,
        argv: Optional[List[str]] = None,
        stdin: Optional[TextIO] = None,
        stdout: Optional[TextIO] = None,
        stderr: Optional[TextIO] = None,
        arrow_assign: bool = True,
        plain_output: bool = False,
    ) -> None:
        self.symtab = SymbolTable()
        self.frames: List[Frame] = []
        self.quad_funcs: Dict[str, Tuple[int, Callable[..., Any]]] = {}
        self.arrow_assign: bool = bool(arrow_assign)
        self.plain_output: bool = bool(plain_output)

        self._io: int = DEFAULT_IO
        self._ct: float = DEFAULT_CT
        self._pp: int = DEFAULT_PP
        self._pw: int = DEFAULT_PW
        self.lx: AplValue = AplValue.empty_char((0,))
        self.av: AplValue = ATOMIC_VECTOR
        self.argv: List[str] = list(argv) if argv is not None else []
        self.quote_quad_prompt: str = ""

        self.io = io
        self.ct = ct
        self.pp = pp
        self.pw = pw

        self.stdin: TextIO = stdin if stdin is not None else sys.stdin
        self.stdout: TextIO = stdout if stdout is not None else sys.stdout
        self.stderr: TextIO = stderr if stderr is not None else sys.stderr

    # ------------------------------------------------------------------
    # Validated quad variable properties
    # ------------------------------------------------------------------

    @property
    def io(self) -> int:
        return self._io

    @io.setter
    def io(self, value: int) -> None:
        if value not in (0, 1):
            raise AplDomainError("index origin (Lio) must be 0 or 1")
        self._io = int(value)

    @property
    def ct(self) -> float:
        return self._ct

    @ct.setter
    def ct(self, value: float) -> None:
        fv = float(value)
        if not np.isfinite(fv) or fv < 0.0:
            raise AplDomainError("comparison tolerance (Lct) must be non-negative")
        self._ct = fv

    @property
    def pp(self) -> int:
        return self._pp

    @pp.setter
    def pp(self, value: int) -> None:
        iv = int(value)
        if iv < 1 or iv > 25:
            raise AplDomainError("print precision (Lpp) must be between 1 and 25")
        self._pp = iv

    @property
    def pw(self) -> int:
        return self._pw

    @pw.setter
    def pw(self, value: int) -> None:
        iv = int(value)
        if iv < 1:
            raise AplDomainError("page width (Lpw) must be positive")
        self._pw = iv

    # ------------------------------------------------------------------
    # Frame stack with LIFO saved_bindings invariant
    # ------------------------------------------------------------------

    def push_frame(
        self,
        func: TradFunc,
        *,
        left_val: Optional[AplValue] = None,
        right_val: Optional[AplValue] = None,
    ) -> Frame:
        """Enter a TradFunc: save shadowed bindings before installing locals."""
        saved: Dict[str, Any] = {}
        for name in func.shadowed_names():
            existing = self.symtab.get(name)
            saved[name] = existing if existing is not None else _MISSING
            self.symtab.delete(name)

        if func.left_arg is not None and left_val is not None:
            self.symtab.set_raw(func.left_arg, SymEntry(SymbolKind.LV, left_val))
        if func.right_arg is not None and right_val is not None:
            self.symtab.set_raw(func.right_arg, SymEntry(SymbolKind.LV, right_val))
        for label_name, line_no in func.labels.items():
            self.symtab.set_label(label_name, line_no)

        frame = Frame(func=func, funlc=1, saved_bindings=saved)
        self.frames.append(frame)
        return frame

    def pop_frame(self) -> Tuple[Frame, Optional[AplValue]]:
        """Exit top TradFunc frame: read return var (if any) and restore bindings."""
        frame = self.frames.pop()
        ret_val: Optional[AplValue] = None
        if frame.func.result_var is not None:
            entry = self.symtab.get(frame.func.result_var)
            if entry is not None and entry.kind == SymbolKind.LV and isinstance(entry.value, AplValue):
                ret_val = entry.value

        self._restore_bindings(frame.saved_bindings)
        return frame, ret_val

    def unwind_to(self, depth: int) -> None:
        """Unwind frames strictly in LIFO order back to `depth`, restoring bindings."""
        if depth < 0:
            raise ValueError("target frame depth cannot be negative")
        while len(self.frames) > depth:
            frame = self.frames.pop()
            self._restore_bindings(frame.saved_bindings)

    def _restore_bindings(self, saved: Dict[str, Any]) -> None:
        for name, prev in saved.items():
            if prev is _MISSING:
                self.symtab.delete(name)
            else:
                self.symtab.set_raw(name, prev)

    def clear_workspace(self) -> None:
        """Clear all frames, symbols, and reset quad defaults ()clear)."""
        self.unwind_to(0)
        self.symtab.clear()
        self._io = DEFAULT_IO
        self._ct = DEFAULT_CT
        self._pp = DEFAULT_PP
        self._pw = DEFAULT_PW
        self.lx = AplValue.empty_char((0,))
        self.quote_quad_prompt = ""

    def register_quad_func(
        self, name: str, valence: int, fn: Callable[..., Any]
    ) -> None:
        """Register a pluggable quad function in this Env's dispatch table."""
        self.quad_funcs[name] = (valence, fn)
