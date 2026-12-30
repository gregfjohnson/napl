# Copyright (C) 2026 Greg Johnson
# SPDX-License-Identifier: GPL-2.0-only

"""Zero-global Session API, Python <-> APL interop, and interactive REPL."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, TextIO, Tuple

import numpy as np

from . import __version__
from .env import (
    AplCallable,
    DEFAULT_IO,
    DEFAULT_PP,
    DEFAULT_PW,
    Env,
    Frame,
    PyFunc,
    SymbolKind,
    TradFunc,
    _MISSING,
)
from .errors import AplError, AplSyntaxError, AplValueError
from .evaluator import call_function, eval_tokens
from .fuzz import DEFAULT_CT
from .lexer import TokenKind, tokenize
from .primitives.format import format_value
from .syscmd import (
    SymbolProxy,
    dispatch_syscmd,
    load_workspace,
    run_py_console,
    save_workspace,
)
from .userfunc import SessionExit, define_tradfunc, register_builtin_quad_funcs
from .values import AplValue


class Session:
    """Self-contained APL interpreter session with zero shared global state.

    Use `Session(io=0)` for NumPy-aligned 0-origin array work, or
    `Session(io=1)` for classic `aplette`-compatible 1-origin mode.
    """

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
        assign: str = "two-char",
        plain: bool = False,
    ) -> None:
        if assign not in ("one-char", "two-char"):
            raise ValueError(
                f"invalid assign {assign!r}; expected 'one-char' or 'two-char'"
            )
        self.env = Env(
            io=io,
            ct=ct,
            pp=pp,
            pw=pw,
            argv=argv,
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
            arrow_assign=(assign == "two-char"),
            plain_output=plain,
        )
        register_builtin_quad_funcs(self.env)
        self._defining_lines: Optional[List[str]] = None
        self._py_console_depth: int = 0
        self._py_globals: Optional[Dict[str, Any]] = None
        self._py_startup_loaded: bool = False
        self._proxy = SymbolProxy(self)

    # ------------------------------------------------------------------
    # Quad variable & state indicator accessors
    # ------------------------------------------------------------------

    @property
    def v(self) -> SymbolProxy:
        """Live symbol proxy (`v.A` / `v['A']` reads read-only array or callable wrapper)."""
        return self._proxy

    @property
    def si(self) -> List[str]:
        """Top-down state indicator lines (e.g., ['inner[1]*', 'outer[1]'])."""
        return [
            f"{frame.func.name}[{frame.funlc}]{'*' if frame.suspended else ''}"
            for frame in reversed(self.env.frames)
        ]

    @property
    def frames(self) -> Tuple[Frame, ...]:
        """Snapshot tuple of active/suspended Frames (including saved_bindings)."""
        return tuple(self.env.frames)

    @property
    def Qio(self) -> int:
        return self.env.io

    @Qio.setter
    def Qio(self, value: int) -> None:
        self.env.io = value

    @property
    def Qct(self) -> float:
        return self.env.ct

    @Qct.setter
    def Qct(self, value: float) -> None:
        self.env.ct = value

    @property
    def Qpp(self) -> int:
        return self.env.pp

    @Qpp.setter
    def Qpp(self, value: int) -> None:
        self.env.pp = value

    @property
    def Qpw(self) -> int:
        return self.env.pw

    @Qpw.setter
    def Qpw(self, value: int) -> None:
        self.env.pw = value

    # ------------------------------------------------------------------
    # Python <-> APL API & Workspace I/O
    # ------------------------------------------------------------------

    def let(self, **kwargs: Any) -> None:
        """Bind Python/NumPy values into the session symbol table (copied & frozen)."""
        for name, obj in kwargs.items():
            self.env.symtab.set_var(name, AplValue.from_python(obj))

    def get(self, name: str) -> np.ndarray:
        """Retrieve an APL variable as a fresh writable NumPy copy."""
        entry = self.env.symtab.get(name)
        if entry is None or entry.kind not in (SymbolKind.LV, SymbolKind.LBL):
            raise AplValueError(f"undefined variable '{name}'")
        assert isinstance(entry.value, AplValue)
        return entry.value.to_python()

    def register(self, name: str, fn: Callable[..., Any], *, valence: int = 1) -> None:
        """Register an opaque Python callable as an APL function (valence 0|1|2)."""
        pf = PyFunc(name=name, fn=fn, valence=valence)
        self.env.symtab.set_func(name, pf)

    def call(
        self,
        name: str,
        *args: Any,
        leave_suspended: bool = False,
    ) -> Optional[np.ndarray]:
        """Call an APL function (PyFunc or TradFunc) from Python.

        Error isolation invariant: on AplError, unwinds any frames pushed during
        this call back to the entry depth before re-raising (unless
        `leave_suspended=True`).
        """
        entry = self.env.symtab.get(name)
        if entry is None or entry.kind not in (
            SymbolKind.NF,
            SymbolKind.MF,
            SymbolKind.DF,
            SymbolKind.FN,
        ):
            raise AplValueError(f"undefined function '{name}'")
        if isinstance(entry.value, AplCallable):
            if len(args) not in (1, 2):
                raise AplSyntaxError(
                    f"function '{name}' expects 1 or 2 arguments, got {len(args)}"
                )
        else:
            assert isinstance(entry.value, (TradFunc, PyFunc))
            expected = entry.value.valence
            if len(args) != expected:
                raise AplSyntaxError(
                    f"function '{name}' expects {expected} argument(s), got {len(args)}"
                )

        apl_args = tuple(AplValue.from_python(a) for a in args)
        entry_depth = len(self.env.frames)
        try:
            res = call_function(entry.value, apl_args, self.env)
        except AplError:
            if not leave_suspended:
                self.env.unwind_to(entry_depth)
            raise
        if isinstance(res, AplValue):
            return res.to_python()
        return res

    def eval(
        self,
        line: str,
        *,
        print_result: bool = False,
        isolate_si: Optional[bool] = None,
    ) -> Optional[np.ndarray]:
        """Evaluate a line of APL and return a fresh writable NumPy copy (or None).

        Inside `)py` (or when `isolate_si=True`), errors unwind any newly pushed
        frames back to the entry depth so the outer suspended `si` stack is never
        mutated.
        """
        should_isolate = (self._py_console_depth > 0) if isolate_si is None else isolate_si
        entry_depth = len(self.env.frames)
        try:
            val = self.execute_line(line, print_result=print_result)
        except AplError:
            if should_isolate:
                self.env.unwind_to(entry_depth)
            raise
        return None if val is None else val.to_python()

    def __call__(self, expr: str, **bindings: Any) -> Optional[np.ndarray]:
        """Evaluate `expr` with optional temporary Python/NumPy variable bindings."""
        if not bindings:
            return self.eval(expr, print_result=False)

        saved: dict[str, Any] = {}
        for name in bindings:
            prev = self.env.symtab.get(name)
            saved[name] = prev if prev is not None else _MISSING

        try:
            for name, obj in bindings.items():
                self.env.symtab.set_var(name, AplValue.from_python(obj))
            return self.eval(expr, print_result=False)
        finally:
            for name, prev in saved.items():
                if prev is _MISSING:
                    self.env.symtab.delete(name)
                else:
                    self.env.symtab.set_raw(name, prev)

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Save workspace to a JSON + .npz archive (no pickle)."""
        return save_workspace(self, path)

    def load(self, path: str | os.PathLike[str]) -> Path:
        """Load workspace from a JSON + .npz archive (allow_pickle=False)."""
        return load_workspace(self, path)

    def py(self) -> None:
        """Open the interactive `)py` Python console attached to this Session."""
        run_py_console(self)

    # ------------------------------------------------------------------
    # Line execution, stream runner & interactive REPL
    # ------------------------------------------------------------------

    def execute_line(self, line: str, *, print_result: bool = True) -> Optional[AplValue]:
        """Lex and execute one line of APL input (including multi-line del definitions)."""
        raw = line.rstrip("\r\n")

        # Multi-line function definition mode (opened by a line starting with `G`)
        if self._defining_lines is not None:
            stripped = raw.strip()
            if stripped in ("G", "∇"):
                lines = self._defining_lines
                self._defining_lines = None
                define_tradfunc(lines, self.env)
                return None
            self._defining_lines.append(raw)
            return None

        tokens = tokenize(raw, arrow_assign=self.env.arrow_assign)
        if not tokens:
            return None

        if len(tokens) == 1 and tokens[0].kind == TokenKind.SYSCMD:
            cmd, arg = tokens[0].value  # type: ignore[misc]
            dispatch_syscmd(self, cmd, arg)
            return None

        # Open function definition mode on leading del (`G` / `∇`)
        if tokens[0].kind == TokenKind.DEL:
            if len(tokens) == 1:
                raise AplSyntaxError("missing function header after del")
            self._defining_lines = [raw]
            return None

        res = eval_tokens(tokens, self.env)
        if print_result and res.should_print and isinstance(res.value, AplValue):
            self.env.stdout.write(
                format_value(
                    res.value,
                    pp=self.env.pp,
                    pw=self.env.pw,
                    plain=self.env.plain_output,
                )
                + "\n"
            )
            self.env.stdout.flush()
        return res.value if isinstance(res.value, AplValue) else None

    def run_stream(
        self,
        stream: TextIO,
        *,
        print_results: bool = True,
        stop_on_error: bool = False,
        errors_to_stderr: bool = False,
    ) -> int:
        """Execute lines from a non-interactive text stream (files/pipes/QA).

        Returns exit status code (0 normally, or `exc.code` on Lexit / )off).
        """
        err_stream = self.env.stderr if errors_to_stderr else self.env.stdout
        for line in stream:
            if self._defining_lines is None and line.strip().startswith("#!"):
                continue
            try:
                self.execute_line(line, print_result=print_results)
            except SessionExit as exc:
                return exc.code
            except AplError as exc:
                err_stream.write(exc.format_message() + "\n")
                err_stream.flush()
                if stop_on_error:
                    raise
        if self._defining_lines is not None:
            lines = self._defining_lines
            self._defining_lines = None
            define_tradfunc(lines, self.env)
        return 0

    def repl(self, *, prompt: str = "      ", show_banner: bool = True) -> None:
        """Run an interactive APL REPL until )off, Lexit, or Ctrl-D (EOF)."""
        is_tty = (
            self.env.stdin is sys.stdin
            and hasattr(sys.stdin, "isatty")
            and sys.stdin.isatty()
        )
        if is_tty:
            try:
                import readline  # noqa: F401
            except ImportError:
                pass
            if show_banner:
                self.env.stdout.write(
                    f'napl {__version__}; '
                    'type ")help" for help, ")py" for Python\n'
                )
                self.env.stdout.flush()

        while True:
            cur_prompt = (
                f"[{len(self._defining_lines)}]   "
                if self._defining_lines is not None
                else prompt
            )
            try:
                if is_tty:
                    line = input(cur_prompt)
                else:
                    line = self.env.stdin.readline()
                    if line == "":
                        break
            except EOFError:
                if is_tty:
                    self.env.stdout.write("\n")
                    self.env.stdout.flush()
                break
            except KeyboardInterrupt:
                self._defining_lines = None
                self.env.stdout.write("\nInterrupt.\n")
                self.env.stdout.flush()
                continue

            try:
                self.execute_line(line, print_result=True)
            except SessionExit:
                break
            except AplError as exc:
                self.env.stderr.write(exc.format_message() + "\n")
                self.env.stderr.flush()
