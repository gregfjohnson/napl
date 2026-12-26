"""Zero-global Session API, basic system commands, and interactive REPL."""

from __future__ import annotations

import sys
from typing import Any, Callable, List, Optional, TextIO

import numpy as np

from .env import (
    DEFAULT_IO,
    DEFAULT_PP,
    DEFAULT_PW,
    Env,
    PyFunc,
    SymbolKind,
    TradFunc,
    _MISSING,
)
from .errors import AplDomainError, AplError, AplSyntaxError, AplValueError
from .evaluator import call_function, eval_tokens
from .fuzz import DEFAULT_CT
from .lexer import TokenKind, tokenize
from .primitives.format import format_value
from .userfunc import (
    check_not_on_si,
    define_tradfunc,
    read_function_file,
    register_builtin_quad_funcs,
)
from .values import AplValue


class SessionExit(Exception):
    """Raised internally by )off to exit the REPL / script cleanly."""


# Touchtype cheat sheet matching aplette/source/parser/font_map.c
_FONT_MAP: List[tuple[str, str]] = [
    ("1 2.3 4e5", "numbers"),
    ("`1 `2.3 `4e`5", "negative numbers"),
    ("+", "add"),
    ("-", "subtract"),
    ("X", "multiply"),
    ("%", "divide"),
    ("*", "power"),
    ("*@O", "log"),
    ("{", "assign"),
    ("I", "index (iota)"),
    ("R", "dimension (rho)"),
    ("|", "absolute value / residue"),
    (",", "ravel / catenate"),
    ("/", "reduce / compress"),
    ("-@/", "reduce on first axis"),
    ("\\", "scan / expand"),
    ("-@\\", "scan on first axis"),
    ("O@|", "rotate"),
    ("O@-", "rotate on first axis"),
    ("O@\\", "transpose"),
    ("%@L", "invert (domino)"),
    ("J", "outer product (J.)"),
    (".", "inner product"),
    ("A@| or H@|", "grade up"),
    ("V@| or G@|", "grade down"),
    ("J@N", "format"),
    ("B@J", "execute"),
    ("'", "quote (string)"),
    ("<", "less than"),
    ("<@= or $", "less than or equal"),
    ("=", "equal"),
    (">@= or &", "greater than or equal"),
    (">", "greater than"),
    ("/@= or #", "not equal"),
    ("L", "quad (Lio Lct Lpp Lpw Lav)"),
    ("}", "right arrow (branch)"),
    ("V", "or"),
    ("^", "and"),
    ("D", "floor / minimum"),
    ("S", "ceiling / maximum"),
    ("O", "circle (trig)"),
    ("!", "factorial / binomial"),
    ("N", "encode"),
    ("B", "decode"),
    ("Y", "take"),
    ("U", "drop"),
    ("E", "member of"),
    ("?", "roll / deal"),
    ("~", "not"),
    ("~@V", "nor"),
    ("~@^", "nand"),
    ("G", "del (function def)"),
    ("'@L", "quote quad"),
    ("J@C", "comment"),
]


def _format_font_map() -> str:
    half = (len(_FONT_MAP) + 1) // 2
    left = _FONT_MAP[:half]
    right = _FONT_MAP[half:]
    lw0 = max(len(k) for k, _ in left)
    lw1 = max(len(d) for _, d in left)
    rw0 = max(len(k) for k, _ in right) if right else 0
    lines: List[str] = []
    for idx in range(half):
        lk, ld = left[idx]
        lpart = f"{lk:>{lw0}} : {ld:<{lw1}}"
        if idx < len(right):
            rk, rd = right[idx]
            lines.append(f"{lpart} || {rk:>{rw0}} : {rd}")
        else:
            lines.append(lpart)
    return "\n".join(lines)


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
    ) -> None:
        self.env = Env(
            io=io,
            ct=ct,
            pp=pp,
            pw=pw,
            argv=argv,
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
        )
        register_builtin_quad_funcs(self.env)
        self._defining_lines: Optional[List[str]] = None

    # ------------------------------------------------------------------
    # Quad variable accessors
    # ------------------------------------------------------------------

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
    # Python <-> APL API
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
        ):
            raise AplValueError(f"undefined function '{name}'")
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
        return None if res is None else res.to_python()

    def eval(self, line: str, *, print_result: bool = False) -> Optional[np.ndarray]:
        """Evaluate a line of APL and return a fresh writable NumPy copy (or None)."""
        val = self.execute_line(line, print_result=print_result)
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

    # ------------------------------------------------------------------
    # Line execution & Milestone 1 system commands
    # ------------------------------------------------------------------

    def _run_syscmd(self, cmd: str, arg: str) -> None:
        out = self.env.stdout

        if cmd == "off":
            raise SessionExit()

        if cmd == "clear":
            self.env.clear_workspace()
            out.write("clear ws\n")
            out.flush()
            return

        if cmd == "vars":
            names = self.env.symtab.var_names()
            out.write(" ".join(names) + "\n")
            out.flush()
            return

        if cmd == "fns":
            names = self.env.symtab.fn_names()
            out.write(" ".join(names) + "\n")
            out.flush()
            return

        if cmd == "read":
            fname = arg.strip()
            if not fname:
                raise AplSyntaxError(")read requires a filename")
            read_function_file(fname, self.env)
            return

        if cmd == "erase":
            targets = arg.split()
            if not targets:
                raise AplSyntaxError(")erase requires at least one name")
            for name in targets:
                check_not_on_si(name, self.env)
                self.env.symtab.delete(name)
            return

        if cmd == "digits":
            if not arg.strip():
                out.write(f"was {self.env.pp}\n")
            else:
                val = self.execute_line(arg, print_result=False)
                if val is None:
                    raise AplSyntaxError(")digits expects an integer expression")
                prev = self.env.pp
                self.env.pp = val.as_int_scalar(self.env.ct)
                out.write(f"was {prev}\n")
            out.flush()
            return

        if cmd == "width":
            if not arg.strip():
                out.write(f"was {self.env.pw}\n")
            else:
                val = self.execute_line(arg, print_result=False)
                if val is None:
                    raise AplSyntaxError(")width expects an integer expression")
                prev = self.env.pw
                self.env.pw = val.as_int_scalar(self.env.ct)
                out.write(f"was {prev}\n")
            out.flush()
            return

        if cmd == "font":
            out.write(_format_font_map() + "\n")
            out.flush()
            return

        if cmd == "sic":
            self.env.unwind_to(0)
            return

        if cmd == "si":
            for frame in reversed(self.env.frames):
                marker = "*" if frame.suspended else ""
                out.write(f"{frame.func.name}[{frame.funlc}]{marker}\n")
            out.flush()
            return

        raise AplSyntaxError(f"unknown or unimplemented system command '){cmd}'")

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

        tokens = tokenize(raw)
        if not tokens:
            return None

        if len(tokens) == 1 and tokens[0].kind == TokenKind.SYSCMD:
            cmd, arg = tokens[0].value  # type: ignore[misc]
            self._run_syscmd(cmd, arg)
            return None

        # Open function definition mode on leading del (`G` / `∇`)
        if tokens[0].kind == TokenKind.DEL:
            if len(tokens) == 1:
                raise AplSyntaxError("missing function header after del")
            self._defining_lines = [raw]
            return None

        res = eval_tokens(tokens, self.env)
        if print_result and res.should_print and res.value is not None:
            self.env.stdout.write(
                format_value(res.value, pp=self.env.pp, pw=self.env.pw) + "\n"
            )
            self.env.stdout.flush()
        return res.value

    def run_stream(
        self,
        stream: TextIO,
        *,
        print_results: bool = True,
        stop_on_error: bool = False,
    ) -> None:
        """Execute lines from a non-interactive text stream (files/pipes/QA)."""
        for line in stream:
            if self._defining_lines is None and line.strip().startswith("#!"):
                continue
            try:
                self.execute_line(line, print_result=print_results)
            except SessionExit:
                break
            except AplError as exc:
                self.env.stdout.write(exc.format_message() + "\n")
                self.env.stdout.flush()
                if stop_on_error:
                    raise
        if self._defining_lines is not None:
            lines = self._defining_lines
            self._defining_lines = None
            define_tradfunc(lines, self.env)

    def repl(self, *, prompt: str = "      ", show_banner: bool = True) -> None:
        """Run an interactive APL REPL until )off or Ctrl-D (EOF)."""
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
                    f'pynapl 0.1.0; '
                    f'type ")font" for APL touchtype font, ")off" to exit\n'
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
