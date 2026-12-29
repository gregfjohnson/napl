# Copyright (C) 2026 Greg Johnson
# SPDX-License-Identifier: GPL-2.0-only

"""APL system commands, Python-native workspace serialization (JSON + .npz), and )py console.

Workspace format (DESIGN.md Section 1 & 9):
- Single zip archive (`<name>.napl` by default) containing:
    - `meta.json`: UTF-8 JSON metadata (format version, quad vars, var descriptors, TradFunc sources)
    - `arrays.npz`: NumPy compressed archive of non-empty variable arrays (loaded with allow_pickle=False)
- Zero pickle: safe, portable, and preserves exact shapes (including empty shapes) and dtypes.

)py Interactive Console (DESIGN.md Section 7):
- `code.InteractiveConsole` exposing `apl` (live Session), `v` (SymbolProxy), and `np` (NumPy).
- Works both at top-level and inside a suspended `si` frame; Ctrl-D returns to the exact APL prompt.
- Nested error isolation: `apl.eval(...)` inside `)py` unwinds only inner frames on AplError,
  leaving outer suspended `si` frames untouched.
"""

from __future__ import annotations

import builtins
import code
import contextlib
import inspect
import io
import json
import os
import sys
import zipfile
from collections.abc import MutableMapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np

from .env import PyFunc, SymbolKind, TradFunc
from .errors import AplDomainError, AplError, AplSyntaxError, AplValueError
from .userfunc import SessionExit, check_not_on_si, define_tradfunc, read_function_file
from .values import AplValue

if TYPE_CHECKING:
    from .session import Session

WORKSPACE_EXT = ".napl"
WORKSPACE_FORMAT = "napl-ws"
WORKSPACE_VERSION = 1

# Touchtype cheat sheet matching aplette/source/parser/font_map.c
_FONT_MAP: List[Tuple[str, str]] = [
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
    ("|", "abs / residue"),
    (",", "ravel / catenate"),
    ("/", "reduce / compress"),
    ("-@/", "reduce on first axis"),
    ("\\", "scan / expand"),
    ("-@\\", "scan on first axis"),
    ("O@|", "rotate"),
    ("O@-", "rotate on first axis"),
    ("O@\\", "transpose"),
    ("%@L", "invert (domino)"),
    ("J.", "outer product"),
    ("J", "bind / beside"),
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
    ("->", "right arrow (branch)"),
    ("<@>", "diamond (statement sep)"),
    ("{@{ ... }@}", "dfn (A=left, W=right)"),
    ("~@:", "commute / selfie"),
    ("J@:", "rank"),
    ("*@:", "power"),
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


def _format_aligned_pairs(items: List[Tuple[str, str]]) -> str:
    width = max(len(k) for k, _ in items)
    return "\n".join(f"{k:<{width}} - {desc}" for k, desc in items)


_HELP_TOPICS: List[Tuple[str, str]] = [
    ("font", "APL touchtype font"),
    ("command", '")" system commands'),
    ("circle", "monadic and dyadic O / ○ operations"),
    ("quad", "quad L / ⎕ variables and functions"),
]

_HELP_ALIASES: Dict[str, str] = {
    "fonts": "font",
    "commands": "command",
    "circles": "circle",
    "quads": "quad",
}

_COMMAND_HELP: List[Tuple[str, str]] = [
    (")clear", "clear workspace (reset vars, fns, and si)"),
    (")vars", "list defined variables"),
    (")fns", "list defined functions"),
    (")erase <names>", "erase one or more variables or functions"),
    (")save <file>", "save workspace to <file>.napl (JSON + .npz)"),
    (")load <file>", "clear workspace and load <file>.napl"),
    (")copy <file>", "copy vars and fns from <file>.napl (e.g. )copy modern)"),
    (")read <file>", "read function definition(s) from text file"),
    (")digits [n]", "query or set print precision (Lpp)"),
    (")width [n]", "query or set line wrap width (Lpw)"),
    (")si", "display state indicator (suspended call stack)"),
    (")sic", "clear state indicator (unwind call stack)"),
    (")py", "enter interactive Python console (exit() / Ctrl-D returns)"),
    (")help [topic]", "show help topics or help for a topic"),
    (")off", "exit napl"),
]

_CIRCLE_HELP: List[Tuple[str, str]] = [
    ("O x", "pi * x (monadic)"),
    ("0 O x", "sqrt(1 - x^2)"),
    ("1 O x / `1 O x", "sin(x) / arcsin(x)"),
    ("2 O x / `2 O x", "cos(x) / arccos(x)"),
    ("3 O x / `3 O x", "tan(x) / arctan(x)"),
    ("4 O x / `4 O x", "sqrt(1 + x^2) / sqrt(x^2 - 1)"),
    ("5 O x / `5 O x", "sinh(x) / arcsinh(x)"),
    ("6 O x / `6 O x", "cosh(x) / arccosh(x)"),
    ("7 O x / `7 O x", "tanh(x) / arctanh(x)"),
    ("8 O x / `8 O x", "sqrt(-1 - x^2) / -sqrt(-1 - x^2)"),
    ("9 O x / `9 O x", "real part Re(x) / identity x"),
    ("10 O x / `10 O x", "magnitude |x| / complex conjugate"),
    ("11 O x / `11 O x", "imaginary part Im(x) / i * x"),
    ("12 O x / `12 O x", "phase arg(x) (rad) / exp(i * x)"),
]

_QUAD_HELP: List[Tuple[str, str]] = [
    ("L / ⎕", "evaluated input (read) or display output (assign)"),
    ("'@L / ⍞", "raw character input (read) or output without newline (assign)"),
    ("Lio / ⎕IO", "index origin (0 or 1; default 1 in CLI, 0 in Python)"),
    ("Lct / ⎕CT", "comparison tolerance (default 1e-13; 0 for exact)"),
    ("Lpp / ⎕PP", "print precision (significant digits, default 9)"),
    ("Lpw / ⎕PW", "print width (line wrap column, default 72)"),
    ("Llx / ⎕LX", "latent expression executed automatically on )load"),
    ("Lav / ⎕AV", "atomic vector of 256 characters (read-only)"),
    ("Lts / ⎕TS", "timestamp [Y M D h m s ms] (read-only)"),
    ("Largv / ⎕ARGV", "script command-line arguments matrix (read-only)"),
    ("Lai / ⎕AI", "account info [0 0 0 0] (read-only)"),
    ("Lfx / ⎕FX", "fix function from character matrix -> function name"),
    ("Lcr / ⎕CR", "canonical representation of function name -> char matrix"),
    ("Lnc / ⎕NC", "name class: 0=unused, 1=label, 2=var, 3=fn"),
    ("Lnl / ⎕NL", "name list for class code(s) 1/2/3 -> char matrix"),
    ("Lex / ⎕EX", "expunge (erase) named vars/fns -> 1 if erased else 0"),
    ("Lexit / ⎕EXIT", "exit session with integer status code"),
    ("Lchdir / ⎕CHDIR", "change working directory -> 0 on success"),
]


def format_font_map(*, arrow_assign: bool = True) -> str:
    entries: List[Tuple[str, str]] = []
    for k, d in _FONT_MAP:
        if arrow_assign and k == "{":
            entries.append(("<-", d))
        elif arrow_assign and k == "{@{ ... }@}":
            entries.append(("{ ... }", d))
        else:
            entries.append((k, d))
    half = (len(entries) + 1) // 2
    left = entries[:half]
    right = entries[half:]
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


def format_help(topic: str = "", *, arrow_assign: bool = True) -> str:
    key = topic.strip().lower()
    if not key:
        return _format_aligned_pairs(
            [(f")help {name}", desc) for name, desc in _HELP_TOPICS]
        )
    key = _HELP_ALIASES.get(key, key)
    if key == "font":
        return format_font_map(arrow_assign=arrow_assign)
    if key == "command":
        return _format_aligned_pairs(_COMMAND_HELP)
    if key == "circle":
        return _format_aligned_pairs(_CIRCLE_HELP)
    if key == "quad":
        return _format_aligned_pairs(_QUAD_HELP)
    raise AplSyntaxError(f"unknown help topic '{topic.strip()}'; try )help")


# ---------------------------------------------------------------------------
# Live Symbol Proxy (`v` in )py and `session.v`)
# ---------------------------------------------------------------------------


class SymbolProxy:
    """Live proxy over a Session's dynamic symbol table (avoiding Python builtin shadowing).

    - Reading `v.A` or `v['A']`:
        * Variable / label -> returns the internal read-only ndarray directly
          (zero copy; Python cannot silently mutate APL state).
        * Function -> returns a callable wrapper delegating to `session.call(name, *args)`.
    - Writing `v.A = obj` or `v['A'] = obj`:
        * Validates dtype, copies & freezes read-only via `AplValue.from_python(obj)`,
          and installs into the live symbol table.
    - Deleting `del v.A` or `del v['A']`:
        * Removes symbol (respecting `sichk`).
    """

    def __init__(self, session: Session) -> None:
        object.__setattr__(self, "_session", session)
        object.__setattr__(self, "_py_globals_stack", [])

    def _get_symbol(self, name: str, *, for_item: bool) -> Any:
        session: Session = object.__getattribute__(self, "_session")
        entry = session.env.symtab.get(name)
        if entry is None:
            if for_item:
                raise KeyError(name)
            raise AttributeError(f"APL symbol '{name}' is not defined")

        if entry.kind in (SymbolKind.LV, SymbolKind.LBL):
            assert isinstance(entry.value, AplValue)
            return entry.value.arr  # read-only ndarray directly

        if entry.kind in (SymbolKind.NF, SymbolKind.MF, SymbolKind.DF, SymbolKind.FN):
            def _wrapper(*args: Any) -> Any:
                return session.call(name, *args)

            _wrapper.__name__ = name
            return _wrapper

        raise AttributeError(f"unsupported symbol kind for '{name}'")

    def _set_symbol(self, name: str, value: Any) -> None:
        session: Session = object.__getattribute__(self, "_session")
        apl_val = AplValue.from_python(value)
        session.env.symtab.set_var(name, apl_val)

    def _del_symbol(self, name: str, *, for_item: bool) -> None:
        session: Session = object.__getattribute__(self, "_session")
        entry = session.env.symtab.get(name)
        if entry is None:
            if for_item:
                raise KeyError(name)
            raise AttributeError(f"APL symbol '{name}' is not defined")
        if entry.kind in (SymbolKind.NF, SymbolKind.MF, SymbolKind.DF):
            check_not_on_si(name, session.env)
        session.env.symtab.delete(name)

    def push(self, *names: str, **kwargs: Any) -> None:
        """Explicitly push Python variables into the live APL symbol table.

        Usage inside )py (or Python):
            v.push("x", "y")      # looks up x, y in current )py globals (or caller locals)
            v.push(z=arr * 2)     # binds keyword arguments directly into APL
        """
        stack: List[Dict[str, Any]] = object.__getattribute__(self, "_py_globals_stack")
        if names:
            if stack:
                src: Dict[str, Any] = stack[-1]
            else:
                caller = inspect.currentframe()
                caller = caller.f_back if caller is not None else None
                src = caller.f_locals if caller is not None else {}
            for name in names:
                if name not in src:
                    raise NameError(f"Python variable '{name}' is not defined")
                self._set_symbol(name, src[name])
        for name, val in kwargs.items():
            self._set_symbol(name, val)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return self._get_symbol(name, for_item=False)

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_"):
            raise AttributeError(f"cannot set private attribute '{name}' on SymbolProxy")
        self._set_symbol(name, value)

    def __delattr__(self, name: str) -> None:
        if name.startswith("_"):
            raise AttributeError(name)
        self._del_symbol(name, for_item=False)

    def __getitem__(self, name: str) -> Any:
        return self._get_symbol(name, for_item=True)

    def __setitem__(self, name: str, value: Any) -> None:
        self._set_symbol(name, value)

    def __delitem__(self, name: str) -> None:
        self._del_symbol(name, for_item=True)

    def __contains__(self, name: object) -> bool:
        if not isinstance(name, str):
            return False
        session: Session = object.__getattribute__(self, "_session")
        return name in session.env.symtab

    def __len__(self) -> int:
        session: Session = object.__getattribute__(self, "_session")
        return len(session.env.symtab.all_names())

    def __iter__(self) -> Iterator[str]:
        session: Session = object.__getattribute__(self, "_session")
        return iter(session.env.symtab.all_names())

    def __dir__(self) -> List[str]:
        session: Session = object.__getattribute__(self, "_session")
        return session.env.symtab.all_names()

    def __repr__(self) -> str:
        session: Session = object.__getattribute__(self, "_session")
        vnames = session.env.symtab.var_names()
        fnames = session.env.symtab.fn_names()
        return f"<AplSymbols vars={vnames} fns={fnames}>"


# ---------------------------------------------------------------------------
# Workspace serialization: )save & )load (JSON metadata + NumPy .npz, no pickle)
# ---------------------------------------------------------------------------


def _resolve_save_path(path: str | os.PathLike[str]) -> Path:
    p = Path(path)
    if p.suffix == "":
        return p.with_suffix(WORKSPACE_EXT)
    return p


_BUNDLED_WS_DIR = Path(__file__).resolve().parent / "workspaces"


def _resolve_load_path(path: str | os.PathLike[str]) -> Path:
    p = Path(path)
    if p.exists():
        return p
    if p.suffix == "":
        alt = p.with_suffix(WORKSPACE_EXT)
        if alt.exists():
            return alt
        # Fallback: check bundled standard workspaces (e.g. `)load modern`)
        bundled = _BUNDLED_WS_DIR / alt.name
        if bundled.exists():
            return bundled
    return p


def save_workspace(session: Session, path: str | os.PathLike[str]) -> Path:
    """Save session variables, TradFuncs, and quad vars as JSON + .npz (no pickle)."""
    out_path = _resolve_save_path(path)
    env = session.env

    vars_meta: List[Dict[str, Any]] = []
    arrays_to_store: Dict[str, np.ndarray] = {}
    fns_meta: List[Dict[str, Any]] = []
    skipped_pyfuncs: List[str] = []

    var_idx = 0
    for name in env.symtab.all_names():
        entry = env.symtab.get(name)
        if entry is None:
            continue
        if entry.kind == SymbolKind.LV and isinstance(entry.value, AplValue):
            val = entry.value
            kind = "char" if val.is_char else ("complex" if val.is_complex else "num")
            shape = list(val.shape)
            if val.size > 0:
                key = f"v{var_idx}"
                var_idx += 1
                arrays_to_store[key] = val.arr
            else:
                key = None
            vars_meta.append({"name": name, "kind": kind, "shape": shape, "key": key})
        elif isinstance(entry.value, TradFunc):
            fns_meta.append({"name": name, "source_lines": list(entry.value.source_lines)})
        elif isinstance(entry.value, PyFunc):
            skipped_pyfuncs.append(name)

    lx_str = "".join(env.lx.arr.ravel().tolist()) if env.lx.size > 0 else ""

    meta = {
        "format": WORKSPACE_FORMAT,
        "version": WORKSPACE_VERSION,
        "quad": {
            "io": env.io,
            "ct": env.ct,
            "pp": env.pp,
            "pw": env.pw,
            "lx": lx_str,
        },
        "vars": vars_meta,
        "fns": fns_meta,
    }

    npz_buf = io.BytesIO()
    np.savez(npz_buf, **arrays_to_store)
    npz_bytes = npz_buf.getvalue()

    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("meta.json", json.dumps(meta, indent=2).encode("utf-8"))
            zf.writestr("arrays.npz", npz_bytes)
    except OSError as exc:
        raise AplDomainError(f"cannot save workspace '{out_path}': {exc}") from exc

    if skipped_pyfuncs:
        env.stderr.write(
            f"Note: Python-registered functions not serialized: {' '.join(skipped_pyfuncs)}\n"
        )
        env.stderr.flush()

    return out_path


def load_workspace(session: Session, path: str | os.PathLike[str]) -> Path:
    """Load a napl JSON + .npz workspace (allow_pickle=False) and run Llx if set."""
    in_path = _resolve_load_path(path)
    if not in_path.exists():
        raise AplDomainError(f"workspace file not found: '{in_path}'")

    try:
        with zipfile.ZipFile(in_path, "r") as zf:
            meta = json.loads(zf.read("meta.json").decode("utf-8"))
            npz_bytes = zf.read("arrays.npz")
    except (OSError, KeyError, zipfile.BadZipFile, json.JSONDecodeError) as exc:
        raise AplDomainError(f"invalid workspace file '{in_path}': {exc}") from exc

    if meta.get("format") != WORKSPACE_FORMAT or meta.get("version") != WORKSPACE_VERSION:
        raise AplDomainError(
            f"unsupported workspace format {meta.get('format')!r} v{meta.get('version')!r}"
        )

    env = session.env
    env.clear_workspace()

    quad = meta.get("quad", {})
    if "io" in quad:
        env.io = int(quad["io"])
    if "ct" in quad:
        env.ct = float(quad["ct"])
    if "pp" in quad:
        env.pp = int(quad["pp"])
    if "pw" in quad:
        env.pw = int(quad["pw"])
    lx_str = str(quad.get("lx", ""))
    env.lx = AplValue.from_str(lx_str) if lx_str else AplValue.empty_char((0,))

    with np.load(io.BytesIO(npz_bytes), allow_pickle=False) as npz:
        for var_desc in meta.get("vars", []):
            name = str(var_desc["name"])
            kind = str(var_desc["kind"])
            shape = tuple(int(d) for d in var_desc["shape"])
            key = var_desc.get("key")
            if key is None:
                if kind == "char":
                    val = AplValue.empty_char(shape)
                elif kind == "complex":
                    val = AplValue.empty_complex(shape)
                else:
                    val = AplValue.empty_num(shape)
            else:
                raw_arr = np.array(npz[key], copy=True)
                val = AplValue.from_array_unchecked(raw_arr)
            env.symtab.set_var(name, val)

    for fn_desc in meta.get("fns", []):
        source_lines = [str(ln) for ln in fn_desc["source_lines"]]
        define_tradfunc(source_lines, env)

    # Execute latent expression Llx if non-empty
    if lx_str.strip():
        session.execute_line(lx_str, print_result=True)

    return in_path


def copy_workspace(session: Session, path: str | os.PathLike[str]) -> Path:
    """Copy vars and TradFuncs from a workspace archive into the current Session without clearing."""
    in_path = _resolve_load_path(path)
    if not in_path.exists():
        raise AplDomainError(f"workspace file not found: '{in_path}'")

    try:
        with zipfile.ZipFile(in_path, "r") as zf:
            meta = json.loads(zf.read("meta.json").decode("utf-8"))
            npz_bytes = zf.read("arrays.npz")
    except (OSError, KeyError, zipfile.BadZipFile, json.JSONDecodeError) as exc:
        raise AplDomainError(f"invalid workspace file '{in_path}': {exc}") from exc

    if meta.get("format") != WORKSPACE_FORMAT or meta.get("version") != WORKSPACE_VERSION:
        raise AplDomainError(
            f"unsupported workspace format {meta.get('format')!r} v{meta.get('version')!r}"
        )

    env = session.env
    with np.load(io.BytesIO(npz_bytes), allow_pickle=False) as npz:
        for var_desc in meta.get("vars", []):
            name = str(var_desc["name"])
            kind = str(var_desc["kind"])
            shape = tuple(int(d) for d in var_desc["shape"])
            key = var_desc.get("key")
            if key is None:
                if kind == "char":
                    val = AplValue.empty_char(shape)
                elif kind == "complex":
                    val = AplValue.empty_complex(shape)
                else:
                    val = AplValue.empty_num(shape)
            else:
                raw_arr = np.array(npz[key], copy=True)
                val = AplValue.from_array_unchecked(raw_arr)
            env.symtab.set_var(name, val)

    for fn_desc in meta.get("fns", []):
        source_lines = [str(ln) for ln in fn_desc["source_lines"]]
        define_tradfunc(source_lines, env)

    return in_path


# ---------------------------------------------------------------------------
# )py Interactive Console (`code.InteractiveConsole`)
# ---------------------------------------------------------------------------


class _ReadThroughLocals(MutableMapping):
    """Layered namespace for )py: reads fall through to live APL symbols; writes stay in Python.

    Lookup priority on read (`LOAD_NAME`):
        1. Python globals (`py_globals`: imports, defs, `apl`, `v`, `np`, bare Python assignments)
        2. Python builtins (`sum`, `min`, `max`, `id`, `list`, ...) — never shadowed by APL names!
        3. Live APL symbol table (`v[name]`: read-only ndarray for vars, callable for fns)
    Writes (`STORE_NAME`) and deletes (`DELETE_NAME`) operate strictly on `py_globals` so
    Python scratch variables/imports/loops never pollute the APL workspace. Use `v.y = ...`
    or `v.push("y")` to write back into APL.
    """

    def __init__(self, session: Session, py_globals: Dict[str, Any]) -> None:
        self._session = session
        self._py_globals = py_globals

    def __getitem__(self, key: str) -> Any:
        if key in self._py_globals:
            return self._py_globals[key]
        if key in builtins.__dict__:
            return builtins.__dict__[key]
        if key in self._session.env.symtab:
            return self._session.v[key]
        raise KeyError(key)

    def __setitem__(self, key: str, value: Any) -> None:
        self._py_globals[key] = value

    def __delitem__(self, key: str) -> None:
        del self._py_globals[key]

    def __iter__(self) -> Iterator[str]:
        seen = set(self._py_globals.keys())
        yield from self._py_globals.keys()
        for name in self._session.env.symtab.all_names():
            if name not in seen and name not in builtins.__dict__:
                seen.add(name)
                yield name

    def __len__(self) -> int:
        return sum(1 for _ in self)


class _AplPythonConsole(code.InteractiveConsole):
    """InteractiveConsole wired to a Session's I/O streams, read-through APL locals, and error isolation."""

    def __init__(
        self,
        session: Session,
        py_globals: Dict[str, Any],
        layered_locals: _ReadThroughLocals,
    ) -> None:
        super().__init__(locals=py_globals)
        self._session = session
        self._py_globals = py_globals
        self._layered_locals = layered_locals
        self._is_tty = (
            session.env.stdin is sys.stdin
            and hasattr(sys.stdin, "isatty")
            and sys.stdin.isatty()
        )

    def raw_input(self, prompt: str = "") -> str:
        if self._is_tty:
            return input(prompt)
        line = self._session.env.stdin.readline()
        if line == "":
            raise EOFError()
        return line.rstrip("\r\n")

    def write(self, data: str) -> None:
        self._session.env.stderr.write(data)
        self._session.env.stderr.flush()

    def runcode(self, code_obj: Any) -> None:
        # Redirect print() output to session.env.stdout while running Python code.
        # Pass (py_globals, layered_locals) so top-level bare reads fall through to APL
        # while writes/imports/defs stay cleanly in py_globals.
        with contextlib.redirect_stdout(self._session.env.stdout), contextlib.redirect_stderr(
            self._session.env.stderr
        ):
            try:
                exec(code_obj, self._py_globals, self._layered_locals)
            except (EOFError, SystemExit):
                # Typing exit()/quit()/sys.exit() inside )py returns cleanly to APL
                raise EOFError()
            except Exception:
                self.showtraceback()


class _ReturnToApl:
    """Safe exit()/quit() replacement for )py that returns to APL without closing sys.stdin.

    Python's builtin site.Quitter closes sys.stdin before raising SystemExit,
    which would break subsequent input() calls after returning to the APL REPL.
    """

    def __call__(self, code: Any = None) -> None:
        raise EOFError()

    def __repr__(self) -> str:
        return "Use exit() or Ctrl-D (i.e. EOF) to return to APL"


def _get_pythonstartup_path() -> Optional[Path]:
    """Return expanded PYTHONSTARTUP Path if set and pointing to an existing file."""
    raw = os.environ.get("PYTHONSTARTUP", "").strip()
    if not raw:
        return None
    p = Path(raw).expanduser()
    return p if p.is_file() else None


def run_py_console(session: Session) -> None:
    """Drop into an interactive Python console with live (apl, v, np) handles.

    Bare top-level reads fall through to live APL symbols (without shadowing Python
    builtins). Writes stay in Python and persist across `)py` round-trips within the
    same Session; use `v.y = ...` or `v.push("y")` to export to APL.
    Ctrl-D (or exit()/quit()) returns to the exact APL prompt, preserving `si`.
    Nested `apl.eval(...)` calls inside `)py` automatically isolate `si` errors.
    """
    if session._py_globals is None:
        _return = _ReturnToApl()

        def _run_startup(path: Optional[str | os.PathLike[str]] = None) -> None:
            """Execute PYTHONSTARTUP (or an explicit Python script) into )py globals."""
            is_default = path is None
            if path is None:
                raw = os.environ.get("PYTHONSTARTUP", "").strip()
                if not raw:
                    raise FileNotFoundError("PYTHONSTARTUP is not set")
                target = Path(raw).expanduser()
            else:
                target = Path(path).expanduser()
            src = target.read_text(encoding="utf-8")
            assert session._py_globals is not None
            exec(compile(src, str(target), "exec"), session._py_globals)
            if is_default:
                session._py_startup_loaded = True

        session._py_globals = {
            "__name__": "__console__",
            "__doc__": None,
            "apl": session,
            "v": session.v,
            "np": np,
            "startup": _run_startup,
            "exit": _return,
            "quit": _return,
        }
    py_globals = session._py_globals
    layered_locals = _ReadThroughLocals(session, py_globals)
    console = _AplPythonConsole(session, py_globals, layered_locals)
    is_tty = console._is_tty

    if is_tty:
        banner_lines = [
            "napl Python console — bare reads see APL symbols; write back via v.name = ... or v.push('name')",
            "Locals: apl (Session), v (SymbolProxy), np (NumPy). Ctrl-D or exit() to return to APL.",
        ]
        startup_path = _get_pythonstartup_path()
        if startup_path is not None and not session._py_startup_loaded:
            banner_lines.append(
                f"Type startup() to run {startup_path} (PYTHONSTARTUP)."
            )
        banner = "\n".join(banner_lines)
    else:
        banner = ""
    exitmsg = "Returning to APL." if is_tty else ""

    proxy_stack: List[Dict[str, Any]] = object.__getattribute__(session.v, "_py_globals_stack")
    proxy_stack.append(py_globals)
    session._py_console_depth += 1
    prev_completer = None
    readline_mod = None
    if is_tty:
        try:
            import readline
            import rlcompleter

            readline_mod = readline
            prev_completer = readline.get_completer()

            class _AplCompleter(rlcompleter.Completer):
                def global_matches(self, text: str) -> List[str]:
                    matches = super().global_matches(text)
                    seen = set(matches)
                    for name in session.env.symtab.all_names():
                        if name.startswith(text) and name not in seen:
                            seen.add(name)
                            matches.append(name)
                    return matches

            readline.set_completer(_AplCompleter(py_globals).complete)
            readline.parse_and_bind("tab: complete")
        except ImportError:
            readline_mod = None
    try:
        # Pass exitmsg="" so Python 3.13+'s try/finally in InteractiveConsole.interact
        # does not emit exitmsg before EOFError propagates; emit it once below.
        console.interact(banner=banner, exitmsg="")
    except EOFError:
        pass
    finally:
        if readline_mod is not None:
            readline_mod.set_completer(prev_completer)
        session._py_console_depth -= 1
        proxy_stack.pop()
    if is_tty and exitmsg:
        console.write(exitmsg + "\n")


# ---------------------------------------------------------------------------
# System command dispatcher
# ---------------------------------------------------------------------------


def dispatch_syscmd(session: Session, cmd: str, arg: str) -> None:
    """Execute a system command (`)cmd arg`) on `session`."""
    env = session.env
    out = env.stdout

    if cmd == "off":
        raise SessionExit(0)

    if cmd == "clear":
        env.clear_workspace()
        out.write("clear ws\n")
        out.flush()
        return

    if cmd == "vars":
        names = env.symtab.var_names()
        out.write(" ".join(names) + "\n")
        out.flush()
        return

    if cmd == "fns":
        names = env.symtab.fn_names()
        out.write(" ".join(names) + "\n")
        out.flush()
        return

    if cmd == "read":
        fname = arg.strip()
        if not fname:
            raise AplSyntaxError(")read requires a filename")
        read_function_file(fname, env)
        return

    if cmd == "save":
        fname = arg.strip()
        if not fname:
            raise AplSyntaxError(")save requires a workspace filename")
        saved = save_workspace(session, fname)
        out.write(f"saved {saved}\n")
        out.flush()
        return

    if cmd == "load":
        fname = arg.strip()
        if not fname:
            raise AplSyntaxError(")load requires a workspace filename")
        loaded = load_workspace(session, fname)
        out.write(f"loaded {loaded}\n")
        out.flush()
        return

    if cmd == "copy":
        fname = arg.strip()
        if not fname:
            raise AplSyntaxError(")copy requires a workspace filename")
        copied = copy_workspace(session, fname)
        out.write(f"copied {copied}\n")
        out.flush()
        return

    if cmd == "py":
        run_py_console(session)
        return

    if cmd == "erase":
        targets = arg.split()
        if not targets:
            raise AplSyntaxError(")erase requires at least one name")
        for name in targets:
            check_not_on_si(name, env)
            env.symtab.delete(name)
        return

    if cmd == "digits":
        if not arg.strip():
            out.write(f"was {env.pp}\n")
        else:
            val = session.execute_line(arg, print_result=False)
            if val is None:
                raise AplSyntaxError(")digits expects an integer expression")
            prev = env.pp
            env.pp = val.as_int_scalar(env.ct)
            out.write(f"was {prev}\n")
        out.flush()
        return

    if cmd == "width":
        if not arg.strip():
            out.write(f"was {env.pw}\n")
        else:
            val = session.execute_line(arg, print_result=False)
            if val is None:
                raise AplSyntaxError(")width expects an integer expression")
            prev = env.pw
            env.pw = val.as_int_scalar(env.ct)
            out.write(f"was {prev}\n")
        out.flush()
        return

    if cmd == "help":
        out.write(format_help(arg, arrow_assign=env.arrow_assign) + "\n")
        out.flush()
        return

    if cmd == "sic":
        env.unwind_to(0)
        return

    if cmd == "si":
        for line in session.si:
            out.write(line + "\n")
        out.flush()
        return

    raise AplSyntaxError(f"unknown or unimplemented system command '){cmd}'")
