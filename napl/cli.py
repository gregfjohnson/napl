# Copyright (C) 2026 Greg Johnson
# SPDX-License-Identifier: GPL-2.0-only

"""Command-line entry point for napl (aplette-compatible io=1 default)."""

from __future__ import annotations

import argparse
import errno
import os
import sys
from typing import List, Optional

import numpy as np

from . import __version__
from .errors import AplError
from .session import Session
from .userfunc import SessionExit
from .values import AplValue, CHAR_DTYPE, COMPLEX_DTYPE, NUM_DTYPE


def _parse_num_token(tok: str) -> float | complex:
    """Parse one numeric token from stdin (supports -, `, ¯, e-notation, and aJb complex)."""
    norm = tok.replace("`", "-").replace("¯", "-")
    j_idx = -1
    for sep in ("J", "j"):
        pos = norm.find(sep)
        if pos != -1:
            j_idx = pos
            break
    try:
        if j_idx != -1:
            re_s = norm[:j_idx]
            im_s = norm[j_idx + 1 :]
            if not re_s or not im_s:
                raise ValueError(f"invalid number {tok!r}")
            re_v = float(re_s)
            im_v = float(im_s)
            return complex(re_v, im_v) if im_v != 0.0 else re_v
        return float(norm)
    except ValueError as exc:
        raise ValueError(f"invalid number in stdin: {tok!r}") from exc


def _parse_stdin_nums(text: str) -> AplValue:
    """Parse whitespace-separated numbers from stdin into a 1D vector or 2D matrix."""
    non_blank = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not non_blank:
        return AplValue.empty_num((0,))

    rows = [[_parse_num_token(tok) for tok in ln.split()] for ln in non_blank]
    if len(rows) == 1:
        return AplValue.vector_num(rows[0])
    if all(len(r) == 1 for r in rows):
        return AplValue.vector_num([r[0] for r in rows])
    ncol = len(rows[0])
    if all(len(r) == ncol for r in rows):
        has_complex = any(isinstance(v, complex) for r in rows for v in r)
        dtype = COMPLEX_DTYPE if has_complex else NUM_DTYPE
        return AplValue.from_numeric_array(np.array(rows, dtype=dtype))
    return AplValue.vector_num([v for r in rows for v in r])


def _parse_stdin_text(text: str) -> AplValue:
    """Parse lines from stdin into a 2D right-padded character matrix."""
    lines = text.splitlines()
    if not lines:
        return AplValue.empty_char((0, 0))
    width = max(len(ln) for ln in lines)
    if width == 0:
        return AplValue.empty_char((len(lines), 0))
    grid = np.array([list(ln.ljust(width)) for ln in lines], dtype=CHAR_DTYPE)
    return AplValue.from_array_unchecked(grid)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="napl",
        description="Python + NumPy APL interpreter (touchtype ASCII & Unicode)",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "-e",
        "--eval",
        action="append",
        default=[],
        metavar="EXPR",
        help="Evaluate an APL expression and print its result (may be repeated)",
    )
    parser.add_argument(
        "--io",
        type=int,
        choices=(0, 1),
        default=1,
        help="Initial index origin Lio (default: 1 for aplette compatibility)",
    )
    parser.add_argument(
        "--assign",
        choices=("one-char", "two-char"),
        default=None,
        help=(
            "Assignment/dfn lexeme pair: 'two-char' ('<-' assign, { ... } dfn) or "
            "'one-char' ('{' assign, {@{ ... }@} dfn). Overrides NAPL_ASSIGN env var "
            "(default: two-char)."
        ),
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help="Format numeric output with ASCII '-' instead of '`' and disable line wrapping",
    )
    stdin_group = parser.add_mutually_exclusive_group()
    stdin_group.add_argument(
        "--in",
        dest="stdin_mode",
        choices=("nums", "text"),
        default=None,
        help=(
            "Slurp stdin into variable 'stdin' before running -e or script "
            "('nums': 1D/2D numeric array; 'text': 2D char matrix)"
        ),
    )
    stdin_group.add_argument(
        "-l",
        "--lines",
        action="store_true",
        help="Run -e expression(s) once per stdin line, binding each line to 'line'",
    )
    parser.add_argument(
        "--no-banner",
        action="store_true",
        help="Suppress the interactive startup banner",
    )
    parser.add_argument(
        "script",
        nargs="?",
        help="Optional APL script file to execute",
    )
    parser.add_argument(
        "script_args",
        nargs=argparse.REMAINDER,
        help="Arguments exposed to the script via Largv",
    )
    return parser


def _run_cli(ns: argparse.Namespace, session: Session) -> int:
    if ns.lines:
        if not ns.eval:
            sys.stderr.write("napl: --lines requires -e/--eval\n")
            return 2
        if ns.script:
            sys.stderr.write("napl: --lines cannot be combined with a script file\n")
            return 2
        for raw_line in sys.stdin:
            text = raw_line.rstrip("\r\n")
            line_arr = np.array(list(text), dtype=CHAR_DTYPE)
            session.env.symtab.set_var("line", AplValue.from_array_unchecked(line_arr))
            for expr in ns.eval:
                try:
                    session.execute_line(expr, print_result=True)
                except SessionExit as exc:
                    return exc.code
                except AplError as exc:
                    sys.stderr.write(exc.format_message() + "\n")
                    return 1
        return 0

    if ns.stdin_mode is not None:
        if not ns.eval and not ns.script:
            sys.stderr.write("napl: --in requires -e/--eval or a script file\n")
            return 2
        raw_stdin = sys.stdin.read()
        try:
            stdin_val = (
                _parse_stdin_nums(raw_stdin)
                if ns.stdin_mode == "nums"
                else _parse_stdin_text(raw_stdin)
            )
        except ValueError as exc:
            sys.stderr.write(f"napl: {exc}\n")
            return 1
        session.env.symtab.set_var("stdin", stdin_val)

    if ns.eval:
        for expr in ns.eval:
            try:
                session.execute_line(expr, print_result=True)
            except SessionExit as exc:
                return exc.code
            except AplError as exc:
                sys.stderr.write(exc.format_message() + "\n")
                return 1
        return 0

    if ns.script:
        try:
            with open(ns.script, "r", encoding="utf-8") as fh:
                return session.run_stream(
                    fh,
                    print_results=True,
                    stop_on_error=True,
                    errors_to_stderr=True,
                )
        except AplError:
            return 1
        except OSError as exc:
            sys.stderr.write(f"napl: {exc}\n")
            return 1

    if not sys.stdin.isatty():
        try:
            return session.run_stream(
                sys.stdin,
                print_results=True,
                stop_on_error=True,
                errors_to_stderr=True,
            )
        except AplError:
            return 1

    session.repl(show_banner=not ns.no_banner)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    ns = parser.parse_args(argv)

    if ns.assign is not None:
        assign = ns.assign
    else:
        env_assign = os.environ.get("NAPL_ASSIGN", "").strip().lower()
        if not env_assign:
            assign = "two-char"
        elif env_assign in ("one-char", "two-char"):
            assign = env_assign
        else:
            sys.stderr.write(
                f"napl: invalid NAPL_ASSIGN={env_assign!r} (expected 'one-char' or 'two-char')\n"
            )
            return 2

    script_argv = ([ns.script] + list(ns.script_args)) if ns.script else []
    session = Session(io=ns.io, argv=script_argv, assign=assign, plain=ns.plain)

    try:
        return _run_cli(ns, session)
    except OSError as exc:
        if not (
            isinstance(exc, BrokenPipeError)
            or (sys.platform == "win32" and exc.errno == errno.EINVAL)
        ):
            raise
        try:
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, sys.stdout.fileno())
            os.close(devnull)
        except OSError:
            pass
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
