# Copyright (C) 2026 Greg Johnson
# SPDX-License-Identifier: GPL-2.0-only

"""Command-line entry point for napl (aplette-compatible io=1 default)."""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from . import __version__
from .errors import AplError
from .session import Session
from .userfunc import SessionExit


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="napl",
        description="Python + NumPy APL interpreter (aplette-compatible touchtype ASCII)",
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


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    ns = parser.parse_args(argv)

    script_argv = ([ns.script] + list(ns.script_args)) if ns.script else []
    session = Session(io=ns.io, argv=script_argv)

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
                return session.run_stream(fh, print_results=True)
        except OSError as exc:
            sys.stderr.write(f"napl: {exc}\n")
            return 1

    if not sys.stdin.isatty():
        return session.run_stream(sys.stdin, print_results=True)

    session.repl(show_banner=not ns.no_banner)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
