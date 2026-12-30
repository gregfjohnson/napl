# Copyright (C) 2026 Greg Johnson
# SPDX-License-Identifier: GPL-2.0-only

"""Milestone 3 unit tests: del tradfns, dynamic scoping, branches, si/sic, Lfx/Lcr, deep recursion."""

from __future__ import annotations

import io
import sys

import numpy as np
import pytest

from napl import (
    AplDomainError,
    AplError,
    AplImplicitError,
    AplSyntaxError,
    AplValueError,
    Session,
)


def _define(sess: Session, src: str) -> None:
    """Helper to feed a multi-line APL definition into a Session."""
    sess.run_stream(io.StringIO(src.strip() + "\n"), print_results=False, stop_on_error=True)


class TestTradFuncBasics:
    def test_niladic_monadic_dyadic_and_void_functions(self) -> None:
        out = io.StringIO()
        s = Session(io=1, assign="one-char", stdout=out)

        _define(
            s,
            """
G ping
'pong'
G
G r { fortytwo
r { 42
G
G z { dbl x
z { 2 X x
G
G z { a add b
z { a + b
G
            """,
        )

        s.execute_line("ping")
        assert out.getvalue() == "pong\n"
        assert s("fortytwo") == 42.0
        assert s("dbl 21") == 42.0
        assert s("10 add 32") == 42.0
        assert s("dbl 10 add 11") == 42.0

        # Void function used as value raises AplValueError
        with pytest.raises(AplValueError):
            s("1 + ping")

    def test_dynamic_scoping_and_shadowing(self) -> None:
        s = Session(io=1, assign="one-char")
        s.let(x=1.0, y=2.0, loc=3.0)

        _define(
            s,
            """
G r { inner
r { x + loc
G
G r { outer x; loc
loc { 100
r { inner
G
            """,
        )

        # Dynamic scoping: `inner` sees `outer`'s shadowed `x=10` and `loc=100`!
        assert s("outer 10") == 110.0
        # Globals restored in LIFO order
        assert s.get("x") == 1.0
        assert s.get("y") == 2.0
        assert s.get("loc") == 3.0

    def test_labels_branches_and_recursion(self) -> None:
        s = Session(io=1, assign="one-char")
        s.let(big=47.0, n=19.0)

        _define(
            s,
            """
G z { fac n
->(n > 1) / big
z { 1
->0
big: z { n X fac n - 1
G
            """,
        )

        assert s("fac 5") == 120.0
        assert s("fac 0") == 1.0
        assert s.get("big") == 47.0
        assert s.get("n") == 19.0

    def test_deep_recursion_exceeding_python_recursion_limit(self) -> None:
        """Explicit Frame trampoline must handle APL recursion deeper than sys.getrecursionlimit()."""
        s = Session(io=1, assign="one-char")
        _define(
            s,
            """
G z { sumdown n
->(n > 0) / rec
z { 0
->0
rec: z { n + sumdown n - 1
G
            """,
        )

        depth = sys.getrecursionlimit() + 300
        res = s(f"sumdown {depth}")
        assert res == float(depth * (depth + 1) // 2)
        assert len(s.env.frames) == 0


class TestQuadFxAndCr:
    def test_mid_line_qfx_valence_transitions_nf_mf_df(self) -> None:
        """DESIGN.md core invariant: Lfx redefines `f` NF -> MF -> DF on the SAME line!"""
        s = Session(io=1, assign="one-char")

        # Define helper functions that call Lfx to redefine `f` as side effect and return rhs
        _define(
            s,
            """
G r { to_nf x; m
m { 2 20 R (20 Y 'G z { f'), (20 Y 'z { 7')
r { Lfx m
r { x
G
G r { to_mf x; m
m { 2 20 R (20 Y 'G z { f a'), (20 Y 'z { a X 10')
r { Lfx m
r { x
G
G r { to_df x; m
m { 2 20 R (20 Y 'G z { a f b'), (20 Y 'z { a - b')
r { Lfx m
r { x
G
            """,
        )

        # Start with `f` as a variable (LV)
        s.let(f=999.0)

        # 1. LV -> MF on the SAME line: `f to_mf 4` -> at lex time `f` is LV, at live eval `f` is MF!
        assert s("f to_mf 4") == 40.0

        # 2. MF -> DF on the SAME line: `50 f to_df 8` -> at lex time `f` is MF, at live eval `f` is DF!
        assert s("50 f to_df 8") == 42.0

        # 3. DF -> NF on the SAME line: `(f) + to_nf 35` -> RHS runs `to_nf 35` (redefining `f` to NF returning 7),
        #    then LHS `(f)` evaluates `f` as NF returning 7 -> 7 + 35 = 42!
        assert s("(f) + to_nf 35") == 42.0

    def test_qcr_round_trip(self) -> None:
        s = Session(io=1, assign="one-char")
        _define(
            s,
            """
G z { sq x
z { x * 2
G
            """,
        )
        cr = s("Lcr 'sq'")
        assert cr.ndim == 2 and cr.dtype == np.dtype("U1")
        assert cr.shape[0] == 2

        # Erase and recreate from Lcr output using Lfx
        s.execute_line("rep { Lcr 'sq'")
        s.execute_line(")erase sq")
        with pytest.raises(AplValueError):
            s("sq 5")

        s.execute_line("Lfx rep")
        assert s("sq 5") == 25.0


class TestStateIndicatorAndInterop:
    def test_suspended_si_inspect_resume_and_drop(self) -> None:
        out = io.StringIO()
        s = Session(io=1, assign="one-char", stdout=out)
        s.let(g=100.0)

        _define(
            s,
            """
G z { inner g
z { 10 % g
z { z + 1
G
G z { outer x
z { 100 + inner x
G
            """,
        )

        # Calling `outer 0` fails on line 1 of `inner` (10 % 0 -> ImplicitError)
        with pytest.raises(AplImplicitError):
            s("outer 0")

        # Both frames are suspended on si, and `g` is shadowed to 0!
        assert len(s.env.frames) == 2
        assert s.env.frames[-1].suspended
        assert s.env.frames[-1].func.name == "inner"
        assert s.env.frames[-1].funlc == 1
        assert s.get("g") == 0.0

        # )si displays active stack top-down
        s.execute_line(")si")
        assert out.getvalue() == "inner[1]*\nouter[1]\n"

        # sichk: cannot redefine or erase an active/suspended function
        with pytest.raises(AplError):
            s.execute_line(")erase inner")

        # Fix `g` inside suspended scope and resume with `-> 1`!
        s.execute_line("g { 2")
        s.execute_line("-> 1")

        # Stack fully unwound and global `g` restored to 100!
        assert len(s.env.frames) == 0
        assert s.get("g") == 100.0

        # Test dropping a suspended frame with bare `->` and clearing all with `)sic`
        with pytest.raises(AplImplicitError):
            s("outer 0")
        assert len(s.env.frames) == 2
        s.execute_line("->")  # drop inner
        assert len(s.env.frames) == 1
        assert s.get("g") == 100.0  # inner's shadow restored
        s.execute_line(")sic")  # clear remaining outer frame
        assert len(s.env.frames) == 0

    def test_python_session_call_tradfunc_and_error_unwind_isolation(self) -> None:
        s = Session(io=1, assign="one-char")
        s.let(x=99.0)

        _define(
            s,
            """
G z { safe_div x
z { 10 % x
G
            """,
        )

        # Normal Python -> APL TradFunc call returns fresh writable ndarray
        res = s.call("safe_div", 2)
        assert res is not None and res.flags.writeable and res == 5.0
        assert s.get("x") == 99.0

        # Error isolation invariant: Session.call unwinds frames & restores saved_bindings
        with pytest.raises(AplImplicitError):
            s.call("safe_div", 0)
        assert len(s.env.frames) == 0
        assert s.get("x") == 99.0

        # Optional leave_suspended=True keeps frame on si for debugging
        with pytest.raises(AplImplicitError):
            s.call("safe_div", 0, leave_suspended=True)
        assert len(s.env.frames) == 1
        assert s.get("x") == 0.0
        s.execute_line(")sic")
        assert s.get("x") == 99.0
