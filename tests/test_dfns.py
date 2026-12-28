# Copyright (C) 2026 Greg Johnson
# SPDX-License-Identifier: GPL-2.0-only

"""Pass A tests: dfns ({@{ ... }@}), diamond (<@> / ⋄), -> branch, modified assign, lexical closures."""

from __future__ import annotations

import io
import sys

import numpy as np
import pytest

from napl import AplSyntaxError, AplValueError, Session


class TestDiamondAndBranch:
    def test_diamond_statement_separator_touchtype_and_unicode(self) -> None:
        out = io.StringIO()
        s = Session(io=1, stdout=out)

        # Touchtype <@>
        res = s("a { 10 <@> b { 20 <@> a + b")
        assert res == 30.0
        assert s.get("a") == 10.0 and s.get("b") == 20.0

        # Intermediate non-assignment expressions print in order
        s.execute_line("1 + 1 <@> 2 + 2 <@> 3 + 3")
        assert out.getvalue() == "2\n4\n6\n"

        # Unicode ⋄
        assert s("x ← 5 ⋄ x × 3") == 15.0

    def test_right_brace_is_not_branch(self) -> None:
        s = Session(io=1)
        with pytest.raises(AplSyntaxError):
            s("}0")


class TestDfnsAndLexicalClosures:
    def test_touchtype_dfns_sq_hyp_fac_and_inline(self) -> None:
        s = Session(io=1)

        # User's exact examples!
        s("sq { {@{ W X W }@}")
        s("hyp { {@{ ((A*2) + W*2) * 0.5 }@}")
        s("fac { {@{ W <@= 1 : 1 <@> W X G W - 1 }@}")

        assert s("sq 7") == 49.0
        np.testing.assert_array_equal(s("sq 1 2 3 4"), [1, 4, 9, 16])
        assert s("3 hyp 4") == 5.0
        assert s("fac 6") == 720.0
        assert s("fac 0") == 1.0

        # Inline anonymous dfns (monadic & dyadic), with }@} and plain } close
        assert s("{@{ W + 10 }@} 5") == 15.0
        assert s("3 {@{ A X W + 1 } 4") == 15.0

        # Zero-space assignment + dfn open/close and nested zero-space dfns
        s("inc{{@{W+1}@}")
        assert s("inc 41") == 42.0
        assert s("{@{{@{W+1}@} W}@} 9") == 10.0

        # Removed paren overstrikes (@{ and )@} are rejected
        with pytest.raises(AplSyntaxError):
            s("(@{ W + 1 } 5")
        with pytest.raises(AplSyntaxError):
            s("{@{ W + 1 )@} 5")

        # Unicode ⍺, ⍵, ∇, ⋄ inside dfn
        s("ufac ← {@{ ⍵ ≤ 1 : 1 ⋄ ⍵ × ∇ ⍵ - 1 }@}")
        assert s("ufac 5") == 120.0

        # A@| (grade up) still works inside dfns without colliding with A!
        s("srt { {@{ W[A@| W] }@}")
        np.testing.assert_array_equal(s("srt 3 1 4 1 5"), [1, 1, 3, 4, 5])

    def test_dfn_default_left_arg_and_lexical_isolation(self) -> None:
        s = Session(io=1)
        s.let(tmp=999.0, A=777.0)

        # Default left arg: `A { 10` only applies on monadic calls!
        s("addk { {@{ A { 10 <@> tmp { A + W <@> tmp }@}")
        assert s("addk 5") == 15.0
        assert s("100 addk 5") == 105.0

        # Dfn locals NEVER clobber globals!
        assert s.get("tmp") == 999.0
        assert s.get("A") == 777.0

    def test_nested_dfn_lexical_closure(self) -> None:
        s = Session(io=1)

        # Higher-order dfn returning a closure that captures `k`!
        s("make_adder { {@{ k { W <@> {@{ k + W }@} }@}")
        s("add10 { make_adder 10")
        s("add100 { make_adder 100")

        assert s("add10 5") == 15.0
        assert s("add100 5") == 105.0
        assert "k" not in s.env.symtab

    def test_tail_recursive_dfn_exceeds_python_recursion_limit(self) -> None:
        s = Session(io=1)
        # Tail-recursive accumulator sum: (A + W) G W - 1
        s("tsum { {@{ A { 0 <@> W <@= 0 : A <@> (A + W) G W - 1 }@}")
        n = sys.getrecursionlimit() + 300
        assert s(f"tsum {n}") == float(n * (n + 1) // 2)

    def test_dfn_interop_with_python_and_tradfns(self) -> None:
        s = Session(io=0)
        s("sq { {@{ W X W }@}")
        s("add { {@{ A + W }@}")

        # Python Session.call & v.<dfn>
        assert s.call("sq", 9) == 81.0
        assert s.call("add", 3, 4) == 7.0
        np.testing.assert_array_equal(s.v.sq([2, 3, 4]), [4, 9, 16])
        assert s("Lnc 'sq'") == 3.0

        # Tradfn calling Dfn and Dfn calling Tradfn
        s.run_stream(
            io.StringIO("G z { inc n\nz { n + 1\nG\n"),
            print_results=False,
            stop_on_error=True,
        )
        s("inc_sq { {@{ sq inc W }@}")
        assert s("inc_sq 4") == 25.0


class TestModifiedAssignment:
    def test_modified_assignment_scalar_catenate_and_indexed(self) -> None:
        s = Session(io=1)
        s("a { 10")
        assert s("a +{ 5") == 15.0
        assert s.get("a") == 15.0

        s("a X{ 2")
        assert s.get("a") == 30.0

        s("v { 1 2 3")
        s("v ,{ 4 5")
        np.testing.assert_array_equal(s.get("v"), [1, 2, 3, 4, 5])

        # Indexed modified assignment (copy-on-write: `w` must not be aliased!)
        s("w { v")
        s("v[2 4] +{ 100")
        np.testing.assert_array_equal(s.get("v"), [1, 102, 3, 104, 5])
        np.testing.assert_array_equal(s.get("w"), [1, 2, 3, 4, 5])

        # Unicode modified assignment
        s("a +← 12")
        assert s.get("a") == 42.0
