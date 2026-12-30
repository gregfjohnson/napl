# Copyright (C) 2026 Greg Johnson
# SPDX-License-Identifier: GPL-2.0-only

"""Milestone 1 invariant and vertical-slice unit tests."""

from __future__ import annotations

import io
import math

import numpy as np
import pytest

from napl import (
    AplDomainError,
    AplError,
    AplImplicitError,
    AplLengthError,
    AplRankError,
    AplSyntaxError,
    AplValue,
    AplValueError,
    Session,
)
from napl.env import SymbolKind, TradFunc
from napl.fuzz import (
    fuzz_ceil,
    fuzz_cmp,
    fuzz_eq_array,
    fuzz_floor,
    fuzz_is_int,
    fuzz_to_int,
)
from napl.lexer import TokenKind, tokenize
from napl.primitives.format import format_value


# ---------------------------------------------------------------------------
# 1. AplValue invariants: dtype, immutability, empty arrays, Python boundary
# ---------------------------------------------------------------------------


class TestAplValue:
    def test_strict_dtypes_and_immutability(self) -> None:
        v_num = AplValue.from_python([1, 2, 3])
        assert v_num.is_numeric and not v_num.is_char
        assert v_num.arr.dtype == np.float64
        assert not v_num.arr.flags.writeable
        with pytest.raises(ValueError):
            v_num.arr[0] = 99.0

        v_ch = AplValue.from_str("abc")
        assert v_ch.is_char and not v_ch.is_numeric
        assert v_ch.arr.dtype == np.dtype("U1")
        assert not v_ch.arr.flags.writeable
        with pytest.raises(ValueError):
            v_ch.arr[0] = "z"

    def test_scalar_vs_one_element_vector(self) -> None:
        sc = AplValue.scalar_num(5)
        vec = AplValue.vector_num([5])
        assert sc.shape == () and sc.rank == 0 and sc.is_scalar
        assert vec.shape == (1,) and vec.rank == 1 and not vec.is_scalar

        ch_sc = AplValue.from_str("a")
        ch_empty = AplValue.from_str("")
        ch_vec = AplValue.from_str("ab")
        assert ch_sc.shape == () and ch_sc.rank == 0
        assert ch_empty.shape == (0,) and ch_empty.rank == 1 and ch_empty.is_char
        assert ch_vec.shape == (2,) and ch_vec.rank == 1

    def test_empty_array_preserves_dtype_shape_and_fill(self) -> None:
        en = AplValue.empty_num((2, 0, 3))
        ec = AplValue.empty_char((2, 0))
        assert en.is_numeric and en.shape == (2, 0, 3) and en.fill_element == 0.0
        assert ec.is_char and ec.shape == (2, 0) and ec.fill_element == " "

    def test_python_boundary_copy_isolation(self) -> None:
        src = np.array([1, 2, 3], dtype=np.int32)
        v = AplValue.from_python(src)
        # Mutating caller's array must not affect AplValue
        src[0] = 999
        assert v.arr[0] == 1.0

        # Exporting to Python returns a fresh writable copy
        out = v.to_python()
        assert out.flags.writeable
        out[0] = -42.0
        assert v.arr[0] == 1.0

    def test_rejects_mixed_object_arrays(self) -> None:
        with pytest.raises(AplDomainError):
            AplValue.from_python(np.array([1, "a"], dtype=object))
        # Complex values auto-promote to complex128 (and demote to float64 when real)
        vc = AplValue.from_python(1 + 2j)
        assert vc.is_complex and vc.arr.dtype == np.complex128
        vr = AplValue.from_python(1 + 0j)
        assert vr.is_real and vr.arr.dtype == np.float64


# ---------------------------------------------------------------------------
# 2. Fuzz (Qct) invariants
# ---------------------------------------------------------------------------


class TestFuzz:
    def test_basic_tolerance_and_zero_ct(self) -> None:
        assert fuzz_cmp(4.0, 4.0 + 2e-13, ct=1e-13) == 0
        assert fuzz_cmp(4.0, 4.0 + 5e-13, ct=1e-13) == -1
        assert fuzz_cmp(4.0 + 5e-13, 4.0, ct=1e-13) == 1
        assert fuzz_cmp(4.0, 4.0 + 2e-13, ct=0.0) == -1
        assert fuzz_cmp(0.0, 1e-20, ct=1e-13) == -1
        assert fuzz_cmp(0.0, 0.0, ct=1e-13) == 0

    def test_overflow_safety_near_maxdouble(self) -> None:
        big = float(np.finfo(np.float64).max)
        near_big = big * (1.0 - 1e-14)
        assert fuzz_cmp(big, near_big, ct=1e-13) == 0
        assert fuzz_cmp(near_big, big, ct=1e-13) == 0
        assert fuzz_cmp(big, -big, ct=1e-13) == 1
        assert fuzz_cmp(-big, big, ct=1e-13) == -1
        eq = fuzz_eq_array(np.array([big, big]), np.array([near_big, -big]), ct=1e-13)
        np.testing.assert_array_equal(eq, [1.0, 0.0])

    def test_floor_ceil_and_int_conversion(self) -> None:
        assert fuzz_floor(np.array([0.999999999, 0.9999999999]), ct=1e-10).tolist() == [0.0, 1.0]
        assert fuzz_ceil(np.array([5.000000001, 5.0000000001]), ct=1e-10).tolist() == [6.0, 5.0]
        assert fuzz_is_int(3.0 + 1e-14, ct=1e-13)
        assert not fuzz_is_int(3.0 + 1e-10, ct=1e-13)
        assert fuzz_to_int(3.0 + 1e-14, ct=1e-13) == 3
        with pytest.raises(AplDomainError):
            fuzz_to_int(3.5, ct=1e-13)


# ---------------------------------------------------------------------------
# 3. Pure, context-free touchtype lexer
# ---------------------------------------------------------------------------


class TestLexer:
    def test_touchtype_ops_and_overstrikes_order_independent(self) -> None:
        t1 = tokenize("1 <@= 2")
        t2 = tokenize("1 =@< 2")
        assert [(t.kind, t.value) for t in t1 if t.kind == TokenKind.OP] == [(TokenKind.OP, "≤")]
        assert [(t.kind, t.value) for t in t2 if t.kind == TokenKind.OP] == [(TokenKind.OP, "≤")]

        # Quote-quad '@L vs string literal
        tq = tokenize("'@L { 'hello ''world''\\n'", arrow_assign=False)
        assert tq[0].kind == TokenKind.QQUAD
        assert tq[1].kind == TokenKind.ASSIGN
        assert tq[2].kind == TokenKind.VALUE
        assert "".join(tq[2].value.arr.tolist()) == "hello 'world'\n"

        # Grade up / down overstrikes (A@|, H@|, V@|, G@|)
        tg = tokenize("A@| H@| V@| G@|")
        assert [t.value for t in tg] == ["⍋", "⍋", "⍒", "⍒"]

    def test_numeric_vector_collapsing_and_high_minus(self) -> None:
        toks = tokenize("`1 `2.5 .25 1e`7 42")
        assert len(toks) == 1
        assert toks[0].kind == TokenKind.VALUE
        val = toks[0].value
        assert isinstance(val, AplValue)
        assert val.shape == (5,)
        np.testing.assert_allclose(val.arr, [-1.0, -2.5, 0.25, 1e-7, 42.0])

        # Single number stays rank-0 scalar
        sc = tokenize("`3.5")[0].value
        assert isinstance(sc, AplValue) and sc.shape == () and sc.arr.item() == -3.5

    def test_untyped_idents_and_tight_touchtype_adjacency(self) -> None:
        # 3 4RI12 -> VALUE([3,4]), OP(⍴), OP(⍳), VALUE(12)
        toks = tokenize("3 4RI12")
        assert [t.kind for t in toks] == [
            TokenKind.VALUE, TokenKind.OP, TokenKind.OP, TokenKind.VALUE
        ]
        # Xa -> OP(×), IDENT("a")
        t_xa = tokenize("Xa")
        assert [(t.kind, t.value) for t in t_xa] == [
            (TokenKind.OP, "×"), (TokenKind.IDENT, "a")
        ]
        # Quad vars vs bare quad
        t_q = tokenize("L { Lio + Lct", arrow_assign=False)
        assert [(t.kind, t.value) for t in t_q] == [
            (TokenKind.QUAD, "⎕"),
            (TokenKind.ASSIGN, "←"),
            (TokenKind.QVAR, "io"),
            (TokenKind.OP, "+"),
            (TokenKind.QVAR, "ct"),
        ]

    def test_comments_and_delimiter_errors(self) -> None:
        assert tokenize("   J@C just a comment") == []
        toks = tokenize("1 + 2 J@C trailing comment with (unclosed")
        assert len(toks) == 3

        with pytest.raises(AplSyntaxError):
            tokenize("(1 + 2")
        with pytest.raises(AplSyntaxError):
            tokenize("1 + 2)")
        with pytest.raises(AplSyntaxError):
            tokenize("(1 + [2)]")
        with pytest.raises(AplSyntaxError):
            tokenize("'unterminated")
        with pytest.raises(AplSyntaxError):
            tokenize("1 x@y 2")

    def test_syscmd_tokenization(self) -> None:
        toks = tokenize("  )digits 12")
        assert len(toks) == 1
        assert toks[0].kind == TokenKind.SYSCMD
        assert toks[0].value == ("digits", "12")


# ---------------------------------------------------------------------------
# 4. Env, Frame LIFO shadowing invariant, and zero-global Session isolation
# ---------------------------------------------------------------------------


class TestEnvAndFrames:
    def test_zero_global_session_isolation(self) -> None:
        s0 = Session(io=0)
        s1 = Session(io=1)
        s0.let(x=10)
        s1.let(x=20)
        np.testing.assert_array_equal(s0("I 3"), [0.0, 1.0, 2.0])
        np.testing.assert_array_equal(s1("I 3"), [1.0, 2.0, 3.0])
        assert s0.get("x") == 10.0
        assert s1.get("x") == 20.0

    def test_frame_lifo_shadowing_and_unwind(self) -> None:
        s = Session()
        s.let(a=1.0, b=2.0)

        f1 = TradFunc(name="f1", valence=1, result_var="r", right_arg="a", locals=["tmp"])
        f2 = TradFunc(name="f2", valence=1, result_var="r", right_arg="a", locals=["b"])

        s.env.push_frame(f1, right_val=AplValue.scalar_num(10.0))
        assert s.get("a") == 10.0
        assert s.get("b") == 2.0
        s.let(tmp=99.0, r=100.0)

        s.env.push_frame(f2, right_val=AplValue.scalar_num(20.0))
        assert s.get("a") == 20.0
        with pytest.raises(AplValueError):
            s.get("b")  # shadowed local starts unbound
        s.let(b=200.0, r=201.0)

        # Pop f2 -> returns 201.0, restores f1's a=10, b=2, r=100
        _, ret2 = s.env.pop_frame()
        assert ret2 is not None and ret2.arr.item() == 201.0
        assert s.get("a") == 10.0
        assert s.get("b") == 2.0
        assert s.get("r") == 100.0

        # Unwind remaining frame -> restores globals, removes f1 locals tmp and r
        s.env.unwind_to(0)
        assert s.get("a") == 1.0
        assert s.get("b") == 2.0
        assert "tmp" not in s.env.symtab
        assert "r" not in s.env.symtab


# ---------------------------------------------------------------------------
# 5. Live right-to-left evaluator & mid-line valence transition invariant
# ---------------------------------------------------------------------------


class TestEvaluator:
    def test_right_to_left_precedence_and_assignment_chaining(self) -> None:
        s = Session(io=1, assign="one-char")
        # APL right-to-left: 2 X 3 + 4 == 2 * (3 + 4) == 14
        assert s("2 X 3 + 4") == 14.0
        assert s("(2 X 3) + 4") == 10.0
        assert s("a { b { 1 + 2") == 3.0
        assert s.get("a") == 3.0
        assert s.get("b") == 3.0
        # Monadic minus after dyadic plus
        assert s("10 + - 3") == 7.0
        assert s("- - 5") == 5.0

    def test_mid_line_valence_change_invariant(self) -> None:
        """Verifies DESIGN.md Core Loop Invariant:
        Side effects on the RHS of a line mutate symbol `f`'s valence BEFORE
        the evaluator reaches `f` on the LHS of the SAME line.
        """
        s = Session()

        # Start with `f` as a variable (LV)
        s.let(f=999.0)

        # Helper PyFunc that redefines `f` from LV -> MF (doubler) mid-line
        def redefine_f_to_mf(x: np.ndarray) -> np.ndarray:
            s.register("f", lambda y: y * 2.0, valence=1)
            return x

        # Helper PyFunc that redefines `f` from MF -> DF (subtract) mid-line
        def redefine_f_to_df(x: np.ndarray) -> np.ndarray:
            s.register("f", lambda a, b: a - b, valence=2)
            return x

        s.register("make_mf", redefine_f_to_mf, valence=1)
        s.register("make_df", redefine_f_to_df, valence=1)

        # Same line: `f make_mf 21` — at lex time `f` was LV, at live eval time `f` is MF!
        assert s("f make_mf 21") == 42.0

        # Same line: `100 f make_df 58` — at lex time `f` was MF, at live eval time `f` is DF!
        assert s("100 f make_df 58") == 42.0

    def test_scalar_ops_extension_mixed_eq_and_edge_cases(self) -> None:
        s = Session(io=1, assign="one-char")
        # 0 ÷ 0 == 1, 0 * 0 == 1
        assert s("0 % 0") == 1.0
        assert s("0 * 0") == 1.0
        with pytest.raises(AplImplicitError):
            s("1 % 0")

        # Scalar and 1-element vector extension
        np.testing.assert_array_equal(s("(1 R 10) + 1 2 3"), [11.0, 12.0, 13.0])
        np.testing.assert_array_equal(s("10 + 1 2 3"), [11.0, 12.0, 13.0])

        # Mixed char/numeric rule: = and ≠ allowed, + raises DomainError
        np.testing.assert_array_equal(s("3 = 'A3'"), [0.0, 0.0])
        np.testing.assert_array_equal(s("3 /@= 'A3'"), [1.0, 1.0])
        with pytest.raises(AplDomainError):
            s("3 + 'A'")

        # Residue: 0 | x == x
        assert s("0 | 7") == 7.0
        assert s("7 | 31") == 3.0

        # Rank and length errors
        with pytest.raises(AplRankError):
            s("(2 2 R I 4) + 1 2")
        with pytest.raises(AplLengthError):
            s("1 2 + 1 2 3")

    def test_mixed_rho_iota_catenate_and_reduce(self) -> None:
        s = Session(io=1, assign="one-char")
        np.testing.assert_array_equal(s("I 5"), [1.0, 2.0, 3.0, 4.0, 5.0])
        np.testing.assert_array_equal(s("+/ I 10"), 55.0)
        assert s("+/ I 0") == 0.0
        assert s("X/ I 0") == 1.0

        m = s("2 3 R I 6")
        np.testing.assert_array_equal(m, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        np.testing.assert_array_equal(s("R 2 3 R I 6"), [2.0, 3.0])
        np.testing.assert_array_equal(s(", 2 3 R I 6"), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        np.testing.assert_array_equal(s("1 2 , 3 4"), [1.0, 2.0, 3.0, 4.0])

        # Empty reshape preserves fill element by dtype
        np.testing.assert_array_equal(s("3 R I 0"), [0.0, 0.0, 0.0])
        ch = s("3 R ''")
        assert ch.dtype == np.dtype("U1") and "".join(ch.tolist()) == "   "

    def test_quad_vars_and_output(self) -> None:
        out = io.StringIO()
        s = Session(io=1, assign="one-char", stdout=out)
        s.execute_line("c { 2 + L { 4 X 5")
        assert out.getvalue() == "20\n"
        assert s.get("c") == 22.0

        # Semicolon heterogeneous output
        out2 = io.StringIO()
        s2 = Session(io=1, assign="one-char", stdout=out2)
        s2.execute_line("'sum=' ; +/ I 4")
        assert out2.getvalue() == "sum=10\n"

        # Atomic vector ASCII slice
        av = s("Lav")
        assert av.dtype == np.dtype("U1")
        assert len(av) == 256
        assert "".join(av[65:91].tolist()) == "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    def test_python_interop_temporary_bindings_and_pyfunc(self) -> None:
        s = Session(io=0)
        s.let(a=100.0)

        # Temporary kwargs do not clobber session variable `a`
        res = s("a + b", a=np.array([1, 2, 3]), b=np.array([10, 20, 30]))
        np.testing.assert_array_equal(res, [11.0, 22.0, 33.0])
        assert res.flags.writeable
        assert s.get("a") == 100.0
        assert "b" not in s.env.symtab

        # PyFunc receives read-only ndarray; exceptions become AplError
        def bad_mutator(x: np.ndarray) -> np.ndarray:
            x[0] = 999.0  # must fail because x is read-only
            return x

        s.register("mutate", bad_mutator, valence=1)
        with pytest.raises(AplDomainError):
            s("mutate 1 2 3")

    def test_basic_printer_and_syscmds(self) -> None:
        out = io.StringIO()
        s = Session(io=1, assign="one-char", stdout=out)
        s.execute_line("a { 1 `2 3")
        s.execute_line(")vars")
        assert out.getvalue().strip() == "a"

        assert format_value(AplValue.vector_num([1, -2, 0.5]), pp=9, pw=72) == "1 `2 0.5"
        assert format_value(AplValue.scalar_num(1e-7), pp=9, pw=72) == "1e`7"
        assert format_value(AplValue.from_str("hello"), pp=9, pw=72) == "hello"
