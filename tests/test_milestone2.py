# Copyright (C) 2026 Greg Johnson
# SPDX-License-Identifier: GPL-2.0-only

"""Milestone 2 unit tests: full primitives, operators, indexing, format, and invariants."""

from __future__ import annotations

import io
import math

import numpy as np
import pytest

from napl import (
    AplDomainError,
    AplIndexError,
    AplLengthError,
    AplLimitError,
    AplRankError,
    AplSyntaxError,
    Session,
)
from tests.test_qa_oracle import compare_tier1_semantic, run_qa_script


# ---------------------------------------------------------------------------
# 1. Scalar monadic, dyadic, trig, log, factorial, binomial, residue
# ---------------------------------------------------------------------------


class TestScalarAndTrig:
    def test_log_factorial_binomial_and_pi(self) -> None:
        s = Session(io=1, assign="one-char")
        np.testing.assert_allclose(s("*@O * 1"), 1.0)
        np.testing.assert_allclose(s("10 2 10 0.1 *@O 2 65536 1e15 1e15"), [math.log10(2), 16.0, 15.0, -15.0])
        np.testing.assert_allclose(s("! 0, I 5"), [1.0, 1.0, 2.0, 6.0, 24.0, 120.0])
        np.testing.assert_allclose(s("! `.5"), math.sqrt(math.pi))
        np.testing.assert_allclose(s("O 1 2"), [math.pi, 2.0 * math.pi])

        pascal = s("0 1 2 3 4 J.! 0 1 2 3 4")
        np.testing.assert_array_equal(
            pascal,
            [
                [1, 1, 1, 1, 1],
                [0, 1, 2, 3, 4],
                [0, 0, 1, 3, 6],
                [0, 0, 0, 1, 4],
                [0, 0, 0, 0, 1],
            ],
        )

        with pytest.raises(AplDomainError):
            s("% 0")
        with pytest.raises(AplDomainError):
            s("*@O 0")
        with pytest.raises(AplDomainError):
            s("! `1")

    def test_circular_trig_and_hyperbolic(self) -> None:
        s = Session(io=1, assign="one-char")
        np.testing.assert_allclose(s("0 O 0.6"), 0.8)
        np.testing.assert_allclose(s("2 O `1 O .6"), 0.8)
        np.testing.assert_allclose(s("2 O 0"), 1.0)
        np.testing.assert_allclose(s("3 O O % 4"), 1.0)
        np.testing.assert_allclose(s("6 O 0"), 1.0)
        np.testing.assert_allclose(s("`1 O 1 O 0.5"), 0.5)
        np.testing.assert_allclose(s("`2 O 2 O 0.5"), 0.5)
        np.testing.assert_allclose(s("`3 O 3 O 0.5"), 0.5)
        np.testing.assert_allclose(s("`5 O 5 O 1.2"), 1.2)
        np.testing.assert_allclose(s("`6 O 6 O 1.2"), 1.2)
        np.testing.assert_allclose(s("`7 O 7 O 0.7"), 0.7)
        assert math.isinf(float(s("`7 O 1")))

        # Out-of-real-domain arcsin auto-promotes to complex128
        res_c = s("`1 O 2")
        assert res_c.dtype == np.complex128
        np.testing.assert_allclose(res_c, np.arcsin(2 + 0j))
        with pytest.raises(AplDomainError):
            s("13 O 1")

    def test_residue_with_and_without_fuzz(self) -> None:
        s = Session(io=1, assign="one-char")
        s("Lct { 1e`10")
        np.testing.assert_allclose(
            s("7 `7 J.| 31 28 `30"),
            [[3.0, 0.0, 5.0], [-4.0, 0.0, -2.0]],
        )
        np.testing.assert_allclose(s("0.2 | 1.4 1.5 1.6"), [0.0, 0.1, 0.0], atol=1e-12)
        np.testing.assert_array_equal(s("1 | 1e30 1e`30 `1e`30 .99999999999"), [0, 0, 0, 0])

        s("Lct { 0")
        np.testing.assert_allclose(
            s("1 | 1e30 1e`30 `1e`30 .99999999999"),
            [0.0, 1e-30, 0.0, 0.99999999999],
        )


# ---------------------------------------------------------------------------
# 2. Operators: reduce, scan, compress, expand, inner & outer products
# ---------------------------------------------------------------------------


class TestOperators:
    def test_reduce_and_scan_with_axes(self) -> None:
        s = Session(io=1, assign="one-char")
        s("m { 2 3 R I 6")
        np.testing.assert_array_equal(s("+/ m"), [6.0, 15.0])
        np.testing.assert_array_equal(s("+-@/ m"), [5.0, 7.0, 9.0])
        np.testing.assert_array_equal(s("+/[1] m"), [5.0, 7.0, 9.0])
        np.testing.assert_array_equal(s("+/[2] m"), [6.0, 15.0])

        # Right-to-left alternating minus: -/ 1 2 3 4 == 1 - (2 - (3 - 4)) == -2
        assert s("-/ 1 2 3 4") == -2.0
        # Scan: -\ 1 2 3 4 == [1, 1-2, 1-(2-3), 1-(2-(3-4))] == [1, -1, 2, -2]
        np.testing.assert_array_equal(s("-\\ 1 2 3 4"), [1.0, -1.0, 2.0, -2.0])
        np.testing.assert_array_equal(s("+\\ m"), [[1, 3, 6], [4, 9, 15]])
        np.testing.assert_array_equal(s("+-@\\ m"), [[1, 2, 3], [5, 7, 9]])
        np.testing.assert_array_equal(s("+\\[1] m"), [[1, 2, 3], [5, 7, 9]])

    def test_compress_and_expand(self) -> None:
        s = Session(io=1, assign="one-char")
        s("a { `2 0 3 0 5")
        np.testing.assert_array_equal(s("(a /@= 0)/a"), [-2.0, 3.0, 5.0])
        np.testing.assert_array_equal(s("2 0 1 / 10 20 30"), [10.0, 10.0, 30.0])

        # From qa/struct_monadic.inp
        np.testing.assert_array_equal(s("0 0 0 \\ I 0"), [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(
            s("1 0 1 0 1 \\ 4 3 R I 12"),
            [
                [1, 0, 2, 0, 3],
                [4, 0, 5, 0, 6],
                [7, 0, 8, 0, 9],
                [10, 0, 11, 0, 12],
            ],
        )
        np.testing.assert_array_equal(s("0 0 0 \\ 4 0 R 0"), np.zeros((4, 3)))

        # Char expand inserts spaces
        ch = s("1 0 1 \\ 'ab'")
        assert "".join(ch.tolist()) == "a b"

    def test_outer_and_inner_products(self) -> None:
        s = Session(io=1, assign="one-char")
        np.testing.assert_array_equal(
            s("1 2 3 J.X 10 20"),
            [[10, 20], [20, 40], [30, 60]],
        )
        np.testing.assert_array_equal(
            s("0 1 J. ^@~ 0 1"),
            [[1, 1], [1, 0]],
        )
        # Matrix multiply via inner product +.X
        s("a { 2 3 R I 6")
        s("b { 3 2 R I 6")
        np.testing.assert_array_equal(s("a +.X b"), [[22, 28], [49, 64]])
        # General non-arithmetic inner product: ^.= (exact row match)
        np.testing.assert_array_equal(s("1 2 3 ^.= 1 2 3"), 1.0)
        np.testing.assert_array_equal(s("1 2 3 ^.= 1 9 3"), 0.0)


# ---------------------------------------------------------------------------
# 3. Structural primitives: catenate/laminate, take, drop, rotate, transpose
# ---------------------------------------------------------------------------


class TestStructural:
    def test_catenate_axis_and_io0_parity(self) -> None:
        s = Session(io=1, assign="one-char")
        s("n233 { 2 3 3 R I 18")
        s("n23  { 2 3 R I 6")
        s("n33  { 3 3 R I 9")

        assert s("n233 , n23").shape == (2, 3, 4)
        assert s("n233 ,[3] n23").shape == (2, 3, 4)
        assert s("n233 ,[2] n23").shape == (2, 4, 3)
        assert s("n233 ,[1] n33").shape == (3, 3, 3)
        with pytest.raises(AplLengthError):
            s("n233 ,[1] n23")

        # NumPy io=0 parity (DESIGN.md Section 6 & 7)
        s0 = Session(io=0, assign="one-char")
        a = np.arange(24, dtype=np.float64).reshape((2, 2, 3, 2))
        b = np.arange(100, 124, dtype=np.float64).reshape((2, 2, 3, 2))
        res = s0("a ,[3] b", a=a, b=b)
        np.testing.assert_array_equal(res, np.concatenate((a, b), axis=3))

        with pytest.raises(AplIndexError):
            s0("a ,[4] b", a=a, b=b)

    def test_laminate(self) -> None:
        s = Session(io=1, assign="one-char")
        np.testing.assert_array_equal(
            s("1 2 3,[.5] 4 5 6"),
            [[1, 2, 3], [4, 5, 6]],
        )
        np.testing.assert_array_equal(
            s("1 2 3,[1.5] 4 5 6"),
            [[1, 4], [2, 5], [3, 6]],
        )
        np.testing.assert_array_equal(
            s("1 2 3,[1.5] 4"),
            [[1, 4], [2, 4], [3, 4]],
        )

    def test_take_drop_rotate_reverse_transpose(self) -> None:
        s = Session(io=1, assign="one-char")
        s("pi { 3 1 4 1 5 9 2 6")
        np.testing.assert_array_equal(s("3 Y pi"), [3, 1, 4])
        np.testing.assert_array_equal(s("`3 Y pi"), [9, 2, 6])
        np.testing.assert_array_equal(s("5 Y 1 2"), [1, 2, 0, 0, 0])
        np.testing.assert_array_equal(s("`5 Y 1 2"), [0, 0, 0, 1, 2])
        assert "".join(s("4 Y 'ab'").tolist()) == "ab  "

        s("m { 3 4 R I 12")
        np.testing.assert_array_equal(s("2 1 U m"), [[10, 11, 12]])
        np.testing.assert_array_equal(s("`1 `2 U m"), [[1, 2], [5, 6]])

        # Reverse & rotate
        np.testing.assert_array_equal(s("O@| 1 2 3 4"), [4, 3, 2, 1])
        np.testing.assert_array_equal(s("1 O@| pi"), [1, 4, 1, 5, 9, 2, 6, 3])
        np.testing.assert_array_equal(s("`1 O@| pi"), [6, 3, 1, 4, 1, 5, 9, 2])
        np.testing.assert_array_equal(s("1 O@- 2 3 R I 6"), [[4, 5, 6], [1, 2, 3]])

        # Monadic & dyadic transpose (including diagonal extraction)
        np.testing.assert_array_equal(s("O@\\ 2 3 R I 6"), [[1, 4], [2, 5], [3, 6]])
        np.testing.assert_array_equal(s("1 1 O@\\ 3 3 R I 9"), [1, 5, 9])


# ---------------------------------------------------------------------------
# 4. Mixed primitives: iota, membership, stable grade, base, rep, deal, domino, execute
# ---------------------------------------------------------------------------


class TestMixed:
    def test_dyadic_iota_and_membership_with_fuzz(self) -> None:
        s = Session(io=1, assign="one-char")
        np.testing.assert_array_equal(s("10 20 30 I 30 10 99"), [3, 1, 4])
        np.testing.assert_array_equal(s("'abc' I 'cabz'"), [3, 1, 2, 4])
        np.testing.assert_array_equal(s("1 2 5 E 2 3 4"), [0, 1, 0])
        np.testing.assert_array_equal(s("1 2 E '12'"), [0, 0])

        # Fuzz tolerance on iota & membership
        s("Lct { 1e`10")
        assert s("1 2 3 I 2.00000000005") == 2.0
        assert s("2.00000000005 E 1 2 3") == 1.0

    def test_grade_stability_and_fuzz(self) -> None:
        s = Session(io=1, assign="one-char")
        s("pi { 3 1 4 1 5 9 2 6")
        np.testing.assert_array_equal(s("pi[A@| pi]"), [1, 1, 2, 3, 4, 5, 6, 9])
        np.testing.assert_array_equal(s("pi[V@| pi]"), [9, 6, 5, 4, 3, 2, 1, 1])

        # Stability: equal elements MUST preserve original index order (both up and down)
        np.testing.assert_array_equal(s("A@| 5 1 5 1 5"), [2, 4, 1, 3, 5])
        np.testing.assert_array_equal(s("V@| 5 1 5 1 5"), [1, 3, 5, 2, 4])

        # Stability under fuzz tolerance
        s("Lct { 1e`5")
        np.testing.assert_array_equal(s("A@| 1.000001 1.0 0.999999"), [1, 2, 3])

    def test_base_rep_domino_roll_deal_and_execute(self) -> None:
        s = Session(io=1, assign="one-char")
        assert s("10 B 1 2 3") == 123.0
        assert s("24 60 60 B 1 2 3") == 3723.0
        assert s("60 B 1 2 3") == 3723.0
        with pytest.raises(AplRankError):
            s("(2 3 R I 6) B (3 2 R I 6)")
        with pytest.raises(AplDomainError):
            s("'' B 3")

        np.testing.assert_array_equal(
            s("(3 R 2) N `1 + I 8"),
            [
                [0, 0, 0, 0, 1, 1, 1, 1],
                [0, 0, 1, 1, 0, 0, 1, 1],
                [0, 1, 0, 1, 0, 1, 0, 1],
            ],
        )

        # Domino inverse & least squares
        np.testing.assert_allclose(
            s("L@% (I 3) J.<@= I 3"),
            [[1, -1, 0], [0, 1, -1], [0, 0, 1]],
        )
        np.testing.assert_allclose(s("1 2 3 L@% 3 2 R 1 0 1 1 0 0"), [1.0, 1.0])

        # Roll & Deal
        r = s("? 10 10 10")
        assert r.shape == (3,) and np.all((r >= 1) & (r <= 10))
        d = s("5 ? 10")
        assert d.shape == (5,) and len(set(d.tolist())) == 5

        # Execute (B@J) including nested and side effects
        assert s("B@J '2 + B@J ''1+(2X3)'' '") == 9.0
        s("B@J 'x { 42'")
        assert s.get("x") == 42.0


# ---------------------------------------------------------------------------
# 5. Indexing & Copy-on-Write Indexed Assignment Invariants
# ---------------------------------------------------------------------------


class TestIndexing:
    def test_multidim_indexing_and_elision(self) -> None:
        s = Session(io=1, assign="one-char")
        s("m { 3 4 R I 12")
        assert s("m[2;3]") == 7.0
        np.testing.assert_array_equal(s("m[2;]"), [5, 6, 7, 8])
        np.testing.assert_array_equal(s("m[;3]"), [3, 7, 11])
        np.testing.assert_array_equal(s("m[1 3; 2 4]"), [[2, 4], [10, 12]])
        # Higher-rank index array preserves index shape
        idx_res = s("m[2 2 R 1 2 3 1; 4]")
        assert idx_res.shape == (2, 2)
        np.testing.assert_array_equal(idx_res, [[4, 8], [12, 4]])

        with pytest.raises(AplIndexError):
            s("m[0;1]")
        with pytest.raises(AplIndexError):
            s("m[4;1]")
        with pytest.raises(AplRankError):
            s("m[1]")

    def test_indexed_assignment_copy_on_write_no_aliasing(self) -> None:
        s = Session(io=1, assign="one-char")
        s("a { 3 3 R I 9")
        s("b { a")
        s("a[2;2] { 99")
        # `b` MUST be completely unaffected (value semantics / immutability invariant)
        assert s("a[2;2]") == 99.0
        assert s("b[2;2]") == 5.0

        # Slice and scalar extension assignment
        s("a[1;] { 0")
        np.testing.assert_array_equal(s("a[1;]"), [0, 0, 0])
        np.testing.assert_array_equal(s("b[1;]"), [1, 2, 3])

        # Char indexed assignment (from qa/printing.inp)
        s("z { 'abcdef'")
        s("z[3] { 'Z'")
        assert "".join(s.get("z").tolist()) == "abZdef"


# ---------------------------------------------------------------------------
# 6. Monadic & Dyadic Format (J@N)
# ---------------------------------------------------------------------------


class TestFormat:
    def test_monadic_and_dyadic_format(self) -> None:
        s = Session(io=1, assign="one-char")
        s("Lpp { 10")
        # Round-trip format -> execute
        s("d { 0.7 0.8 0.9, 7 8 9%10")
        np.testing.assert_array_equal(s("d - B@J J@N d"), np.zeros(6))

        # Matrix column E-format promotion
        s("Lpp { 4")
        s("m { 0.78901 X (10*I 6) J.X 1 1e`10 1e`6 0.01 0.1")
        fm = s("J@N m")
        assert fm.ndim == 2 and fm.shape[0] == 6
        row0 = "".join(fm[0].tolist())
        assert "7.89e0" in row0 and "7.89e`10" in row0 and "0.00000789" in row0

        # Dyadic format: fixed, scientific, overflow '***', empty shape
        out = "".join(s("4 1 J@N `.99 `.89 0 7.5 11.5").tolist())
        assert out == "`1.0`0.9 0.0 7.511.5"

        overflow = "".join(s("5 4 J@N 123.45").tolist())
        assert overflow == "*****"

        np.testing.assert_array_equal(
            s("R 1 0 2 0 4 0 8 0 J@N 0 4 R 1"),
            [0.0, 15.0],
        )
