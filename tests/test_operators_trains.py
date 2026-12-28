# Copyright (C) 2026 Greg Johnson
# SPDX-License-Identifier: GPL-2.0-only

r"""Tests for Pass B: first-class operators (⍨, ∘, ⍤, ⍣, general /, \, N-wise /) & tacit trains."""

from __future__ import annotations

import numpy as np
import pytest

from napl import Session
from napl.errors import AplDomainError, AplLengthError, AplSyntaxError


class TestCommuteOperator:
    def test_selfie_swap_constant_and_products(self) -> None:
        s = Session(io=1)
        assert float(s.eval("X~@: 5")) == pytest.approx(25.0)
        np.testing.assert_allclose(s.eval("+~@: 1 2 3"), [2.0, 4.0, 6.0])
        assert float(s.eval("2 %~@: 10")) == pytest.approx(5.0)
        assert float(s.eval("10 -~@: 3")) == pytest.approx(-7.0)

        # Named derived function & Python interop
        s.eval("sq { X~@:")
        assert float(s.eval("sq 7")) == pytest.approx(49.0)
        assert float(s.v.sq(9)) == pytest.approx(81.0)

        # Chained with inner & outer products (left-to-right operator assoc)
        s.eval("m { 2 2 R 1 2 3 4")
        np.testing.assert_allclose(s.eval("+.X~@: m"), [[7.0, 10.0], [15.0, 22.0]])
        np.testing.assert_allclose(
            s.eval("J.X~@: 1 2 3"),
            [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [3.0, 6.0, 9.0]],
        )

        # Constant derived function `v~@:`
        assert float(s.eval("(42~@:) 1 2 3")) == pytest.approx(42.0)
        assert float(s.eval("10 (42~@:) 20")) == pytest.approx(42.0)

        # Unicode ⍨ and with dfn
        assert float(s.eval("×⍨ 6")) == pytest.approx(36.0)
        assert float(s.eval("2 ÷⍨ 10")) == pytest.approx(5.0)
        assert float(s.eval("10 {@{ A - W }@} ~@: 3")) == pytest.approx(-7.0)
        assert float(s.eval("10 ({@{ A - W }@} ~@:) 3")) == pytest.approx(-7.0)


class TestBindAndBesideOperators:
    def test_curry_bind_and_beside_touchtype_and_unicode(self) -> None:
        s = Session(io=1)
        s.eval("dbl { 2 J X")
        s.eval("half { % J 2")
        assert float(s.eval("dbl 5")) == pytest.approx(10.0)
        assert float(s.eval("half 10")) == pytest.approx(5.0)
        assert float(s.v.dbl(6)) == pytest.approx(12.0)

        # Inline bind (no parens needed for `a J f w` or `f J w x`)
        assert float(s.eval("2 J X 5")) == pytest.approx(10.0)
        assert float(s.eval("10 + 2 J X 5")) == pytest.approx(20.0)
        s.eval("x { 10")
        assert float(s.eval("% J 2 x")) == pytest.approx(5.0)
        assert float(s.eval("(% J 2) 10")) == pytest.approx(5.0)

        # Beside `f J g`: monadic `f (g w)`, dyadic `a f (g w)`
        assert float(s.eval("(- J (+/)) 1 2 3")) == pytest.approx(-6.0)
        # Left-to-right operator assoc: `(- J +/)` is `(- J +) /` -> `1 - (2 - 3) = 2`
        assert float(s.eval("(- J +/) 1 2 3")) == pytest.approx(2.0)
        assert float(s.eval("2 (X J -) 5")) == pytest.approx(-10.0)
        assert float(s.eval("2 X J - 5")) == pytest.approx(-10.0)

        # Left-to-right associativity: `(f ∘ g) ∘ h`
        assert float(s.eval("((2 J X) J (10 J +)) 3")) == pytest.approx(26.0)

        # Outer product `J.` unaffected (both scalar and general dfn!)
        np.testing.assert_allclose(
            s.eval("1 2 J.X 3 4"), [[3.0, 4.0], [6.0, 8.0]]
        )
        np.testing.assert_allclose(
            s.eval("1 2 J.{@{ A + 10 X W }@} 3 4"),
            [[31.0, 41.0], [32.0, 42.0]],
        )

        # Unicode ∘
        assert float(s.eval("(2∘×) 7")) == pytest.approx(14.0)
        assert float(s.eval("(÷∘2) 8")) == pytest.approx(4.0)
        assert float(s.eval("3 (×∘-) 4")) == pytest.approx(-12.0)

        # Bound function called dyadically raises syntax error
        with pytest.raises(AplSyntaxError):
            s.eval("10 dbl 5")


class TestPowerOperator:
    def test_fixed_count_dyadic_and_fixed_point(self) -> None:
        s = Session(io=1)
        assert float(s.eval("((1 + ⊢) *@: 5) 0")) == pytest.approx(5.0)
        assert float(s.eval("((2 J X) *@: 4) 1")) == pytest.approx(16.0)
        assert float(s.eval("((2 J X) *@: 0) 42")) == pytest.approx(42.0)

        # Dyadic power: `a (f *@: n) w`
        assert float(s.eval("3 (+ *@: 4) 10")) == pytest.approx(22.0)

        # Fixed point: Newton-Raphson sqrt(2) (both unparenthesized and parenthesized)
        assert float(s.eval("{@{ 0.5 X W + 2 % W }@} *@: = 1")) == pytest.approx(
            np.sqrt(2.0), rel=1e-12
        )
        assert float(s.eval("({@{ 0.5 X W + 2 % W }@} *@: =) 1")) == pytest.approx(
            np.sqrt(2.0), rel=1e-12
        )

        # Fixed point on vector using match `≡`
        np.testing.assert_allclose(
            s.eval("{@{ 0 S W - 1 }@} *@: ≡ 3 1 2"), [0.0, 0.0, 0.0]
        )

        # Unicode ⍣ (note `{` stays assign; dfn opens with `{@{`)
        assert float(s.eval("(2∘×⍣3) 5")) == pytest.approx(40.0)
        assert float(s.eval("({@{ 0.5×⍵+2÷⍵ }@}⍣=) 1")) == pytest.approx(
            np.sqrt(2.0), rel=1e-12
        )

        with pytest.raises(AplDomainError):
            s.eval("((2 J X) *@: `1) 5")


class TestRankOperator:
    def test_monadic_dyadic_negative_ragged_and_atop(self) -> None:
        s = Session(io=1)
        s.eval("m { 2 3 R I 6")

        # Monadic rank-1 (rows), with and without parens
        np.testing.assert_allclose(s.eval("(+/ J@: 1) m"), [6.0, 15.0])
        np.testing.assert_allclose(s.eval("+/ J@: 1 m"), [6.0, 15.0])
        np.testing.assert_allclose(
            s.eval("(+/ J@: 0) m"), [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        )

        # Reverse each row (positive & negative rank)
        np.testing.assert_allclose(
            s.eval("(O@| J@: 1) m"), [[3.0, 2.0, 1.0], [6.0, 5.0, 4.0]]
        )
        np.testing.assert_allclose(
            s.eval("(O@| J@: `1) m"), [[3.0, 2.0, 1.0], [6.0, 5.0, 4.0]]
        )

        # Dyadic rank: add scalar cell of left vector to rank-1 rows of matrix
        np.testing.assert_allclose(
            s.eval("(10 20) (+ J@: 0 1) m"),
            [[11.0, 12.0, 13.0], [24.0, 25.0, 26.0]],
        )
        np.testing.assert_allclose(
            s.eval("10 20 + J@: 0 1 m"),
            [[11.0, 12.0, 13.0], [24.0, 25.0, 26.0]],
        )

        # Dyadic catenate scalar to each row
        np.testing.assert_allclose(
            s.eval("(10 20) (, J@: 0 1) m"),
            [[10.0, 1.0, 2.0, 3.0], [20.0, 4.0, 5.0, 6.0]],
        )

        # Ragged cell assembly pads with fill (0)
        np.testing.assert_allclose(
            s.eval("(⍸ J@: 1) (2 3 R 1 0 1 0 1 0)"),
            [[1.0, 3.0], [2.0, 0.0]],
        )

        # Atop composition `f ⍤ g`
        assert float(s.eval("2 (- J@: +) 3")) == pytest.approx(-5.0)
        assert float(s.eval("(- ⍤ +) 3")) == pytest.approx(-3.0)

        # Unicode ⍤
        np.testing.assert_allclose(s.eval("(+/⍤1) m"), [6.0, 15.0])


class TestGeneralReduceScanAndNWise:
    def test_general_callable_reduce_and_scan(self) -> None:
        s = Session(io=1)
        # Right-to-left fold: 1 + 2*(2 + 2*3) = 17
        assert float(s.eval("{@{ A + 2 X W }@} / 1 2 3")) == pytest.approx(17.0)
        np.testing.assert_allclose(
            s.eval("{@{ A + 2 X W }@} \\ 1 2 3"), [1.0, 5.0, 17.0]
        )
        # Matrix last-axis & first-axis general reduction
        np.testing.assert_allclose(
            s.eval("{@{ A + 2 X W }@} / (2 3 R I 6)"), [17.0, 38.0]
        )
        np.testing.assert_allclose(
            s.eval("{@{ A + 2 X W }@} -@/ (2 3 R I 6)"), [9.0, 12.0, 15.0]
        )

        # Tradfn reduction & scan
        s.execute_line("G r { a mix b")
        s.execute_line("r { a + 2 X b")
        s.execute_line("G")
        assert float(s.eval("mix/ 1 2 3")) == pytest.approx(17.0)
        np.testing.assert_allclose(s.eval("mix\\ 1 2 3"), [1.0, 5.0, 17.0])

    def test_nwise_windowed_reduction_and_compress_preservation(self) -> None:
        s = Session(io=1)
        np.testing.assert_allclose(s.eval("2 +/ 1 2 3 4"), [3.0, 5.0, 7.0])
        np.testing.assert_allclose(s.eval("3 +/ 1 2 3 4"), [6.0, 9.0])
        np.testing.assert_allclose(s.eval("4 +/ 1 2 3 4"), [10.0])
        empty = s.eval("5 +/ 1 2 3 4")
        assert empty is not None and empty.shape == (0,)
        with pytest.raises(AplLengthError):
            s.eval("6 +/ 1 2 3 4")

        # Alternating & reversed-window differences
        np.testing.assert_allclose(s.eval("2 -/ 1 3 6 10"), [-2.0, -3.0, -4.0])
        np.testing.assert_allclose(s.eval("`2 -/ 1 3 6 10"), [2.0, 3.0, 4.0])

        # Matrix last axis, first axis, and explicit axis
        np.testing.assert_allclose(
            s.eval("2 +/ (2 3 R I 6)"), [[3.0, 5.0], [9.0, 11.0]]
        )
        np.testing.assert_allclose(
            s.eval("2 +-@/ (3 2 R I 6)"), [[4.0, 6.0], [8.0, 10.0]]
        )
        np.testing.assert_allclose(
            s.eval("2 +/[1] (3 2 R I 6)"), [[4.0, 6.0], [8.0, 10.0]]
        )

        # Curried N-wise reduction
        s.eval("pairsum { 2 J (+/)")
        np.testing.assert_allclose(s.eval("pairsum 1 2 3 4"), [3.0, 5.0, 7.0])

        # Classic compress & expand remain completely intact
        np.testing.assert_allclose(s.eval("1 0 1 / 10 20 30"), [10.0, 30.0])
        np.testing.assert_allclose(s.eval("(1 0 1) / 10 20 30"), [10.0, 30.0])
        np.testing.assert_allclose(s.eval("1 0 1 \\ 10 20"), [10.0, 0.0, 20.0])


class TestTacitTrains:
    def test_forks_atops_constant_forks_long_trains_and_interop(self) -> None:
        s = Session(io=1)

        # Classic mean fork: named & inline
        s.eval("mean { +/ % ≢")
        assert float(s.eval("mean 10 20 30 40")) == pytest.approx(25.0)
        assert float(s.eval("(+/ % ≢) 1 2 3 4 5")) == pytest.approx(3.0)
        assert float(s.v.mean([2, 4, 6, 8])) == pytest.approx(5.0)
        assert float(s.call("mean", [10, 20, 30])) == pytest.approx(20.0)

        # Constant left-tine fork
        s.eval("inc { 1 + ⊢")
        assert float(s.eval("inc 5")) == pytest.approx(6.0)
        assert float(s.eval("((1 + 1) + ⊢) 5")) == pytest.approx(7.0)

        # Dyadic fork: `a (f g h) w` = `(a f w) g (a h w)`
        assert float(s.eval("10 (⊢ - +) 3")) == pytest.approx(-10.0)
        assert float(s.eval("2 (+ X -) 5")) == pytest.approx(-21.0)

        # 2-train atop: `(f g) w` = `f g w`, `a (f g) w` = `f (a g w)`
        assert float(s.eval("(- +) 3")) == pytest.approx(-3.0)
        assert float(s.eval("2 (- +) 3")) == pytest.approx(-5.0)
        s.eval("negsum { - +/")
        assert float(s.eval("negsum 1 2 3")) == pytest.approx(-6.0)

        # 4-train `(- 1 + ⊢)` = `Atop(-, Fork(1, +, ⊢))`
        assert float(s.eval("(- 1 + ⊢) 5")) == pytest.approx(-6.0)

        # 5-train `(1 + 2 + ⊢)` = `Fork(1, +, Fork(2, +, ⊢))`
        assert float(s.eval("(1 + 2 + ⊢) 5")) == pytest.approx(8.0)

        # Chained function assignment & Lnc / Lnl visibility
        s.eval("m1 { m2 { +/ % ≢")
        assert float(s.eval("m1 2 4")) == pytest.approx(3.0)
        assert float(s.eval("m2 2 4")) == pytest.approx(3.0)
        assert int(s.eval("Lnc 'mean'")) == 3

        # Invalid 2-train (array + function) raises syntax error
        with pytest.raises(AplSyntaxError):
            s.eval("(1 +)")
        with pytest.raises(AplSyntaxError):
            s.eval("f { 2 +/")
