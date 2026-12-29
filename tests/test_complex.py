# Copyright (C) 2026 Greg Johnson
# SPDX-License-Identifier: GPL-2.0-only

"""Phase 2 tests: auto-promoting float64 <-> complex128 support."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from napl import AplDomainError, AplValue, Session
from napl.primitives.format import format_value


class TestComplexAutoPromotion:
    def test_real_stays_float64_and_complex_promotes_and_demotes(self) -> None:
        s = Session(io=0)

        # Pure real stays float64
        r = s("1 2 3 + 4 5 6")
        assert r.dtype == np.float64

        # `1 * 0.5 auto-promotes to complex128 (0J1)
        i = s("`1 * 0.5")
        assert i.dtype == np.complex128
        np.testing.assert_allclose(i, 1j)

        # (0J1) * 2 auto-demotes back to float64 (-1.0)
        m1 = s("(0J1) * 2")
        assert m1.dtype == np.float64
        assert m1 == -1.0

        # Euler's identity: (* 0J1 X O 1) + 1 == 0.0 (float64!)
        euler = s("(* 0J1 X O 1) + 1")
        assert euler.dtype == np.float64
        assert euler == 0.0

        # Natural log of negative real auto-promotes to complex
        ln_neg = s("*@O `1")
        assert ln_neg.dtype == np.complex128
        np.testing.assert_allclose(ln_neg, 1j * math.pi)

    def test_complex_literals_vs_outer_product_jot(self) -> None:
        s = Session(io=1)

        # Complex literals (uppercase J and lowercase j) and vector collapsing
        v = s("3J4 `1J`2 5 0j1")
        assert v.dtype == np.complex128
        np.testing.assert_array_equal(v, [3 + 4j, -1 - 2j, 5 + 0j, 1j])

        # Real literal with J0 stays float64
        r = s("5J0")
        assert r.dtype == np.float64 and r == 5.0

        # Outer product `J.` is completely unaffected
        op = s("1 2 J.+ 10 20")
        assert op.dtype == np.float64
        np.testing.assert_array_equal(op, [[11, 21], [12, 22]])

    def test_conjugate_direction_modulus_and_circular_8_to_12(self) -> None:
        s = Session(io=0)

        # Monadic + is complex conjugate
        np.testing.assert_array_equal(s("+ 3J4"), 3 - 4j)
        # Real + stays real float64
        r = s("+ 3.5")
        assert r.dtype == np.float64 and r == 3.5

        # Modulus | returns real float64
        mag = s("| 3J4")
        assert mag.dtype == np.float64 and mag == 5.0

        # Direction × gives unit circle z / |z|
        np.testing.assert_allclose(s("X 3J4"), 0.6 + 0.8j)

        # Circular 9○ real, 10○ mag, 11○ imag, 12○ phase, -10○ conj, -11○ ×i, -12○ e^(iz)
        assert s("9 O 3J4") == 3.0 and s("9 O 3J4").dtype == np.float64
        assert s("10 O 3J4") == 5.0 and s("10 O 3J4").dtype == np.float64
        assert s("11 O 3J4") == 4.0 and s("11 O 3J4").dtype == np.float64
        np.testing.assert_allclose(s("12 O 0J1"), math.pi / 2)
        np.testing.assert_array_equal(s("`10 O 3J4"), 3 - 4j)
        np.testing.assert_array_equal(s("`11 O 3"), 3j)
        np.testing.assert_allclose(s("`12 O O 1"), -1.0)
        assert s("`12 O O 1").dtype == np.float64

    def test_mcdonnell_floor_ceil_residue_and_ordering_errors(self) -> None:
        s = Session(io=0)

        # McDonnell's floor: 0.6 + 0.7i has fx+fy=1.3>=1, fy>fx -> 0 + 1i
        np.testing.assert_array_equal(s("D 0.6J0.7"), 1j)
        # 0.7 + 0.6i has fx+fy=1.3>=1, fx>=fy -> 1 + 0i (demotes to float64!)
        f2 = s("D 0.7J0.6")
        assert f2.dtype == np.float64 and f2 == 1.0
        # 0.3 + 0.4i has fx+fy=0.7<1 -> 0
        assert s("D 0.3J0.4") == 0.0

        # Complex equality works; ordering/grade raises DomainError
        assert s("3J4 = 3J4") == 1.0
        assert s("3J4 /@= 3J`4") == 1.0
        with pytest.raises(AplDomainError):
            s("3J4 < 5J6")
        with pytest.raises(AplDomainError):
            s("A@| 1J2 3J4")

    def test_complex_linear_algebra_fft_interop_and_save_load(self, tmp_path: Path) -> None:
        s = Session(io=0)

        # Complex matrix multiply and domino inverse
        s("m <- 2 2 R 1J1 0 0 0J2")
        inv = s("L@% m")
        prod = s("m +.X L@% m")
        np.testing.assert_allclose(prod, np.eye(2), atol=1e-12)
        assert prod.dtype == np.float64  # identity matrix demotes cleanly to float64!

        # Python np.fft.fft -> APL -> back to Python!
        sig = np.array([1.0, 2.0, 0.0, -1.0])
        s.v.spec = np.fft.fft(sig)
        assert s.v.spec.dtype == np.complex128
        # Power spectrum |spec|*2 is real float64!
        pwr = s("(| spec) * 2")
        assert pwr.dtype == np.float64
        np.testing.assert_allclose(pwr, np.abs(np.fft.fft(sig)) ** 2)

        # Formatting complex values
        assert format_value(AplValue.scalar_num(3 - 4j)) == "3J`4"
        assert format_value(AplValue.scalar_num(1j)) == "0J1"

        # )save / )load round-trips complex128 arrays cleanly with allow_pickle=False
        ws = tmp_path / "cplx_ws"
        s.save(ws)
        s2 = Session(io=0)
        s2.load(ws)
        assert s2.get("spec").dtype == np.complex128
        np.testing.assert_array_equal(s2.get("spec"), np.fft.fft(sig))

    def test_dyadic_format_complex_fixed_scientific_overflow_and_matrix(self) -> None:
        s = Session(io=0)

        # Fixed-point scalar: full width covers re + 'J' + im, precision applies to both
        assert "".join(s("12 2 J@N 3.14159J`2.71828").tolist()) == "  3.14J`2.72"
        assert "".join(s("0 2 J@N 3.14159J`2.71828").tolist()) == "3.14J`2.72"

        # Overflow fills full width with '*'
        assert "".join(s("8 2 J@N 3.14159J`2.71828").tolist()) == "********"

        # Negative tiny imaginary part rounds cleanly to 0.00 (no negative zero)
        assert "".join(s("10 2 J@N 1J`1e`16").tolist()) == " 1.00J0.00"

        # Scientific notation (d < 0): applies |d| sig figs to both parts
        assert "".join(s("16 `3 J@N 12.34J`0.00567").tolist()) == " 1.23e1J`5.67e`3"
        assert "".join(s("10 `3 J@N 12.34J`0.00567").tolist()) == "**********"

        # Round-trip formatted complex vector through execute (B@J)
        fmt_vec = "".join(s("14 2 J@N 1.25J`2.5 0J3.75 4").tolist())
        assert fmt_vec == "    1.25J`2.50     0.00J3.75          4.00"
        np.testing.assert_allclose(s(f"B@J '{fmt_vec}'"), [1.25 - 2.5j, 3.75j, 4.0])

        # Matrix with per-column (w, d) pairs and mixed real/complex entries (e.g. fmat)
        s("fmat <- * 0J1 X (I 4) J.X I 4")
        grid = s("14 2 J@N fmat")
        assert grid.shape == (4, 56)
        rows = ["".join(r.tolist()) for r in grid]
        assert rows[0] == "          1.00          1.00          1.00          1.00"
        assert rows[1] == "          1.00     0.54J0.84    `0.42J0.91    `0.99J0.14"

        # Per-column specs (2 * ncol) on 2x2 complex matrix
        m_grid = s("8 1 12 2 J@N 2 2 R 1J2 3.456J`7.891 5 0J1.234")
        assert m_grid.shape == (2, 20)
        m_rows = ["".join(r.tolist()) for r in m_grid]
        assert m_rows[0] == " 1.0J2.0  3.46J`7.89"
        assert m_rows[1] == "     5.0   0.00J1.23"
