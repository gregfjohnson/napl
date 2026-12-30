# Copyright (C) 2026 Greg Johnson
# SPDX-License-Identifier: GPL-2.0-only

"""Phase 3 tests: Unicode APL lexer, modern flat-array primitives, numeric GCD/LCM, and )copy."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest

from napl import AplDomainError, Session


class TestUnicodeLexer:
    def test_unicode_apl_expressions_and_mixed_mode(self) -> None:
        s = Session(io=1)

        # Pure Unicode APL expression with ¯ high-minus, ⍴, ⍳, ×, ←, ⍝ comment
        np.testing.assert_array_equal(
            s("a ← 2 3 ⍴ ¯1 + ⍳6 ⍝ unicode comment"),
            [[0, 1, 2], [3, 4, 5]],
        )
        np.testing.assert_array_equal(s("+/ a"), [3, 12])
        np.testing.assert_array_equal(s("+⌿ a"), [3, 5, 7])
        np.testing.assert_array_equal(s("1 2 ∘.× 10 20"), [[10, 20], [20, 40]])

        # Unicode ⎕IO (case-insensitive)
        s("⎕IO ← 0")
        assert s.Qio == 0
        np.testing.assert_array_equal(s("⍳4"), [0, 1, 2, 3])
        s("⎕IO ← 1")

        # Mixed touchtype + Unicode on the same line
        assert s("+/ 2 X ⍳3") == 12.0


class TestModernFlatArrayPrimitives:
    def test_tally_depth_match_notmatch_and_tacks(self) -> None:
        s = Session(io=1)

        # Tally ≢
        assert s("≢ 42") == 1.0
        assert s("≢ 1 2 3") == 3.0
        assert s("≢ 4 5 ⍴ ⍳20") == 4.0
        assert s("≢ 0 5 ⍴ 0") == 0.0

        # Depth ≡ (flat-array: 0 for scalar, 1 for any array of rank >= 1)
        assert s("≡ 42") == 0.0
        assert s("≡ 1 2 3") == 1.0
        assert s("≡ 2 3 ⍴ ⍳6") == 1.0

        # Match ≡ and Not-Match ≢
        assert s("(2 2 ⍴ ⍳4) ≡ 2 2 ⍴ ⍳4") == 1.0
        assert s("(2 2 ⍴ ⍳4) ≡ 4 ⍴ ⍳4") == 0.0
        assert s("(2 2 ⍴ ⍳4) ≢ 4 ⍴ ⍳4") == 1.0
        assert s("'abc' ≡ 'abc'") == 1.0
        assert s("'12' ≡ 1 2") == 0.0
        assert s("(2 0 ⍴ 0) ≡ 2 0 ⍴ 0") == 1.0
        assert s("(2 0 ⍴ 0) ≡ 3 0 ⍴ 0") == 0.0

        # Tacks ⊢ and ⊣
        assert s("⊢ 10") == 10.0
        assert s("⊣ 10") == 10.0
        assert s("10 ⊢ 20") == 20.0
        assert s("10 ⊣ 20") == 10.0
        # ⊢ a ← 1+2 evaluates to 3 AND prints when executed at top level
        out = io.StringIO()
        s2 = Session(io=1, stdout=out)
        s2.execute_line("⊢ a ← 1 + 2")
        assert out.getvalue().strip() == "3"
        assert s2.get("a") == 3.0

    def test_where_and_interval_index(self) -> None:
        s = Session(io=1)
        # Monadic ⍸ on boolean & non-negative integer vectors
        np.testing.assert_array_equal(s("⍸ 0 1 0 1 1"), [2, 4, 5])
        np.testing.assert_array_equal(s("⍸ 0 2 0 1"), [2, 2, 4])
        # Monadic ⍸ on 2D matrix returns flat (k, 2) coordinate matrix
        coords = s("⍸ 2 3 ⍴ 1 0 1 0 1 0")
        np.testing.assert_array_equal(coords, [[1, 1], [1, 3], [2, 2]])

        # Dyadic ⍸ (interval index) with Lio=1
        np.testing.assert_array_equal(
            s("0 10 20 ⍸ ¯5 0 5 10 15 20 25"),
            [0, 1, 1, 2, 2, 3, 3],
        )

        # With Lio=0 (NumPy parity!)
        s0 = Session(io=0)
        np.testing.assert_array_equal(s0("⍸ 0 1 0 1 1"), [1, 3, 4])
        np.testing.assert_array_equal(
            s0("⍸ 2 3 ⍴ 1 0 1 0 1 0"),
            [[0, 0], [0, 2], [1, 1]],
        )
        np.testing.assert_array_equal(
            s0("0 10 20 ⍸ ¯5 0 5 10 15 20 25"),
            [-1, 0, 0, 1, 1, 2, 2],
        )

    def test_table_and_catenate_first(self) -> None:
        s = Session(io=1)
        assert s("⍪ 5").shape == (1, 1)
        np.testing.assert_array_equal(s("⍪ 1 2 3"), [[1], [2], [3]])
        assert s("⍪ 2 3 4 ⍴ ⍳24").shape == (2, 12)

        # Dyadic ⍪ stacks rows along first axis
        np.testing.assert_array_equal(
            s("(2 3 ⍴ ⍳6) ⍪ 10 20 30"),
            [[1, 2, 3], [4, 5, 6], [10, 20, 30]],
        )

    def test_unique_union_intersection_without_and_find(self) -> None:
        s = Session(io=1)

        # Monadic ∪ (Unique) preserves first-appearance order
        np.testing.assert_array_equal(s("∪ 3 1 4 1 5 9 2 6 5"), [3, 1, 4, 5, 9, 2, 6])
        assert "".join(s("∪ 'banana'").tolist()) == "ban"
        # Unique rows of a matrix
        np.testing.assert_array_equal(
            s("∪ 4 2 ⍴ 1 2 3 4 1 2 5 6"),
            [[1, 2], [3, 4], [5, 6]],
        )

        # Dyadic ∪ (Union), ∩ (Intersection), ~ (Without)
        np.testing.assert_array_equal(s("1 2 2 ∪ 2 3 4 3"), [1, 2, 2, 3, 4])
        np.testing.assert_array_equal(s("1 2 3 4 ∩ 2 4 6"), [2, 4])
        np.testing.assert_array_equal(s("1 2 3 4 2 ~ 2 4"), [1, 3])
        assert "".join(s("'hello world' ~ 'lo'").tolist()) == "he wrd"

        # Dyadic ⍷ (Find) 1D and 2D
        np.testing.assert_array_equal(s("'ab' ⍷ 'cabab'"), [0, 1, 0, 1, 0])
        np.testing.assert_array_equal(
            s("(2 2 ⍴ 1 2 4 5) ⍷ 3 3 ⍴ ⍳9"),
            [[1, 0, 0], [0, 0, 0], [0, 0, 0]],
        )
        # Left-padding lower-rank needle against 2D haystack
        np.testing.assert_array_equal(
            s("'ab' ⍷ 2 4 ⍴ 'cabxabxy'"),
            [[0, 1, 0, 0], [1, 0, 0, 0]],
        )

    def test_numeric_gcd_and_lcm(self) -> None:
        s = Session(io=1)

        # Boolean behavior unchanged
        np.testing.assert_array_equal(s("0 1 J.V 0 1"), [[0, 1], [1, 1]])
        np.testing.assert_array_equal(s("0 1 J.^ 0 1"), [[0, 0], [0, 1]])

        # Integer GCD (∨ / V) and LCM (∧ / ^)
        assert s("6 V 9") == 3.0
        assert s("6 ^ 9") == 18.0
        assert s("0 V 7") == 7.0
        assert s("0 ^ 7") == 0.0
        assert s("V/ 12 18 30") == 6.0
        assert s("^/ 4 6 10") == 60.0

        # Non-integer real GCD
        np.testing.assert_allclose(s("0.5 V 0.75"), 0.25)

        # Gaussian integer GCD: gcd(2, 1+i) == 1+i
        np.testing.assert_allclose(s("2 V 1J1"), 1 + 1j)


class TestWorkspaceCopy:
    def test_workspace_copy_preserves_existing_vars_and_io(self, tmp_path: Path) -> None:
        # Save a workspace with a var and a modern-primitive tradfn
        ws_path = tmp_path / "helpers"
        src = Session(io=1, stdout=io.StringIO())
        src.let(bonus=10.0)
        src.run_stream(
            io.StringIO("∇ z ← tally x\nz ← ≢ x\n∇\n"),
            print_results=False,
            stop_on_error=True,
        )
        src.execute_line(f")save {ws_path}")

        # )copy preserves existing vars and Lio=0!
        out = io.StringIO()
        s = Session(io=0, stdout=out)
        s.let(keep=99.0)
        s.execute_line(f")copy {ws_path}")
        assert s.Qio == 0
        assert s.get("keep") == 99.0
        assert s.get("bonus") == 10.0
        assert s("tally 3 4 R I 12") == 3.0

        # )load into a fresh Session also works cleanly
        s2 = Session(io=0, stdout=io.StringIO())
        s2.execute_line(f")load {ws_path}")
        assert s2.Qio == 1
        assert s2("tally 2 3 R I 6") == 2.0
