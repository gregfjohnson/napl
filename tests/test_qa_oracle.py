# Copyright (C) 2026 Greg Johnson
# SPDX-License-Identifier: GPL-2.0-only

"""Three-tier QA oracle harness for validating napl against aplette/qa/*.inp & .ref.

Tiers (DESIGN.md Section 8):
1. Tier 1 (default): Semantic/numeric comparison — strips trailing whitespace,
   unwraps Qpw continuation lines (9 leading spaces), parses APL numbers
   (`` ` `` -> ``-``, ``e` `` -> ``e-``), and compares numeric lines element-wise
   with ``np.isclose``.
2. Tier 2: Normalized error comparison — matches error class names
   (e.g. "Syntax Error", "Domain Error", "Rank Error", ...) without coupling
   to exact caret position or detail wording.
3. Tier 3: Optional strict line diff — exact line-for-line equality.
"""

from __future__ import annotations

import io
import os
import re
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pytest

from napl import Session

DEFAULT_QA_DIR = Path(
    os.environ.get(
        "NAPL_APLETTE_QA",
        str(Path(__file__).resolve().parent.parent.parent / "aplette" / "qa"),
    )
)

# Milestone 2 + Milestone 3 QA suites (Milestone 4 adds quad_vars.sh).
MILESTONE_READY_SUITES: List[str] = [
    # Milestone 2
    "scalar_monadic",
    "scalar_dyadic",
    "trig",
    "mixed_monadic",
    "mixed_dyadic",
    "struct_monadic",
    "struct_dyadic",
    "encode",
    "format",
    "printing",
    # Milestone 3
    "userfunc_nilret1",
    "userfunc_twoargs1",
    "userfunc_onearg1",
    "userfunc_withret1",
    "userfunc_stdin",
    "userfunc_shadow_arg",
    "userfunc_shadow_globals",
    "userfunc_shadow_undefined",
    "userfunc_shadow2",
    "userfunc_t1",
    "quad_fx",
]

_APL_NUM_RE = re.compile(
    r"^[`-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][`-]?\d+)?$"
)

_ERROR_CLASS_RE = re.compile(
    r"^(Axis Error|Domain Error|Implicit Error|Index Error|Length Error|"
    r"Limit Error|Rank Error|Syntax Error|Value Error|Interrupt|"
    r"Botch Error|Security Error)\b"
)

_WRAP_PREFIX = "         "  # 9 spaces (aplette Qpw continuation indent)


def parse_apl_number(token: str) -> Optional[float]:
    """Parse a single APL-formatted number token (`` ` `` -> ``-``), or None."""
    if not _APL_NUM_RE.match(token):
        return None
    normalized = token.replace("`", "-")
    try:
        val = float(normalized)
    except ValueError:
        return None
    return 0.0 if val == 0.0 else val


def parse_numeric_line(line: str) -> Optional[List[float]]:
    """If every whitespace-separated token on `line` is an APL number, return them."""
    toks = line.strip().split()
    if not toks:
        return None
    nums: List[float] = []
    for tok in toks:
        v = parse_apl_number(tok)
        if v is None:
            return None
        nums.append(v)
    return nums


def extract_error_class(line: str) -> Optional[str]:
    """Extract normalized APL error class from a line, if it is an error line."""
    m = _ERROR_CLASS_RE.match(line.strip())
    return m.group(1) if m else None


def unwrap_qpw_lines(text: str) -> List[str]:
    """Strip trailing whitespace and join Qpw-wrapped numeric continuation lines."""
    raw_lines = [ln.rstrip() for ln in text.splitlines()]
    while raw_lines and raw_lines[-1] == "":
        raw_lines.pop()

    merged: List[str] = []
    for ln in raw_lines:
        # Exact 9-space continuation indent (not arbitrary right-justified columns)
        if (
            merged
            and ln.startswith(_WRAP_PREFIX)
            and len(ln) > len(_WRAP_PREFIX)
            and ln[len(_WRAP_PREFIX)] != " "
            and parse_numeric_line(ln) is not None
            and parse_numeric_line(merged[-1]) is not None
        ):
            merged[-1] = merged[-1] + " " + ln.strip()
        else:
            merged.append(ln)
    return merged


def _normalize_blank_lines(lines: List[str]) -> List[str]:
    """Collapse runs of multiple blank lines into a single blank line for Tier 1."""
    out: List[str] = []
    for ln in lines:
        if ln == "" and out and out[-1] == "":
            continue
        out.append(ln)
    return out


def compare_tier1_semantic(
    actual: str,
    expected: str,
    *,
    rtol: float = 1e-5,
    atol: float = 1e-12,
) -> Tuple[bool, str]:
    """Tier 1 + Tier 2 semantic/numeric & normalized-error oracle comparison."""
    act_lines = _normalize_blank_lines(unwrap_qpw_lines(actual))
    exp_lines = _normalize_blank_lines(unwrap_qpw_lines(expected))

    if len(act_lines) != len(exp_lines):
        return (
            False,
            f"line count mismatch: actual={len(act_lines)} vs expected={len(exp_lines)}\n"
            f"actual:   {act_lines[:10]}\nexpected: {exp_lines[:10]}",
        )

    for idx, (a_ln, e_ln) in enumerate(zip(act_lines, exp_lines), start=1):
        # Tier 2: normalized error class matching
        e_err = extract_error_class(e_ln)
        a_err = extract_error_class(a_ln)
        if e_err is not None or a_err is not None:
            if a_err != e_err:
                return (
                    False,
                    f"line {idx} error mismatch: actual={a_ln!r} ({a_err}) "
                    f"vs expected={e_ln!r} ({e_err})",
                )
            continue

        # Tier 1: numeric element-wise comparison
        a_nums = parse_numeric_line(a_ln)
        e_nums = parse_numeric_line(e_ln)
        if a_nums is not None and e_nums is not None:
            if len(a_nums) != len(e_nums):
                return (
                    False,
                    f"line {idx} numeric count mismatch: actual={a_ln!r} vs expected={e_ln!r}",
                )
            if not np.allclose(a_nums, e_nums, rtol=rtol, atol=atol):
                return (
                    False,
                    f"line {idx} numeric mismatch: actual={a_nums} vs expected={e_nums}",
                )
            continue

        # Text line comparison (trailing whitespace already stripped)
        if a_ln != e_ln:
            return (
                False,
                f"line {idx} text mismatch:\n  actual:   {a_ln!r}\n  expected: {e_ln!r}",
            )

    return True, ""


def compare_tier3_strict(actual: str, expected: str) -> Tuple[bool, str]:
    """Tier 3: strict line-by-line comparison."""
    act_lines = actual.splitlines()
    exp_lines = expected.splitlines()
    if act_lines == exp_lines:
        return True, ""
    for idx, (a, e) in enumerate(zip(act_lines, exp_lines), start=1):
        if a != e:
            return False, f"strict diff at line {idx}:\n  actual:   {a!r}\n  expected: {e!r}"
    return (
        False,
        f"strict diff line count: actual={len(act_lines)} vs expected={len(exp_lines)}",
    )


def _normalize_legacy_aplette_branches(src: str) -> str:
    """Convert legacy aplette leading `}` branch lines to modern `->` for QA oracle parity."""
    out_lines: List[str] = []
    for ln in src.splitlines(keepends=True):
        stripped = ln.lstrip(" \t")
        if stripped.startswith("}"):
            indent = ln[: len(ln) - len(stripped)]
            out_lines.append(indent + "->" + stripped[1:])
        else:
            out_lines.append(ln)
    return "".join(out_lines)


def run_qa_script(
    inp_text: str,
    *,
    io_origin: int = 1,
    cwd: Optional[Path] = None,
    stdin_text: Optional[str] = None,
) -> str:
    """Run an APL script string through a fresh Session and capture stdout."""
    prev_cwd = os.getcwd()
    try:
        if cwd is not None:
            os.chdir(cwd)
        out = io.StringIO()
        err = io.StringIO()
        inp_stream = io.StringIO(stdin_text) if stdin_text is not None else None
        sess = Session(
            io=io_origin,
            stdin=inp_stream,
            stdout=out,
            stderr=err,
            assign="one-char",
        )
        normalized = _normalize_legacy_aplette_branches(inp_text)
        sess.run_stream(io.StringIO(normalized), print_results=True)
        return out.getvalue()
    finally:
        os.chdir(prev_cwd)


# ---------------------------------------------------------------------------
# Oracle comparator self-tests (always active, independent of aplette/qa path)
# ---------------------------------------------------------------------------


def test_oracle_tier1_numeric_and_unwrap() -> None:
    expected = (
        "1 2 3 4 5\n"
        "         6 7 8\n"
        "`0 1.5e`3\n"
    )
    actual = "1 2 3 4 5 6 7 8  \n0 0.0015\n"
    ok, msg = compare_tier1_semantic(actual, expected)
    assert ok, msg


def test_oracle_tier1_numeric_mismatch_detected() -> None:
    ok, msg = compare_tier1_semantic("1 2 3.1\n", "1 2 3.0\n")
    assert not ok
    assert "numeric mismatch" in msg


def test_oracle_tier2_error_class_matching() -> None:
    ok, msg = compare_tier1_semantic(
        "Domain Error: cannot mix character and numeric operands.\n",
        "Domain Error: dscal - types do not match.\n",
    )
    assert ok, msg

    ok2, _ = compare_tier1_semantic("Rank Error.\n", "Domain Error.\n")
    assert not ok2


def test_oracle_tier3_strict_diff() -> None:
    ok, _ = compare_tier3_strict("a b\n1 2\n", "a b\n1 2\n")
    assert ok
    ok2, msg = compare_tier3_strict("a b \n1 2\n", "a b\n1 2\n")
    assert not ok2
    assert "line 1" in msg


# ---------------------------------------------------------------------------
# Parametrized aplette/qa suite runner (skeleton for Milestones 2-4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("suite_name", MILESTONE_READY_SUITES)
def test_aplette_qa_suite(suite_name: str) -> None:
    inp_path = DEFAULT_QA_DIR / f"{suite_name}.inp"
    ref_path = DEFAULT_QA_DIR / f"{suite_name}.ref"
    if not inp_path.exists() or not ref_path.exists():
        pytest.skip(f"aplette QA suite not accessible at {DEFAULT_QA_DIR}")

    actual = run_qa_script(inp_path.read_text(encoding="utf-8"), cwd=DEFAULT_QA_DIR)
    expected = ref_path.read_text(encoding="utf-8")
    ok, msg = compare_tier1_semantic(actual, expected)
    assert ok, f"{suite_name}: {msg}"


def test_aplette_qa_quad_vars() -> None:
    """Validate aplette/qa/quad_vars.sh + quad_vars.stdin against quad_vars.ref."""
    script_path = DEFAULT_QA_DIR / "quad_vars.sh"
    stdin_path = DEFAULT_QA_DIR / "quad_vars.stdin"
    ref_path = DEFAULT_QA_DIR / "quad_vars.ref"
    if not script_path.exists() or not stdin_path.exists() or not ref_path.exists():
        pytest.skip(f"aplette QA quad_vars suite not accessible at {DEFAULT_QA_DIR}")

    actual = run_qa_script(
        script_path.read_text(encoding="utf-8"),
        cwd=DEFAULT_QA_DIR,
        stdin_text=stdin_path.read_text(encoding="utf-8"),
    )
    expected = ref_path.read_text(encoding="utf-8")
    ok, msg = compare_tier1_semantic(actual, expected)
    assert ok, f"quad_vars: {msg}"
