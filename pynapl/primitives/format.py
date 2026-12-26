"""Basic APL value printer matching aplette conventions (expanded in Milestone 2).

Handles:
- High-minus '`' for negative numbers and negative exponents
- Print precision (Qpp / Lpp) significant digits
- Page width (Qpw / Lpw) wrapping with 9-space continuation indent for vectors
- Column-aligned 2D+ numeric arrays with blank lines separating higher-rank planes
- Character arrays without inter-character spaces
"""

from __future__ import annotations

import math
from typing import List

import numpy as np

from ..values import AplValue

_WRAP_INDENT = "         "  # 9 spaces matching aplette/qa/printing.ref


def format_number(x: float, pp: int = 9) -> str:
    """Format a single float64 with print precision `pp` and APL high-minus `` ` ``."""
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "`Inf" if x < 0 else "Inf"
    if x == 0.0:
        return "0"

    neg = x < 0.0
    ax = abs(x)
    exp = int(math.floor(math.log10(ax)))

    # Use E-format when magnitude exceeds pp digits or is very small (< 1e-5)
    # Match aplette's general display: integers up to 10**pp print directly;
    # small values < 1e-5 or large values >= 10**pp use scientific notation.
    use_sci = (exp >= pp) or (exp <= -6)

    if use_sci:
        # Format with pp significant digits in scientific notation
        s = f"{ax:.{pp - 1}e}"
        mant_s, exp_s = s.split("e")
        if "." in mant_s:
            mant_s = mant_s.rstrip("0").rstrip(".")
        exp_i = int(exp_s)
        exp_fmt = f"`{-exp_i}" if exp_i < 0 else str(exp_i)
        out = f"{mant_s}e{exp_fmt}"
    else:
        # Fixed-point with `pp` significant digits
        decimals = max(0, pp - 1 - exp)
        rounded = round(ax, decimals)
        # Re-check carry-forward (e.g. 0.9999999999 -> 1, 9.999999999 -> 10)
        if rounded == 0.0:
            return "0"
        new_exp = int(math.floor(math.log10(rounded)))
        if new_exp >= pp:
            s = f"{rounded:.{pp - 1}e}"
            mant_s, exp_s = s.split("e")
            if "." in mant_s:
                mant_s = mant_s.rstrip("0").rstrip(".")
            exp_i = int(exp_s)
            exp_fmt = f"`{-exp_i}" if exp_i < 0 else str(exp_i)
            out = f"{mant_s}e{exp_fmt}"
        else:
            decimals = max(0, pp - 1 - new_exp)
            if decimals == 0:
                out = f"{rounded:.0f}"
            else:
                out = f"{rounded:.{decimals}f}".rstrip("0").rstrip(".")

    return ("`" + out) if neg else out


def _wrap_tokens(tokens: List[str], pw: int) -> str:
    """Wrap space-separated numeric tokens to page width `pw` with 9-space continuation."""
    if not tokens:
        return ""
    lines: List[str] = []
    current = tokens[0]
    for tok in tokens[1:]:
        if len(current) + 1 + len(tok) > pw and current.strip():
            lines.append(current)
            current = _WRAP_INDENT + tok
        else:
            current = current + " " + tok
    lines.append(current)
    return "\n".join(lines)


def _format_char_array(arr: np.ndarray, pw: int) -> str:
    if arr.size == 0:
        return ""
    if arr.ndim == 0:
        return str(arr.item())
    if arr.ndim == 1:
        text = "".join(arr.tolist())
        if len(text) <= pw or "\n" in text:
            return text
        return "\n".join(text[i : i + pw] for i in range(0, len(text), pw))
    if arr.ndim == 2:
        return "\n".join("".join(row.tolist()) for row in arr)
    # Rank >= 3: separate sub-arrays by (ndim - 2) blank lines
    sep = "\n" * (arr.ndim - 1)
    return sep.join(_format_char_array(sub, pw) for sub in arr)


def _format_num_array(arr: np.ndarray, pp: int, pw: int) -> str:
    if arr.size == 0:
        return ""
    if arr.ndim == 0:
        return format_number(float(arr.item()), pp)
    if arr.ndim == 1:
        toks = [format_number(float(x), pp) for x in arr.tolist()]
        return _wrap_tokens(toks, pw)

    # Rank >= 2: align columns globally across all rows
    cols = arr.shape[-1]
    flat_rows = arr.reshape((-1, cols))
    str_rows = [[format_number(float(x), pp) for x in row] for row in flat_rows.tolist()]
    widths = [max(len(r[c]) for r in str_rows) for c in range(cols)]

    def _render(sub: np.ndarray, offset: int) -> tuple[str, int]:
        if sub.ndim == 2:
            out_lines: List[str] = []
            for _ in range(sub.shape[0]):
                r = str_rows[offset]
                offset += 1
                line = " ".join(s.rjust(w) for s, w in zip(r, widths))
                out_lines.append(line)
            return "\n".join(out_lines), offset
        parts: List[str] = []
        for i in range(sub.shape[0]):
            block, offset = _render(sub[i], offset)
            parts.append(block)
        sep = "\n" * (sub.ndim - 1)
        return sep.join(parts), offset

    rendered, _ = _render(arr, 0)
    return rendered


def format_value(val: AplValue, *, pp: int = 9, pw: int = 72) -> str:
    """Format an AplValue into its display string (without trailing newline)."""
    if val.is_char:
        return _format_char_array(val.arr, pw)
    return _format_num_array(val.arr, pp, pw)
