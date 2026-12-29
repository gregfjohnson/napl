# Copyright (C) 2026 Greg Johnson
# SPDX-License-Identifier: GPL-2.0-only

"""APL value printing and monadic/dyadic format (⍕ / J@N).

Matches aplette/source/format/fp_digits.c, fp_mfmt.c, fp_dfmt.c, and print/:
- High-minus '`' for negative numbers and negative exponents
- Column-wide E-format promotion and decimal-point alignment for rank >= 2
- Per-element formatting for rank <= 1 (vectors wrap at Qpw with 9-space indent)
- Monadic ⍕ returns char array (passthrough for char inputs, formatted char array for numeric)
- Dyadic (w d) ⍕ a formats fixed-point (d >= 0) or scientific (d < 0) with '*' overflow fill
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from ..env import Env
from ..errors import AplDomainError, AplLengthError
from ..values import AplValue, CHAR_DTYPE

_WRAP_INDENT = "         "  # 9 spaces matching aplette/qa/printing.ref


@dataclass
class _ColSpec:
    exp: bool = False
    left_ratn: int = 0
    right_ratn: int = 0
    left_expn: int = 0
    right_expn: int = 0
    digit_expn: int = 0


def _decompose_float(x: float, pp: int) -> Tuple[bool, str, int]:
    """Decompose finite float x at precision pp -> (neg, sig_digits_stripped, exp_val)."""
    if x == 0.0:
        return False, "0", 0
    neg = x < 0.0
    ax = abs(x)
    s = f"{ax:.{pp - 1}e}"
    mant_s, exp_s = s.split("e")
    exp_val = int(exp_s)
    digits_only = mant_s.replace(".", "").rstrip("0")
    if not digits_only:
        digits_only = "0"
    return neg, digits_only, exp_val


def _update_col_spec(x: float, pp: int, spec: _ColSpec) -> None:
    """Port of aplette/source/format/fp_digits.c."""
    if not math.isfinite(x):
        spec.left_ratn = max(spec.left_ratn, 4 if x < 0 else 3)
        return

    neg, digits_str, exp_val = _decompose_float(x, pp)
    sign = 1 if neg else 0
    n_digits = len(digits_str)
    right_expn = n_digits - 1

    if x == 0.0:
        exp_str = "0"
    else:
        exp_str = f"`{-exp_val}" if exp_val < 0 else str(exp_val)

    spec.left_expn = max(spec.left_expn, sign + 1)
    spec.right_expn = max(spec.right_expn, right_expn)
    spec.digit_expn = max(spec.digit_expn, 1 + len(exp_str))  # 'e' + exp_str

    if spec.exp:
        return

    # aplette fp_digits.c E-format triggers:
    if exp_val < -6 or exp_val > 4 + n_digits or exp_val + 1 > pp:
        spec.exp = True
        return

    if exp_val <= 0:
        left_r = 1 + sign
        right_r = n_digits - 1 - exp_val
    else:
        left_r = exp_val + 1 + sign
        right_r = max(0, n_digits - 1 - exp_val)

    spec.left_ratn = max(spec.left_ratn, left_r)
    spec.right_ratn = max(spec.right_ratn, right_r)


def _render_element(x: float, pp: int, spec: _ColSpec, *, pad: bool) -> str:
    """Format one number according to `_ColSpec`."""
    if math.isnan(x):
        s = "NaN"
        return s.rjust(_spec_width(spec)) if pad else s
    if math.isinf(x):
        s = "`inf" if x < 0 else "inf"
        return s.rjust(_spec_width(spec)) if pad else s

    neg, digits_str, exp_val = _decompose_float(x, pp)
    sign_str = "`" if neg else ""

    if spec.exp:
        if x == 0.0:
            mant = "0"
            exp_part = "e0"
        else:
            if len(digits_str) == 1:
                mant = digits_str
            else:
                mant = digits_str[0] + "." + digits_str[1:]
            exp_part = f"e`{-exp_val}" if exp_val < 0 else f"e{exp_val}"
        raw = sign_str + mant + exp_part
        if not pad:
            return raw
        # Align left part (sign + leading digit), then pad right to total column width
        left_part = sign_str + mant[0]
        rest = mant[1:] + exp_part
        total_w = _spec_width(spec)
        padded_left = left_part.rjust(spec.left_expn)
        return (padded_left + rest).ljust(total_w)

    # Rational (fixed-point) format
    if x == 0.0:
        int_part = "0"
        frac_part = ""
    elif exp_val < 0:
        int_part = "0"
        frac_part = ("0" * (-exp_val - 1)) + digits_str
    elif exp_val + 1 >= len(digits_str):
        int_part = digits_str + ("0" * (exp_val + 1 - len(digits_str)))
        frac_part = ""
    else:
        int_part = digits_str[: exp_val + 1]
        frac_part = digits_str[exp_val + 1 :]

    left_str = sign_str + int_part
    if not pad:
        return f"{left_str}.{frac_part}" if frac_part else left_str

    padded_left = left_str.rjust(spec.left_ratn)
    if spec.right_ratn == 0:
        return padded_left
    if frac_part:
        right_str = "." + frac_part.ljust(spec.right_ratn)
    else:
        right_str = " " * (1 + spec.right_ratn)
    return padded_left + right_str


def _spec_width(spec: _ColSpec) -> int:
    if spec.exp:
        dot = 1 if spec.right_expn > 0 else 0
        return spec.left_expn + dot + spec.right_expn + spec.digit_expn
    dot = 1 if spec.right_ratn > 0 else 0
    return spec.left_ratn + dot + spec.right_ratn


def format_number(x: float | complex, pp: int = 9) -> str:
    """Format a single float64 or complex128 scalar with print precision `pp`."""
    if isinstance(x, (complex, np.complexfloating)):
        re = float(x.real)
        im = float(x.imag)
        if im == 0.0:
            return format_number(re, pp)
        return f"{format_number(re, pp)}J{format_number(im, pp)}"
    spec = _ColSpec()
    _update_col_spec(float(x), pp, spec)
    return _render_element(float(x), pp, spec, pad=False)


def _format_complex_rows(arr: np.ndarray, pp: int) -> List[str]:
    """Format a rank >= 2 complex128 array into column-aligned display rows."""
    if arr.size == 0:
        return []
    cols = arr.shape[-1]
    flat_rows = arr.reshape((-1, cols))
    raw_rows = [[format_number(val, pp) for val in row] for row in flat_rows.tolist()]
    widths = [max(len(r[c]) for r in raw_rows) for c in range(cols)]
    str_rows = [
        " ".join(s.rjust(w) for s, w in zip(r, widths))
        for r in raw_rows
    ]

    def _render(sub: np.ndarray, offset: int) -> Tuple[List[str], int]:
        if sub.ndim == 2:
            n_r = sub.shape[0]
            return str_rows[offset : offset + n_r], offset + n_r
        out_lines: List[str] = []
        for idx in range(sub.shape[0]):
            if idx > 0:
                out_lines.extend([""] * (sub.ndim - 2))
            block, offset = _render(sub[idx], offset)
            out_lines.extend(block)
        return out_lines, offset

    lines, _ = _render(arr, 0)
    return lines


def _format_num_rows(arr: np.ndarray, pp: int) -> List[str]:
    """Format a rank >= 2 numeric array into column-aligned display rows (including blank plane separators)."""
    if arr.size == 0:
        return []
    if np.iscomplexobj(arr):
        return _format_complex_rows(arr, pp)
    cols = arr.shape[-1]
    flat_rows = arr.reshape((-1, cols))
    specs = [_ColSpec() for _ in range(cols)]
    for row in flat_rows.tolist():
        for c, val in enumerate(row):
            _update_col_spec(float(val), pp, specs[c])

    str_rows = [
        " ".join(_render_element(float(val), pp, specs[c], pad=True) for c, val in enumerate(row))
        for row in flat_rows.tolist()
    ]

    def _render(sub: np.ndarray, offset: int) -> Tuple[List[str], int]:
        if sub.ndim == 2:
            n_r = sub.shape[0]
            return str_rows[offset : offset + n_r], offset + n_r
        out_lines: List[str] = []
        for idx in range(sub.shape[0]):
            if idx > 0:
                out_lines.extend([""] * (sub.ndim - 2))
            block, offset = _render(sub[idx], offset)
            out_lines.extend(block)
        return out_lines, offset

    lines, _ = _render(arr, 0)
    return lines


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


def _format_char_array(arr: np.ndarray, pw: int, *, plain: bool = False) -> str:
    if arr.size == 0:
        return ""
    if arr.ndim == 0:
        return str(arr.item())
    if arr.ndim == 1:
        text = "".join(arr.tolist())
        if plain or len(text) <= pw or "\n" in text:
            return text
        return "\n".join(text[i : i + pw] for i in range(0, len(text), pw))
    if arr.ndim == 2:
        return "\n".join("".join(row.tolist()) for row in arr)
    sep = "\n" * (arr.ndim - 1)
    return sep.join(_format_char_array(sub, pw, plain=plain) for sub in arr)


def format_value(
    val: AplValue, *, pp: int = 9, pw: int = 72, plain: bool = False
) -> str:
    """Format an AplValue into its display string (without trailing newline).

    When `plain=True`, numeric outputs use ASCII '-' instead of high-minus '`'
    and 1D vectors/strings are not line-wrapped at `pw`.
    """
    if val.is_char:
        return _format_char_array(val.arr, pw, plain=plain)
    arr = val.arr
    if arr.size == 0:
        return ""
    if arr.ndim == 0:
        out = format_number(arr.item(), pp)
    elif arr.ndim == 1:
        toks = [format_number(x, pp) for x in arr.tolist()]
        out = " ".join(toks) if plain else _wrap_tokens(toks, pw)
    else:
        out = "\n".join(_format_num_rows(arr, pp))
    return out.replace("`", "-") if plain else out


# ---------------------------------------------------------------------------
# Monadic Format (⍕ / J@N)
# ---------------------------------------------------------------------------


def apply_format_monadic(rhs: AplValue, env: Env) -> AplValue:
    """Monadic `⍕ a`: convert numeric array to character array; pass char arrays unchanged."""
    if rhs.is_char:
        return rhs

    arr = rhs.arr
    if arr.ndim == 0:
        text = format_number(arr.item(), env.pp)
        return AplValue.from_array_unchecked(np.array(list(text), dtype=CHAR_DTYPE))
    if arr.ndim == 1:
        if arr.size == 0:
            return AplValue.empty_char((0,))
        text = " ".join(format_number(x, env.pp) for x in arr.tolist())
        return AplValue.from_array_unchecked(np.array(list(text), dtype=CHAR_DTYPE))

    if arr.size == 0:
        return AplValue.empty_char((0, 0))

    lines = _format_num_rows(arr, env.pp)
    width = max((len(ln) for ln in lines), default=0)
    grid = np.array([list(ln.ljust(width)) for ln in lines], dtype=CHAR_DTYPE)
    return AplValue.from_array_unchecked(grid)


# ---------------------------------------------------------------------------
# Dyadic Format (w d ⍕ a / J@N)
# ---------------------------------------------------------------------------


def _format_real_raw(x: float, dec: int) -> str:
    """Format a single finite/non-finite real float with precision `dec` and no width padding."""
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "`inf" if x < 0 else "inf"

    if dec < 0:
        sig = -dec
        d_places = sig - 1
        if x == 0.0:
            neg = False
            body = f"{0.0:.{d_places}e}"
        else:
            neg = x < 0.0
            body = f"{abs(x):.{d_places}e}"
        mant_part, exp_part = body.split("e")
        exp_sign = exp_part[0]
        exp_digits = exp_part[1:].lstrip("0") or "0"
        apl_sign = "`" if neg else ""
        apl_exp_sign = "`" if exp_sign == "-" else ""
        return f"{apl_sign}{mant_part}e{apl_exp_sign}{exp_digits}"

    rounded = round(x, dec)
    if rounded == 0.0:
        neg = False
        ax = 0.0
    else:
        neg = rounded < 0.0
        ax = abs(rounded)
    return ("`" if neg else "") + f"{ax:.{dec}f}"


def _format_one_dfmt(x: float | complex, width: int, dec: int) -> str:
    """Format a single real or complex number for dyadic format (width, dec).

    For complex numbers with non-zero imaginary part, `dec` applies to both real
    and imaginary parts (`reJim`) and `width` is the total field width.
    """
    if isinstance(x, (complex, np.complexfloating)):
        re = float(x.real)
        im = float(x.imag)
        if im == 0.0:
            return _format_one_dfmt(re, width, dec)
        raw = f"{_format_real_raw(re, dec)}J{_format_real_raw(im, dec)}"
        if width == 0:
            return raw
        if len(raw) > width:
            return "*" * width
        return raw.rjust(width)

    x_f = float(x)
    if math.isnan(x_f):
        s = "NaN"
        return ("*" * width) if (width > 0 and len(s) > width) else s.rjust(width)
    if math.isinf(x_f):
        s = "`inf" if x_f < 0 else "inf"
        return ("*" * width) if (width > 0 and len(s) > width) else s.rjust(width)

    if dec < 0:
        # Scientific format matching aplette/source/format/fp2char_paded.c:
        # `sprintf(buf, "%+*.*e", width - 1, sig - 1, value)`, replace sign,
        # collapse leading exponent zeros, and right-pad trailing spaces to `width`.
        sig = -dec
        d_places = sig - 1
        fmt_w = max(0, width - 1) if width > 0 else 0
        raw = f"{x_f:+{fmt_w}.{d_places}e}"

        # Split leading spaces, sign, mantissa, 'e', exp_sign, exp_digits
        stripped = raw.lstrip(" ")
        lead_spaces = len(raw) - len(stripped)
        sign_ch = stripped[0]
        body = stripped[1:]
        mant_part, exp_part = body.split("e")
        exp_sign = exp_part[0]
        exp_digits = exp_part[1:].lstrip("0") or "0"

        apl_sign = "`" if (sign_ch == "-" and x_f != 0.0) else " "
        apl_exp_sign = "`" if exp_sign == "-" else ""
        collapsed = (" " * lead_spaces) + apl_sign + mant_part + "e" + apl_exp_sign + exp_digits

        if width == 0:
            return collapsed
        if len(collapsed) > width:
            return "*" * width
        return collapsed.ljust(width)
    else:
        # Fixed-point format with `dec` digits after decimal point
        raw = _format_real_raw(x_f, dec)
        if width == 0:
            return raw
        if len(raw) > width:
            return "*" * width
        return raw.rjust(width)


def apply_format_dyadic(lhs: AplValue, rhs: AplValue, env: Env) -> AplValue:
    """Dyadic `L ⍕ R` matching aplette/source/format/fp_dfmt.c (extended to complex)."""
    if not lhs.is_numeric or not rhs.is_numeric:
        raise AplDomainError("dyadic format requires numeric operands")
    if lhs.rank > 1:
        raise AplLengthError("dyadic format left argument must be a vector")

    spec_ints = lhs.as_int_vector(env.ct)
    ncol = rhs.shape[-1] if rhs.rank > 0 else 1

    if len(spec_ints) < 2 or (len(spec_ints) != 2 and len(spec_ints) != 2 * ncol):
        raise AplLengthError(
            f"dyadic format left length {len(spec_ints)} must be 2 or {2 * ncol}"
        )

    pairs: List[Tuple[int, int]] = []
    for c in range(ncol):
        if len(spec_ints) == 2:
            w, d = spec_ints[0], spec_ints[1]
        else:
            w, d = spec_ints[2 * c], spec_ints[2 * c + 1]
        if w < 0:
            raise AplDomainError("format field width must be non-negative")
        pairs.append((w, d))

    total_width = sum(w for w, _ in pairs)

    if rhs.rank <= 1:
        if rhs.size == 0:
            return AplValue.empty_char((total_width,))
        vals = [rhs.arr.item()] if rhs.rank == 0 else rhs.arr.tolist()
        pieces = [_format_one_dfmt(v, w, d) for v, (w, d) in zip(vals, pairs)]
        text = "".join(pieces)
        return AplValue.from_array_unchecked(np.array(list(text), dtype=CHAR_DTYPE))

    # Rank >= 2
    if rhs.size == 0:
        return AplValue.empty_char((0, total_width))

    flat_rows = rhs.arr.reshape((-1, ncol))
    formatted_rows = [
        "".join(_format_one_dfmt(v, w, d) for v, (w, d) in zip(row, pairs))
        for row in flat_rows.tolist()
    ]

    def _assemble(sub: np.ndarray, offset: int) -> Tuple[List[str], int]:
        if sub.ndim == 2:
            n_r = sub.shape[0]
            return formatted_rows[offset : offset + n_r], offset + n_r
        out_lines: List[str] = []
        for idx in range(sub.shape[0]):
            if idx > 0:
                out_lines.extend([" " * total_width] * (sub.ndim - 2))
            block, offset = _assemble(sub[idx], offset)
            out_lines.extend(block)
        return out_lines, offset

    lines, _ = _assemble(rhs.arr, 0)
    row_w = max((len(ln) for ln in lines), default=total_width)
    grid = np.array([list(ln.ljust(row_w)) for ln in lines], dtype=CHAR_DTYPE)
    return AplValue.from_array_unchecked(grid)
