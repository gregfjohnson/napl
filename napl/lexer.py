# Copyright (C) 2026 Greg Johnson
# SPDX-License-Identifier: GPL-2.0-only

"""Pure, context-free APL-touchtype lexer.

Design invariants:
- ZERO symbol-table lookups: every identifier is emitted as an untyped IDENT.
- Clean encoding boundary: touchtype ASCII normalizes to canonical APL symbols
  so a Unicode front-end normalizer can be added in Milestone 5 without touching
  the evaluator.
- Adjacent numeric literals collapse into a single VALUE(AplValue) token
  (scalar for 1 number, 1D vector for >=2 numbers).
- String literals preserve raw characters (handling '' and aplette backslash
  escapes) without touchtype symbol mangling.
- Balanced delimiter check for () and [].
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, FrozenSet, List, Optional, Tuple

from .errors import AplLengthError, AplSyntaxError
from .values import AplValue


class TokenKind(Enum):
    VALUE = "VALUE"          # Numeric scalar/vector or char scalar/vector AplValue
    IDENT = "IDENT"          # Untyped identifier name
    QUAD = "QUAD"            # Bare quad: L / ⎕
    QQUAD = "QQUAD"          # Quote-quad: '@L / ⍞
    QVAR = "QVAR"            # Named quad var: Lio, Lct, Lpp, Lpw, Lav, Lts, ...
    QFUNC = "QFUNC"          # Named quad func: Lfx, Lcr, Lnc, Lnl, Lex, ...
    OP = "OP"                # Primitive function (canonical unicode symbol)
    SLASH = "SLASH"          # /  (reduce / compress)
    SLASHBAR = "SLASHBAR"    # ⌿  (reduce / compress first axis)
    BSLASH = "BSLASH"        # \  (scan / expand)
    BSLASHBAR = "BSLASHBAR"  # ⍀  (scan / expand first axis)
    DOT = "DOT"              # .  (inner / outer product)
    JOT = "JOT"              # ∘  (outer product / bind / beside)
    COMMUTE = "COMMUTE"      # ⍨  (commute / selfie, from ~@:)
    RANK = "RANK"            # ⍤  (rank operator, from J@:)
    POWER = "POWER"          # ⍣  (power operator, from *@:)
    ASSIGN = "ASSIGN"        # ←  (from {)
    BRANCH = "BRANCH"        # →  (from ->)
    DEL = "DEL"              # ∇  (from G)
    DIAMOND = "DIAMOND"      # ⋄  (statement separator, from <@>)
    LPAR = "LPAR"            # (
    RPAR = "RPAR"            # )
    LBKT = "LBKT"            # [
    RBKT = "RBKT"            # ]
    LBRACE = "LBRACE"        # {  (dfn open, from {@{)
    RBRACE = "RBRACE"        # }  (dfn close, from }@} or })
    SEMI = "SEMI"            # ;
    COLON = "COLON"          # :
    SYSCMD = "SYSCMD"        # )command ...


@dataclass(frozen=True)
class Token:
    kind: TokenKind
    value: object
    pos: int  # 0-based column offset in input line


# ---------------------------------------------------------------------------
# Touchtype ASCII -> Canonical APL symbol tables (from aplette ascii_input.c)
# ---------------------------------------------------------------------------

# Order-independent @ overstrikes: key is (min(a, b), max(a, b))
OVERSTRIKE_TABLE: Dict[Tuple[str, str], Tuple[TokenKind, str]] = {
    ("-", "/"): (TokenKind.SLASHBAR, "⌿"),
    ("-", "\\"): (TokenKind.BSLASHBAR, "⍀"),
    ("'", "L"): (TokenKind.QQUAD, "⍞"),
    ("^", "~"): (TokenKind.OP, "⍲"),       # nand
    ("V", "~"): (TokenKind.OP, "⍱"),       # nor
    ("*", "O"): (TokenKind.OP, "⍟"),       # log
    ("-", "O"): (TokenKind.OP, "⊖"),       # rotate/reverse first axis
    ("O", "\\"): (TokenKind.OP, "⍉"),      # transpose
    ("B", "N"): (TokenKind.OP, "⌶"),       # I-beam
    ("%", "L"): (TokenKind.OP, "⌹"),       # domino
    ("A", "|"): (TokenKind.OP, "⍋"),       # grade up
    ("H", "|"): (TokenKind.OP, "⍋"),       # grade up (alt)
    ("V", "|"): (TokenKind.OP, "⍒"),       # grade down
    ("G", "|"): (TokenKind.OP, "⍒"),       # grade down (alt)
    ("O", "|"): (TokenKind.OP, "⌽"),       # rotate/reverse last axis
    ("<", "="): (TokenKind.OP, "≤"),       # less or equal
    ("=", ">"): (TokenKind.OP, "≥"),       # greater or equal
    ("/", "="): (TokenKind.OP, "≠"),       # not equal
    ("B", "J"): (TokenKind.OP, "⍎"),       # execute
    ("J", "N"): (TokenKind.OP, "⍕"),       # format
    ("C", "J"): (TokenKind.OP, "⍝"),       # comment (handled specially)
    # Modern touchtype overstrikes
    ("<", ">"): (TokenKind.DIAMOND, "⋄"),  # diamond statement separator
    ("{", "{"): (TokenKind.LBRACE, "{"),   # dfn open
    ("}", "}"): (TokenKind.RBRACE, "}"),   # dfn close
    (":", "~"): (TokenKind.COMMUTE, "⍨"),  # commute / selfie (~@:)
    (":", "J"): (TokenKind.RANK, "⍤"),     # rank operator (J@:)
    ("*", ":"): (TokenKind.POWER, "⍣"),    # power operator (*@:)
}

# Single-character touchtype ASCII + Unicode APL mappings
SINGLE_CHAR_TABLE: Dict[str, Tuple[TokenKind, str]] = {
    # Operators mapped from uppercase letters (matching aplette ascii_input.c)
    "R": (TokenKind.OP, "⍴"),
    "I": (TokenKind.OP, "⍳"),
    "J": (TokenKind.JOT, "∘"),
    "L": (TokenKind.QUAD, "⎕"),
    "V": (TokenKind.OP, "∨"),
    "X": (TokenKind.OP, "×"),
    "D": (TokenKind.OP, "⌊"),
    "S": (TokenKind.OP, "⌈"),
    "O": (TokenKind.OP, "○"),
    "N": (TokenKind.OP, "⊤"),
    "Y": (TokenKind.OP, "↑"),
    "U": (TokenKind.OP, "↓"),
    "E": (TokenKind.OP, "∈"),
    "B": (TokenKind.OP, "⊥"),
    "G": (TokenKind.DEL, "∇"),
    # Non-letter ASCII single-char symbols
    "{": (TokenKind.ASSIGN, "←"),
    "}": (TokenKind.RBRACE, "}"),
    "$": (TokenKind.OP, "≤"),
    "&": (TokenKind.OP, "≥"),
    "#": (TokenKind.OP, "≠"),
    "%": (TokenKind.OP, "÷"),
    "|": (TokenKind.OP, "|"),
    "+": (TokenKind.OP, "+"),
    "-": (TokenKind.OP, "-"),
    "*": (TokenKind.OP, "*"),
    "!": (TokenKind.OP, "!"),
    "~": (TokenKind.OP, "~"),
    "<": (TokenKind.OP, "<"),
    ">": (TokenKind.OP, ">"),
    "=": (TokenKind.OP, "="),
    "^": (TokenKind.OP, "∧"),
    ",": (TokenKind.OP, ","),
    "?": (TokenKind.OP, "?"),
    "/": (TokenKind.SLASH, "/"),
    "\\": (TokenKind.BSLASH, "\\"),
    ".": (TokenKind.DOT, "."),
    "(": (TokenKind.LPAR, "("),
    ")": (TokenKind.RPAR, ")"),
    "[": (TokenKind.LBKT, "["),
    "]": (TokenKind.RBKT, "]"),
    ";": (TokenKind.SEMI, ";"),
    ":": (TokenKind.COLON, ":"),
    # Unicode APL front-end (classic + modern flat-array primitives)
    "←": (TokenKind.ASSIGN, "←"),
    "→": (TokenKind.BRANCH, "→"),
    "∇": (TokenKind.DEL, "∇"),
    "⍞": (TokenKind.QQUAD, "⍞"),
    "∘": (TokenKind.JOT, "∘"),
    "⌿": (TokenKind.SLASHBAR, "⌿"),
    "⍀": (TokenKind.BSLASHBAR, "⍀"),
    "×": (TokenKind.OP, "×"),
    "÷": (TokenKind.OP, "÷"),
    "≤": (TokenKind.OP, "≤"),
    "≥": (TokenKind.OP, "≥"),
    "≠": (TokenKind.OP, "≠"),
    "∧": (TokenKind.OP, "∧"),
    "∨": (TokenKind.OP, "∨"),
    "⍲": (TokenKind.OP, "⍲"),
    "⍱": (TokenKind.OP, "⍱"),
    "⌊": (TokenKind.OP, "⌊"),
    "⌈": (TokenKind.OP, "⌈"),
    "⍟": (TokenKind.OP, "⍟"),
    "○": (TokenKind.OP, "○"),
    "⍴": (TokenKind.OP, "⍴"),
    "⍳": (TokenKind.OP, "⍳"),
    "↑": (TokenKind.OP, "↑"),
    "↓": (TokenKind.OP, "↓"),
    "∈": (TokenKind.OP, "∈"),
    "⌽": (TokenKind.OP, "⌽"),
    "⊖": (TokenKind.OP, "⊖"),
    "⍉": (TokenKind.OP, "⍉"),
    "⊥": (TokenKind.OP, "⊥"),
    "⊤": (TokenKind.OP, "⊤"),
    "⌹": (TokenKind.OP, "⌹"),
    "⍋": (TokenKind.OP, "⍋"),
    "⍒": (TokenKind.OP, "⍒"),
    "⍕": (TokenKind.OP, "⍕"),
    "⍎": (TokenKind.OP, "⍎"),
    "⌶": (TokenKind.OP, "⌶"),
    # Modern flat-array primitives & operators
    "≢": (TokenKind.OP, "≢"),
    "≡": (TokenKind.OP, "≡"),
    "⍸": (TokenKind.OP, "⍸"),
    "⍪": (TokenKind.OP, "⍪"),
    "∪": (TokenKind.OP, "∪"),
    "∩": (TokenKind.OP, "∩"),
    "⍷": (TokenKind.OP, "⍷"),
    "⊢": (TokenKind.OP, "⊢"),
    "⊣": (TokenKind.OP, "⊣"),
    "⋄": (TokenKind.DIAMOND, "⋄"),
    "⍨": (TokenKind.COMMUTE, "⍨"),
    "⍤": (TokenKind.RANK, "⍤"),
    "⍣": (TokenKind.POWER, "⍣"),
}

# Uppercase letters claimed by aplette touchtype operators (cannot appear in idents)
TOUCHTYPE_UPPER_OPS: FrozenSet[str] = frozenset(
    "BDEGHIJLNORSUVXY"
)

# Quad variables and quad functions from aplette/source/parser/table_quad.c
QUAD_VARS: FrozenSet[str] = frozenset({
    "lx", "av", "ai", "argv", "ts", "pp", "pw", "ct", "io",
})

QUAD_FUNCS: FrozenSet[str] = frozenset({
    "run", "fork", "wait", "exec", "cr", "fx", "exit", "pipe", "chdir",
    "open", "close", "read", "write", "creat", "seek", "kill", "rd", "rm",
    "dup", "ap", "nc", "sig", "float", "nl", "ex",
})

MAX_IDENT_LEN = 39  # NAMS - 1 in aplette/source/include/apl.h


def _is_ident_start(ch: str) -> bool:
    """True if ch can begin an APL identifier in touchtype / Unicode mode."""
    if "a" <= ch <= "z":
        return True
    if "A" <= ch <= "Z" and ch not in TOUCHTYPE_UPPER_OPS:
        return True
    if ch in ("⍺", "⍵"):
        return True
    return False


def _is_ident_cont(ch: str) -> bool:
    return _is_ident_start(ch) or ("0" <= ch <= "9") or ch == "_"


def _is_quad_alpha(ch: str) -> bool:
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z" and ch not in TOUCHTYPE_UPPER_OPS)


def _lookup_overstrike(a: str, b: str) -> Optional[Tuple[TokenKind, str]]:
    key = (a, b) if a <= b else (b, a)
    return OVERSTRIKE_TABLE.get(key)


def _scan_string(line: str, start: int) -> Tuple[AplValue, int]:
    """Scan a single-quoted APL string literal starting at index `start` (pointing at `'`)."""
    n = len(line)
    i = start + 1
    chars: List[str] = []

    while i < n:
        ch = line[i]
        if ch == "\\":
            i += 1
            if i >= n:
                raise AplSyntaxError("unterminated string literal")
            esc = line[i]
            if esc == "b":
                chars.append("\b")
                i += 1
            elif esc == "t":
                chars.append("\t")
                i += 1
            elif esc == "n":
                chars.append("\n")
                i += 1
            elif esc == "e":
                chars.append("\033")
                i += 1
            elif esc == "f":
                chars.append("\f")
                i += 1
            elif esc == "r":
                chars.append("\r")
                i += 1
            elif "0" <= esc <= "7":
                oct_digits = []
                while i < n and len(oct_digits) < 3 and "0" <= line[i] <= "7":
                    oct_digits.append(line[i])
                    i += 1
                chars.append(chr(int("".join(oct_digits), 8)))
            else:
                chars.append(esc)
                i += 1
            continue

        if ch == "'":
            i += 1
            if i < n and line[i] == "'":
                chars.append("'")
                i += 1
                continue
            return AplValue.from_str("".join(chars)), i

        chars.append(ch)
        i += 1

    raise AplSyntaxError("unterminated string literal")


def _starts_number(line: str, idx: int) -> bool:
    n = len(line)
    if idx >= n:
        return False
    ch = line[idx]
    return (
        ("0" <= ch <= "9")
        or ch in ("`", "¯")
        or (ch == "." and idx + 1 < n and "0" <= line[idx + 1] <= "9")
    )


def _scan_real_number(line: str, start: int) -> Tuple[float, int]:
    """Scan one real APL numeric literal (` or ¯ high-minus)."""
    n = len(line)
    i = start
    neg = False
    if i < n and line[i] in ("`", "¯"):
        neg = True
        i += 1

    int_start = i
    while i < n and "0" <= line[i] <= "9":
        i += 1
    has_int = i > int_start

    has_frac = False
    if i < n and line[i] == ".":
        i += 1
        frac_start = i
        while i < n and "0" <= line[i] <= "9":
            i += 1
        has_frac = i > frac_start
        if not has_int and not has_frac:
            raise AplSyntaxError("malformed numeric literal")

    if not has_int and not has_frac:
        raise AplSyntaxError("malformed numeric literal")

    mant_str = line[start + (1 if neg else 0) : i]

    exp_str = ""
    if i < n and line[i] in ("e", "E"):
        e_pos = i
        j = i + 1
        exp_neg = False
        if j < n and line[j] in ("`", "¯"):
            exp_neg = True
            j += 1
        exp_digits_start = j
        while j < n and "0" <= line[j] <= "9":
            j += 1
        if j > exp_digits_start:
            exp_str = ("e-" if exp_neg else "e") + line[exp_digits_start:j]
            i = j
        else:
            raise AplSyntaxError(f"malformed exponent at column {e_pos}")

    num_text = ("-" if neg else "") + mant_str + exp_str
    try:
        val = float(num_text)
    except ValueError as exc:
        raise AplSyntaxError(f"invalid number {num_text!r}") from exc
    if val == 0.0:
        val = 0.0
    return val, i


def _scan_number(line: str, start: int) -> Tuple[float | complex, int]:
    """Scan one real or complex APL numeric literal (`3J4`, `` `1J`2 ``, `0j1`).

    Does NOT collide with `J.` outer product because `J` is only parsed as a
    complex separator when immediately attached to a real part AND immediately
    followed by a numeric literal (never `.` followed by an operator).
    """
    re_val, i = _scan_real_number(line, start)
    n = len(line)
    if i < n and line[i] in ("J", "j") and _starts_number(line, i + 1):
        im_val, i = _scan_real_number(line, i + 1)
        if im_val != 0.0:
            return complex(re_val, im_val), i
        return re_val, i
    return re_val, i


def _check_balanced_delimiters(
    tokens: List[Token], *, arrow_assign: bool = True
) -> None:
    """Verify (), [], and dfn braces are properly nested and balanced."""
    stack: List[TokenKind] = []
    for tok in tokens:
        if tok.kind in (TokenKind.LPAR, TokenKind.LBKT, TokenKind.LBRACE):
            stack.append(tok.kind)
        elif tok.kind == TokenKind.RPAR:
            if not stack or stack[-1] != TokenKind.LPAR:
                raise AplSyntaxError(f"unmatched ')' at column {tok.pos}")
            stack.pop()
        elif tok.kind == TokenKind.RBKT:
            if not stack or stack[-1] != TokenKind.LBKT:
                raise AplSyntaxError(f"unmatched ']' at column {tok.pos}")
            stack.pop()
        elif tok.kind == TokenKind.RBRACE:
            if not stack or stack[-1] != TokenKind.LBRACE:
                raise AplSyntaxError(f"unmatched '}}' at column {tok.pos}")
            stack.pop()
    if stack:
        lbrace_str = "{" if arrow_assign else "{@{"
        opener = {
            TokenKind.LPAR: "(",
            TokenKind.LBKT: "[",
            TokenKind.LBRACE: lbrace_str,
        }[stack[-1]]
        raise AplSyntaxError(f"unclosed '{opener}'")


def tokenize(line: str, *, arrow_assign: bool = True) -> List[Token]:
    """Lex a single APL line into canonical tokens.

    Pure and context-free: performs zero symbol-table lookups.
    When `arrow_assign=True` (default, modern syntax), `<-` lexes as ASSIGN (`←`)
    and `{` lexes as LBRACE (dfn open). When `arrow_assign=False` (classic aplette
    touchtype), `{` lexes as ASSIGN (`←`) and `{@{` lexes as LBRACE.
    """
    # Strip trailing CR/LF
    line = line.rstrip("\r\n")
    n = len(line)
    i = 0

    # Skip leading spaces/tabs
    while i < n and line[i] in (" ", "\t"):
        i += 1
    if i >= n:
        return []

    # System command: line beginning with ')'
    if line[i] == ")":
        rest = line[i + 1 :].strip()
        if not rest:
            raise AplSyntaxError("empty system command")
        parts = rest.split(None, 1)
        cmd = parts[0]
        arg = parts[1] if len(parts) > 1 else ""
        return [Token(TokenKind.SYSCMD, (cmd, arg), i)]

    raw_tokens: List[Token] = []

    while i < n:
        ch = line[i]

        # Skip whitespace
        if ch in (" ", "\t"):
            i += 1
            continue

        # 1. Check for x@y overstrike FIRST (before quotes, identifiers, or single ops)
        #    Note: `'@L` starts with `'`, `A@|` starts with `A`, `J@C` starts with `J`.
        if i + 1 < n and line[i + 1] == "@":
            if i + 2 >= n:
                raise AplSyntaxError(f"incomplete overstrike at column {i}")
            a, b = line[i], line[i + 2]
            found = _lookup_overstrike(a, b)
            if found is None:
                raise AplSyntaxError(f"invalid overstrike '{a}@{b}' at column {i}")
            kind, sym = found
            if sym == "⍝":
                # Comment to end of line
                break
            raw_tokens.append(Token(kind, sym, i))
            i += 3
            continue

        # 1b. Unicode APL comment lamp `⍝` skips to end of line
        if ch == "⍝":
            break

        # 1c. Two-char arrow `->` for branch (`→`), and `<-` for assign (`←`) in modern mode
        if ch == "-" and i + 1 < n and line[i + 1] == ">":
            raw_tokens.append(Token(TokenKind.BRANCH, "→", i))
            i += 2
            continue
        if arrow_assign and ch == "<" and i + 1 < n and line[i + 1] == "-":
            raw_tokens.append(Token(TokenKind.ASSIGN, "←", i))
            i += 2
            continue

        # 2. String literal
        if ch == "'":
            val, next_i = _scan_string(line, i)
            raw_tokens.append(Token(TokenKind.VALUE, val, i))
            i = next_i
            continue

        # 3. Numeric literal: digit, high-minus (` or ¯), or decimal point + digit
        if _starts_number(line, i):
            num_start = i
            nums: List[float | complex] = []
            while True:
                val, i = _scan_number(line, i)
                nums.append(val)
                j = i
                while j < n and line[j] in (" ", "\t"):
                    j += 1
                if _starts_number(line, j):
                    i = j
                    continue
                break

            if len(nums) == 1:
                apl_val = AplValue.scalar_num(nums[0])
            else:
                apl_val = AplValue.vector_num(nums)
            raw_tokens.append(Token(TokenKind.VALUE, apl_val, num_start))
            continue

        # 4. Quad variable or quad function starting with 'L' or Unicode '⎕'
        if ch in ("L", "⎕"):
            q_start = i
            is_unicode_quad = ch == "⎕"
            i += 1
            suffix_start = i
            if is_unicode_quad:
                # Unicode ⎕ accepts standard uppercase/lowercase quad names (e.g. ⎕IO, ⎕CT)
                while i < n and (("a" <= line[i] <= "z") or ("A" <= line[i] <= "Z")):
                    i += 1
                suffix = line[suffix_start:i].lower()
            else:
                while i < n and _is_quad_alpha(line[i]):
                    i += 1
                suffix = line[suffix_start:i]
            if not suffix:
                raw_tokens.append(Token(TokenKind.QUAD, "⎕", q_start))
            elif suffix in QUAD_VARS:
                raw_tokens.append(Token(TokenKind.QVAR, suffix, q_start))
            elif suffix in QUAD_FUNCS:
                raw_tokens.append(Token(TokenKind.QFUNC, suffix, q_start))
            else:
                raise AplSyntaxError(f"unknown quad name '{ch}{suffix}' at column {q_start}")
            continue

        # 5. Identifier (untyped — zero symbol-table lookup!)
        if _is_ident_start(ch):
            id_start = i
            i += 1
            while i < n and _is_ident_cont(line[i]):
                # Stop if next char is actually the start of an overstrike (e.g., `aA@|`)
                if i + 1 < n and line[i + 1] == "@":
                    break
                i += 1
            name = line[id_start:i]
            if len(name) > MAX_IDENT_LEN:
                raise AplLengthError("name too long")
            raw_tokens.append(Token(TokenKind.IDENT, name, id_start))
            continue

        # 6. Single-character APL symbol
        if arrow_assign and ch == "{":
            raw_tokens.append(Token(TokenKind.LBRACE, "{", i))
            i += 1
            continue
        single = SINGLE_CHAR_TABLE.get(ch)
        if single is not None:
            kind, sym = single
            raw_tokens.append(Token(kind, sym, i))
            i += 1
            continue

        raise AplSyntaxError(f"unexpected character {ch!r} at column {i}")

    _check_balanced_delimiters(raw_tokens, arrow_assign=arrow_assign)
    return raw_tokens
