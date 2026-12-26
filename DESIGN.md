# `pynapl` Design Document

`pynapl` is a Python + NumPy reimplementation of [`aplette`](file:///home/greg/git.d/aplette) (the slimmed-down openAPL interpreter in C, ~16.2k hand-written LOC excluding generated `y.tab.c`), designed to serve both as:

1. An **embeddable Python/NumPy array-expression engine** (`Session(io=0)`) with seamless two-way interop (`apl(...)`, `apl.repl()`, `)py`).
2. An **`aplette`-compatible APL CLI/REPL** (`Session(io=1)`), validated against `aplette/qa/`.

Target runtime verified on this machine: **Python 3.10.12**, **NumPy 1.21.5**.

---

## 1. Agreed Scope & Decisions

| Area | Decision (v1) | Extension Path |
| :--- | :--- | :--- |
| **Input encoding** | APL-touchtype ASCII only (`R` = rho, `I` = iota, `O` = trig, `@` overstrikes, `` ` `` negative prefix). | Character-normalizer boundary in lexer maps input into canonical internal tokens; Unicode APL input plugs in as a second front-end normalizer. |
| **Evaluator** | Pure, context-free lexer + **live right-to-left evaluator** (no static AST valence commitment). | Handles true mid-line valence changes (`Qfx` redefining `NF`/`MF`/`DF` on the same line). |
| **Scoping** | Classic `aplette` dynamic scoping for `del` tradfns only. Do **not** mix lexical and dynamic scoping on the same stack. | Lexical closures (Python-side `apl.fn(...)` or future dfns `{...}`) live as distinct callable objects outside the dynamic shadow stack. |
| **Python ↔ APL interop** | Symmetric **atomic opaque callables** `(0\|1\|2 args) -> value \| None`. Plus `)py` (`code.InteractiveConsole`) dropping into Python from top-level or suspended `si`. | Can add `)break` / `)step` debugging or `Qpy` later on top of the same hooks. |
| **Workspaces** | Python-native format (JSON metadata + NumPy `.npz` arrays, no `pickle`). | Binary `aplette` `.ws` reader out of scope for v1. |
| **POSIX quad functions** | Deferred (`Qfork`, `Qpipe`, `Qexec`, `Qopen`, `Qread`, `Qwrite`, `Qkill`, `Qwait`, `Qsig`, ...). | Pluggable `QUAD_FUNCS` dispatch table so adding them later requires zero evaluator changes. |
| **QA parity** | Semantic/numeric comparison against `aplette/qa/*.inp` & `.ref` (not strict byte-for-byte `diff` on C whitespace/rounding quirks). | Optional strict mode for `format.inp` / `printing.inp` if desired later. |

---

## 2. Architecture & Package Layout

```
pynapl/
├── pyproject.toml
├── DESIGN.md
├── pynapl/
│   ├── __init__.py       # exports Session, AplValue, AplError
│   ├── values.py         # AplValue (read-only ndarray), coercion, fill/shape helpers
│   ├── fuzz.py           # Qct comparison tolerance matching aplette/source/utility/fuzz.c
│   ├── env.py            # SymbolTable, Frame stack, TradFunc, PyFunc, quad vars/dispatch
│   ├── lexer.py          # pure touchtype -> canonical token stream + delimiter check
│   ├── evaluator.py      # live right-to-left evaluator
│   ├── primitives/
│   │   ├── __init__.py
│   │   ├── scalar.py     # monadic/dyadic scalar + trig (incl. mixed = / ≠ rule)
│   │   ├── operators.py  # reduce, scan, inner product, outer product, axis specs
│   │   ├── mixed.py      # iota, rho, membership, index-of, grade, base/rep, deal, domino
│   │   ├── struct.py     # catenate/laminate, take, drop, reverse/rotate, transpose
│   │   └── format.py     # monadic/dyadic format, printing, Qpp/Qpw wrapping
│   ├── userfunc.py       # del defs, prolog/epilog, labels, -> branches, si/sic, Qfx/Qcr
│   ├── syscmd.py         # )vars )fns )clear )erase )digits )width )font )save )load )py )off
│   ├── session.py        # zero-global Session(io=1|0), Python API, REPL,CLI entry
│   └── cli.py            # aplette-compatible command-line runner (io=1)
└── tests/
    ├── test_qa_oracle.py # runs aplette/qa/*.inp against aplette/qa/*.ref
    └── test_*.py         # unit tests for invariants (mid-line Qfx, fuzz, frames, interop)
```

**Core separation:** Zero module-level mutable state. Every `Session` owns its own `SymbolTable`, `Frame` stack, quad variables, and I/O streams. You can run an `io=1` `aplette`-compatible session and an `io=0` NumPy-helper session side-by-side in the same Python process.

---

## 3. Data Model & Value Semantics (`values.py`)

### Representation
- **Numeric arrays:** Strictly `np.float64` (matching `aplette`'s `typedef double data` in `source/include/apl.h`). Booleans are `0.0` / `1.0`.
- **Character arrays:** Strictly `dtype='U1'` (locked in for clean Python ↔ APL interop and Unicode compatibility, isolated behind `AplValue`). `Qav` holds `chr(0..255)` as `'U1'`, matching `aplette` on ASCII `0..127` (including `32 U 127 Y Lav` in `qa/quad_vars.sh`) and preserving `ord()` ordering.
- **Scalars vs. vectors:** True 0-rank arrays (`shape == ()`) are distinct from 1-element vectors (`shape == (1,)`).
- **Empty arrays:** Preserve type (`float64` fill `0.0`, char fill `' '`) and full shape (e.g., `(0,)`, `(2, 0)`).

### Invariants
1. **No mixed types:** Every `AplValue` is homogeneous (all numeric or all char), never ragged, never `object`/`complex`.
2. **Immutability / value semantics:** Every `ndarray` stored inside an `AplValue` has `arr.setflags(write=False)`.
   - Slicing/reshaping/transposing may safely share memory without aliasing bugs.
   - Indexed assignment (`A[i;j] <- v`) constructs a new array (copy-on-write) and rebinds `A`.
   - Accidental in-place mutation fails loudly at runtime.
3. **Python ↔ APL ownership boundary:**
   - **Python → APL:** Copy incoming writable NumPy arrays (coercing `int`/`bool`/`float32` → `float64`) and freeze the internal copy read-only.
   - **APL → Python:** Return a fresh **writable** copy from `apl(...)`, `apl.get(...)`, and `apl.call(...)`. Live inspection via `v.A` in `)py` returns the read-only array directly (so Python cannot silently mutate APL state).

---

## 4. Lexing & Live Right-to-Left Evaluation (`lexer.py`, `evaluator.py`)

### Why this replaces `aplette`'s `yacc` parser
In `aplette`, `getnam.c` resolves each identifier's valence (`nfun`/`mfun`/`dfun`/`nam`) during left-to-right lexing *before* executing the line. If a line calls `Qfx` on its right-hand side to redefine `f` from niladic to monadic to dyadic on the *same* line, a pre-parsed line commits to the stale valence.

Two facts from `aplette/source/parser/apl.y` make a direct live right-to-left evaluator simple and exact:
1. Adjacent-element vectors (`1 2 3`) are **numeric literals only** — no general variable strands.
2. Operators (`/`, `\`, `/bar`, `\bar`, `.`, `o.`) apply to **primitive scalars only**, not user-defined functions.

### Stage 1 — Pure, Context-Free Lexer
- Translates APL-touchtype (`@` overstrikes, `` ` `` negative prefix, comments, strings) into canonical internal tokens (decoupled from input encoding).
- Collapses adjacent numeric literals into `VEC(AplValue)` tokens.
- Emits every identifier as an **untyped** `IDENT(name)` — **zero symbol-table lookups**.
- Checks balanced delimiters (`()`, `[]`), quotes, and strips comments / trailing `EOL` / leading `label:` marker.

### Stage 2 — Live Right-to-Left Evaluator
Walks token slice `[lo .. hi)` from right to left with cursor `i` and a compact reduction state (pending `val: AplValue | None`, plus syntactic handling for `e1`, derived primitive functions, and `<-`).

**Core Loop Invariant:**
> At the start of each step with cursor `i`, every token in `[i .. hi)` has been completely evaluated, including all side effects (`Qfx`, `Qex`, assignments, and user function calls). Therefore, when inspecting `tok[i - 1] = IDENT(name)`, querying the live symbol table observes the exact runtime valence (`LV` / `NF` / `MF` / `DF`) required by APL's right-to-left semantics.

Key evaluation rules:
- `IDENT` resolved as **monadic** (`MF`): immediately apply `f(val)` and replace `val`.
- `IDENT` resolved as **dyadic** (`DF`): require an `e1` immediately to its left, evaluate `e1` to `lhs`, apply `f(lhs, val)`, replace `val`.
- `IDENT` resolved as **niladic** (`NF`) or **variable** (`LV`): valid only when no `val` is pending (or as `e1` left of a dyadic fn / `<-`).
- **Parentheses `( ... )` and brackets `[ ... ]`:** recurse on the balanced interior slice; for `[i;j]`, evaluate `;`-separated slots right-to-left.
- **Indexed assignment `A[i;j] <- expr`:** evaluate `expr` first, then `j`, then `i`, then look up and rebind `A` (copy-on-write).
- **Primitive operators:** self-contained chunks (`+/[k]`, `+.×`, `o.=`) consume optional `[axis]` before applying.
- **Mixed scalar rule** (`aplette/source/execute/ex_dscal.c`): `=` and `≠` are the only dyadic scalar ops that allow mixing char and numeric (comparing unequal); all other mixed ops raise `DomainError`.

---

## 5. Scoping, State Indicator (`si`), and Frame Invariants (`env.py`, `userfunc.py`)

Represent user-defined function calls with an **explicit `Frame` stack** instead of Python recursion:
- Each `Frame` stores: `func`, `funlc` (line cursor), `line_tokens`, `expr_state`, `suspended` flag, and `saved_bindings: dict[str, SymEntry | _MISSING]`.
- **Prolog / Epilog Shadowing Invariant:**
  > Entering a `TradFunc` saves the prior global binding (or `_MISSING`) of every parameter, localized variable, return variable, and label in `frame.saved_bindings` before installing locals. Exiting the frame — via normal return, `->0`, `->line` out of bounds, or `)sic` — restores every entry of `saved_bindings` in exact LIFO order.
- **Dynamic scoping:** A single live symbol table means callees naturally see callers' shadowed locals (matching `aplette`).
- **Branching (`->`):** Empty vector = no-op; integer `<= 0` or `>= len(lines)` = exit frame; otherwise jump to that line number.
- **Suspended state (`si`):** An error inside a tradfn freezes the frame on the stack with its shadowed locals live until the user inspects it, resumes with `->line`, drops it with `->`, or clears all with `)sic`.
- **No recursion limit:** Explicit frame stepping avoids Python's call-stack limit on deeply recursive APL code.

---

## 6. Fuzz (`Qct`) & NumPy Edge Cases (`fuzz.py`, `primitives/`)

Defaults matching `aplette/source/include/apl.h`:
- `Qio = 1` (CLI default; `Session(io=0)` recommended for NumPy interop so `a ,[3] b` matches `np.concatenate((a, b), axis=3)`)
- `Qct = 1e-13`
- `Qpp = 9`
- `Qpw = 72`

`fuzz.py` matches `aplette/source/utility/fuzz.c`:
- `tol = Qct * max(|a|, |b|)`
- Equal iff `a + tol >= b` and `b + tol >= a` (watch overflow when `|a|, |b|` are near `MAXDOUBLE`).
- Used consistently by `=`, `≠`, `<`, `≤`, `>`, `≥`, floor/ceiling, residue, membership (`∈`), index-of (`⍳`), and grade (`⍋`/`⍒`).

Other NumPy mismatches to handle explicitly:
- **Grade up/down (`⍋`, `⍒`):** must be **stable** (`np.argsort(..., kind="mergesort")`).
- **Residue (`m | x`):** `0 | x == x`; otherwise matches NumPy/Python `%` sign convention (follows `m`).
- **Division / power:** check `aplette` behavior for `0 ÷ 0` (`1.0` in classic APL) and `0 * 0` (`1.0`).
- **Matrix divide (`⌹`):** `np.linalg.solve` for square nonsingular, `np.linalg.lstsq` for overdetermined systems.
- **Reduction identity elements** on empty arrays (`+/I0 == 0`, `×/I0 == 1`, etc.).

---

## 7. Python ↔ APL Interop (`session.py`, `syscmd.py`)

### Opaque Call Contract
1. **Python → APL tradfn** (`apl.call("fn", x, y)` or `v.fn(x, y)`):
   - Coerces args to immutable `AplValue`s.
   - Runs from current frame depth `d` until returning to depth `d`.
   - **Error isolation invariant:** On error during a Python boundary call, unwind frames back to depth `d` restoring all `saved_bindings` before raising `AplError` (with an optional debug flag to leave suspended on `si` instead).
   - Returns a fresh writable `ndarray` (or `None`).
2. **APL → Python function** (`apl.register("name", fn, valence=1)`):
   - Stored as `PyFunc(fn, valence=0|1|2)` in the symbol table; dispatches identically to primitives/tradfns.
   - Never touches the tradfn `Frame` stack or `saved_bindings`.
   - Receives read-only NumPy arrays; return value is coerced/frozen into `AplValue` (or `None`).
   - Python exceptions are caught and raised as `AplError` at the APL call site without corrupting `si`.

### `)py` Interactive Console (`code.InteractiveConsole`)
Available at top-level **and** from inside a suspended `si` frame (`Ctrl-D` returns to the exact APL prompt):
- `apl` — live `Session` handle (`apl.eval(...)`, `apl.si`, `apl.frames` including `saved_bindings`, `apl.Qio`, `apl.Qct`, `apl.Qpp`, `apl.Qpw`).
- `v` — live symbol proxy (`v.A` / `v['A']` reads read-only array or callable wrapper for functions; `v.A = arr` validates dtype, freezes read-only, and writes to live symbol table). Avoids shadowing Python builtins (`min`, `max`, `sum`, `list`, `id`, ...).
- `np` — NumPy module.
- **Nested error isolation:** `apl.eval(...)` inside `)py` reports errors to Python without mutating the outer suspended `si` stack.

### Python-First Usage Example
```python
import pynapl
apl = pynapl.Session(io=0)

z = apl("a ,[3] b", a=array1, b=array2)

apl.let(a=array1, b=array2)
apl.repl()        # concise APL work; Ctrl-D returns to Python
c = apl.get("c")  # fresh writable ndarray
```

---

## 8. Testing Strategy (`tests/`)

Reuse all 23 test suites in `/home/greg/git.d/aplette/qa/` without rewriting them via a three-tier Python oracle harness:
1. **Tier 1 — Semantic/numeric comparison (default):** Strip trailing whitespace / undo `Qpw` wraps, parse APL numbers (`` ` `` → `-`, `` e` `` → `e-`), compare arrays element-wise with `np.isclose` (tight tolerance, treating `` `0 `` and `0` as equal), compare non-numeric text lines after trimming.
2. **Tier 2 — Normalized error comparison:** Match error class (`Syntax Error`, `Domain Error`, `Rank Error`, `Length Error`, `Value Error`, `Index Error`, ...) without coupling to exact caret position or wording.
3. **Tier 3 — Optional strict line diff:** Available for `format.inp` / `printing.inp` where exact alignment matters.

Additional focused `pytest` unit tests cover invariants `qa/` doesn't test directly:
- Mid-line `Qfx` valence transitions (`NF → MF → DF`).
- Value-semantics / immutability (no aliasing after `B <- A` and `A[i] <- x`, and no in-place mutation from `)py`).
- Empty-array dtype and fill preservation (`0.0` vs `' '`).
- `Qct` fuzz boundaries & stability of `⍋`/`⍒`.
- `Frame` / `saved_bindings` restoration on normal return, `->0`, `)sic`, and Python-boundary error unwind.
- Symmetric Python ↔ APL opaque calls (`apl.call`, `apl.register`, `Qio=0` axis parity).

---

## 9. Phased Milestones

1. **Milestone 1 — Vertical Slice & Harness:**
   `pyproject.toml`, `values.py`, `fuzz.py`, `env.py`, `lexer.py`, minimal `evaluator.py`, basic printer, `Session`, and `test_qa_oracle.py` skeleton.
2. **Milestone 2 — Core Primitives & Operators:**
   Scalar monadic/dyadic + trig, reduce/scan/inner/outer product, mixed & structural ops, indexing & indexed assignment, encode/decode, format/printing.
   Validate against `qa/scalar_*`, `trig`, `mixed_*`, `struct_*`, `encode`, `format`, `printing`, `errors`.
3. **Milestone 3 — User-Defined Functions & `si`:**
   `del` definitions, prolog/epilog shadowing, labels, `->` branches, `si`/`sic`, `Qfx`/`Qcr`.
   Validate against all `qa/userfunc_*.inp` and `qa/quad_fx.inp`, plus mid-line `Qfx` tests.
4. **Milestone 4 — Quad Vars, System Commands & Interop:**
   `Qio`, `Qct`, `Qpp`, `Qpw`, `Qav`, `Qts`, `Qargv`, `Qlx`, `)vars`, `)fns`, `)clear`, `)erase`, `)digits`, `)width`, `)font`, `)save`/`)load` (JSON + `.npz`), `)py` console, `apl.register` / `apl.call` / `apl.repl`.
   Validate against `qa/quad_vars.sh` and Python interop tests.
5. **Milestone 5 (Future / Optional):**
   Unicode APL input normalizer, POSIX quad functions (`Qfork`, `Qpipe`, `Qexec`, ...), lexical dfns (`{...}`), `)break` / `)step` debugger. See [`ROADMAP.md`](ROADMAP.md) for the full post-v1 public-release and SCALE talk game plan.

---

## 10. Reference Pointers in `aplette`

- Grammar & operator tables: [`source/parser/apl.y`](file:///home/greg/git.d/aplette/source/parser/apl.y), [`table_oper.c`](file:///home/greg/git.d/aplette/source/parser/table_oper.c), [`table_quad.c`](file:///home/greg/git.d/aplette/source/parser/table_quad.c), [`table_comm.c`](file:///home/greg/git.d/aplette/source/parser/table_comm.c), [`font_map.c`](file:///home/greg/git.d/aplette/source/parser/font_map.c)
- Lexer & runtime compile: [`source/parser/yylex.c`](file:///home/greg/git.d/aplette/source/parser/yylex.c), [`getnam.c`](file:///home/greg/git.d/aplette/source/parser/getnam.c), [`compile_new.c`](file:///home/greg/git.d/aplette/source/parser/compile_new.c)
- Execution & scoping: [`source/execute/ex_dscal.c`](file:///home/greg/git.d/aplette/source/execute/ex_dscal.c), [`source/userfunc/ex_fun.c`](file:///home/greg/git.d/aplette/source/userfunc/ex_fun.c), [`funcomp.c`](file:///home/greg/git.d/aplette/source/userfunc/funcomp.c), [`ex_br.c`](file:///home/greg/git.d/aplette/source/userfunc/ex_br.c)
- Fuzz & defaults: [`source/utility/fuzz.c`](file:///home/greg/git.d/aplette/source/utility/fuzz.c), [`source/include/apl.h`](file:///home/greg/git.d/aplette/source/include/apl.h)
- Test oracle: [`qa/Makefile`](file:///home/greg/git.d/aplette/qa/Makefile)
