# `napl` Post-v1 Roadmap (Public Release & SCALE)

With Milestones 1–4 from [DESIGN.md](https://github.com/gregfjohnson/napl/blob/main/DESIGN.md) complete (53 unit tests + 22/22 `aplette/qa` suites passing), this document captures the game plan for hardening `napl` into a robust, feature-rich, GPL-2.0 open-source release suitable for GitHub, PyPI, and conference talks/papers (e.g., SCALE).

---

## 1. User-Facing Ergonomics (Smooth First 5 Minutes)

- [ ] **Unicode APL input normalizer (alongside touchtype ASCII):**
  Plug a second front-end normalizer into the lexer boundary ([`napl/lexer.py`](https://github.com/gregfjohnson/napl/blob/main/napl/lexer.py)) so both APL-touchtype ASCII (`+/ 2 3 R I 6`) and standard Unicode APL (`+/ 2 3 ⍴ ⍳6`) work seamlessly—even in the same session.
- [ ] **Interactive function listing & editing:**
  - `)list fn` — pretty-print numbered lines of a defined `TradFunc`.
  - `)edit fn` — write `Lcr` to a temp file, open `$EDITOR`, and re-define via `Lfx` on save.
- [ ] **Caret error diagnostics:**
  Echo the offending source line with a `^` caret under `tok.pos` (already tracked in `Token.pos`) for interactive syntax and runtime errors.
- [ ] **One-shot Python escape:**
  Support `)py <expr/stmt>` (e.g., `)py plt.imshow(m); plt.show()`) for single-line Python execution without entering/exiting the sub-REPL.
- [ ] **Debugger hooks (`)break`, `)step`):**
  Build on top of the explicit `Frame` + `ExprMachine` trampoline in [`napl/evaluator.py`](https://github.com/gregfjohnson/napl/blob/main/napl/evaluator.py) so stepping and breakpoints integrate directly with `si` and `)py`.

---

## 2. Modern Flat-Array APL Language Extensions

`aplette` comes from the classic APL\360 / APL\11 era. To attract modern APL users (Dyalog, GNU APL, BQN, J) while preserving `napl`'s zero-copy NumPy architecture, prioritize modern **flat-array** APL features and leading-axis theory:

### Architectural Position: Stay Flat-Array (No General APL2 Nested Arrays)
- **Why flat:** Every `AplValue` maps 1-to-1 to a contiguous, homogeneous NumPy `ndarray` (`float64` or `U1`). General nested/boxed arrays (`⊂`, `⊃`, `¨`, arbitrary stranding) would require `dtype=object` or boxing wrappers, sacrificing NumPy contiguity and complicating every primitive.
- **Python handles heterogeneity:** Whenever ragged collections, lists of strings, dicts, or DataFrames are genuinely needed, Python is immediately available via `)py`.
- **Leading-axis theory** (`≢`, `⍪`, `⍤`, `⍸`) delivers most of modern APL's expressive power while remaining 100% flat and NumPy-native (aligned with modern flat-array languages like Futhark and Co-dfns).
- *(Complex numbers `1J2` remain a deferred optional consideration; keeping numeric arrays strictly `float64` preserves `aplette` parity and avoids real-domain surprises.)*

### Priority Modern Additions
- [ ] **Dfns (`{...}`) and Diamond (`⋄`):**
  Inline lexical functions (`⍺`, `⍵`, `∇` self-recursion, guards `cond : expr`) stored as distinct lexical callables outside the dynamic `TradFunc` shadow stack per [DESIGN.md](https://github.com/gregfjohnson/napl/blob/main/DESIGN.md), plus `⋄` multi-statement separator.
- [ ] **Tacit programming (trains):**
  Forks `(f g h) ⍵ ≡ (f ⍵) g (h ⍵)` and atops `(f g) ⍵ ≡ f (g ⍵)`, e.g. `mean ← +/ ÷ ≢`.
- [ ] **Modern combinators & operators:**
  - Commute / selfie (`⍨`): `×⍨ 5` → `25`, `2 ÷⍨ 10` → `5`, `+.×⍨ m`.
  - Bind / beside (`∘`): partial application (`2∘×`) and composition (`f∘g`).
  - Rank (`⍤`): apply `f` to `k`-cells (`f⍤1`, `f⍤2`), mapping naturally to NumPy axes.
  - Power (`⍣`): fixed iteration `(f ⍣ n) x` and fixed-point convergence `(f ⍣ =) x`.
  - General reduction (`f/` over dfns/user functions) and N-wise windowed reduction (`2 +/ v`, `2 -/ v`).
- [ ] **High-frequency modern primitives:**
  - Tally (`≢`, leading-axis length / not-match) and Match (`≡`, scalar structural equality).
  - Right/Left tacks (`⊢`, `⊣`), e.g. `⊢ a ← 1+2` to assign and print.
  - Where (`⍸` monadic = `np.nonzero`) and Interval Index (`⍸` dyadic = `np.searchsorted`).
  - Table / Catenate First (`⍪` monadic 2D reshape; dyadic row-stacking without `,[1]`).
  - Set & search ops: Unique (monadic `∪`), Union (`∪`), Intersection (`∩`), Without (dyadic `~`), Find (`⍷`).
  - Modified assignment (`+←`, `×←`, `,←`, ...).
  - Numeric GCD (`∨`) and LCM (`∧`) on non-booleans.

---

## 3. Ecosystem Integration & Performance

- [ ] **Jupyter / IPython magic (`%apl` / `%%apl`):**
  Lightweight optional extension (`napl[jupyter]`) sharing the notebook's live NumPy namespace for exploratory data science workflows.
- [ ] **Pandas / SciPy convenience adapters:**
  Smooth helpers at the Python boundary (e.g., extracting numeric/string arrays from `pandas.DataFrame` / `Series` cleanly without breaking `AplValue` homogeneity invariants).
- [ ] **Vectorize remaining Python-loop primitives:**
  Replace elementwise Python loops in `_dyadic_power`, `_dyadic_residue`, `_dyadic_circular`, `apply_iota_dyadic`, and `apply_membership` with vectorized NumPy fast paths for strong performance on 100k–1M+ element arrays.
- [ ] **Python & NumPy compatibility matrix:**
  GitHub Actions CI running `pytest` across Python 3.10–3.13 and NumPy 1.21 through NumPy 2.x.

---

## 4. Hardening & Correctness Testing

- [ ] **Comprehensive `Lio=0` parity test sweep:**
  `aplette/qa/` primarily exercises `Lio=1`. Add a dedicated `Lio=0` suite covering every index-sensitive primitive (indexing, indexed assignment, `⍳`, `⍋`/`⍒`, `,` / `,[k]`, `⌽`/`⊖`, `⍉`, `/[k]`, `\[k]`, `?`) to guarantee exact NumPy axis alignment.
- [ ] **Property-based & edge-case tests:**
  Randomized round-trip invariants (reshape/ravel, encode/decode, domino residual checks, transpose involutions, JSON+`.npz` `)save`/`)load`) plus systematic `NaN`/`Inf` and empty high-rank array audits across every primitive.
- [ ] **Deferred POSIX quad functions (optional):**
  Register selected POSIX quads (`Lrun`, `Lopen`, `Lread`, `Lwrite`, ...) via the pluggable `env.quad_funcs` table if needed for standalone CLI scripting.

---

## 5. Open-Source Release & GPL-2.0 Packaging

- [ ] **`LICENSE` (GNU GPL v2.0):**
  Add full GPL-2.0 license text and clear lineage/attribution note (clean-room Python + NumPy reimplementation inspired by and validated against `aplette` / openAPL, also GPL-2.0).
- [ ] **`README.md`:**
  - 30-second terminal recording (`asciinema` / GIF) demonstrating APL array manipulation → `)py` → `scipy`/`matplotlib` → back to APL.
  - Side-by-side "NumPy vs. `napl`" cheat sheet highlighting `Session(io=0)` axis parity.
  - Install instructions (`pip install napl`) and touchtype + Unicode reference table.
- [ ] **Packaging & distribution:**
  Complete `pyproject.toml` metadata (license, author, repository URLs, classifiers, optional `[jupyter]` / `[dev]` extras) and verify wheel/sdist builds for PyPI.

---

## 6. Conference Paper / SCALE Talk Storyboard

1. **Motivation:** NumPy is the numerical backbone of Python, yet exploratory multi-dimensional array manipulation is verbose. Pairing APL notation with the full Python scientific stack gives the best of both worlds.
2. **Systems & PL highlights inside `napl`:**
   - **Live right-to-left evaluation** with a concise loop invariant handling classic APL mid-line `⎕FX` valence transitions without a static parser.
   - **Explicit `Frame` + `ExprMachine` trampoline** eliminating Python's call-stack recursion limit while enabling live `)py` inspection and repair *inside* a suspended APL call stack.
   - **Ownership & immutability invariants** (`write=False` internal arrays + copy-on-write + live `v` proxy with read-through bare reads and explicit `v.push()`) preserving APL value semantics across the Python boundary.
3. **Live demo arc:**
   - Exploratory matrix / regression / image work in APL (`--io 0`).
   - Hop into `)py` for `scipy` / `matplotlib` visualization on the exact live arrays.
   - Trigger an error inside a nested APL function, drop into `)py` from the suspended `si` frame, inspect `apl.si` / `apl.frames` / shadowed locals, fix the value, exit `)py`, and resume APL to completion.
