# napl

[![CI](https://github.com/gregfjohnson/napl/actions/workflows/ci.yml/badge.svg)](https://github.com/gregfjohnson/napl/actions/workflows/ci.yml)

**Interactive flat-array APL on top of Python and NumPy.**

`napl` gives you the conciseness of APL for interactive matrix and array manipulation alongside the entire Python scientific ecosystem (`numpy`, `scipy`, `matplotlib`, `pandas`) in a single live session. Hop seamlessly between APL and Python via `)py`—or embed zero-global APL `Session` instances directly inside Python scripts.

## Highlights

- **Bidirectional Python ↔ APL interop:** Drop into Python at any time with `)py` (even inside a suspended APL call stack), read APL variables directly by name, write results back via `v.name = ...`, and return to APL with `exit()` or Ctrl-D.






- **Dual-mode input:** Accepts both **pure ASCII mapping** (zero special keyboard required—`2 3 R I 6`, `+/`, `{ W X W }`) and standard **Unicode APL** (`2 3 ⍴ ⍳6`, `+/`, `×⍨`, `⍤`, `⍣`, `∘`, `≢`), freely mixed in the same session.

- **Flat-array NumPy core:** Numeric arrays auto-promote seamlessly between `float64` and `complex128` (demoting back to `float64` when imaginary parts vanish); character arrays use `dtype='U1'`. Every internal `AplValue` is read-only (value semantics with copy-on-write indexed assignment).

- **Modern higher-order APL:**
  - Lexical **dfns** (`{ ... }` with `A`/`⍺`, `W`/`⍵`, `G`/`∇`, guards `cond : expr`, closures, and tail-call optimization) and diamond `<@>` / `⋄` statement chains.
  - **First-class operators:** Commute/selfie (`~@:` / `⍨`), Bind & Beside (`J` / `∘`), Rank (`J@:` / `⍤`), Power (`*@:` / `⍣`), general `f/` & `f\`, and N-wise windowed reduction (`2 +/ v`, `` `2 -/ v ``).
  - **Tacit trains:** 2-train atops (`- +/`), 3-train forks (`mean <- +/ % ≢`, constant left tines `1 + ⊢`), and right-grouped N-trains.
  - **Modern flat-array primitives:** `≢`, `≡`, `⍸`, `⍪`, `∪`, `∩`, dyadic `~`, `⍷`, `⊢`, `⊣`, numeric GCD (`∨`) / LCM (`∧`), and modified assignment (`+<-`, `,<-`, `v[i] +<- ...`).

- **Classic APL compatibility:** Explicit `Frame` + `ExprMachine` trampoline (no Python recursion limit on tradfns), live right-to-left evaluation supporting mid-line `⎕fx` valence changes, suspended state indicator (`)si`, `)sic`, `->line`), and safe JSON + `.npz` workspaces (`)save`, `)load`, `)copy`, no `pickle`).

## Installation

Requires Python 3.10+ and NumPy 1.21+.

```bash
pip install numpy-apl
```

This installs the `napl` CLI command and the `napl` Python package (`from napl import Session`).

From source (or local development with `pytest`):

```bash
pip install .
pip install -e ".[dev]"
```

## Quick Start

### Interactive REPL (`napl`)

```bash
napl                  # 1-origin mode (default APL)
napl --io 0           # 0-origin mode aligned with NumPy indexing
```

Inside the REPL, type `)help` for help topics, `)py` to enter Python, and `)off` to exit:

```text
      3 2 2 ⍴ ⍳ 12        ⍝ 3-dimensional array
 0  1
 2  3

 4  5
 6  7

 8  9
10 11

      i   ← ¯1 * .5       ⍝ fft matrix; convenience names
      pi  ← ○ 1
      n   ← 4
      fft ← * ((⍳ n) ∘.× ⍳ n) × 2 × pi × i ÷ n

      3 0 ⍕ 9 ○ fft       ⍝ real part of fft matrix ("%3.0f" format)
1  1  1  1
1  0 `1  0
1 `1  1 `1
1  0 `1  0

      m ← 3 3 ⍴ 2 1 0 1 3 1 0 1 2
      +/ ⍤ 1 m            ⍝ row sums via rank operator
3 5 3
      mean ← +/ ÷ ≢       ⍝ tacit fork train
      mean 10 20 30 40
25
      fac ← { ⍵ = 0 : 1 ⋄ ⍵ × ∇ ⍵ - 1 }
      fac 6
720
      )py
napl Python console — bare reads see APL symbols; write back via v.name = ... or v.push('name')
Locals: apl (Session), v (SymbolProxy), np (NumPy). Ctrl-D or exit() to return to APL.
>>> v.eig = np.linalg.eigvals(m)
>>> exit()
Returning to APL.
      eig
4 2 1
```

### Shell Pipelines & Scripts

```bash
seq 1 100 | napl --in nums -e "+/ stdin"                 # slurp numbers -> 5050
printf '1 2 3\n4 5 6\n' | napl --in nums -e "+-@/ stdin" # 2D column sums -> 5 7 9
printf 'foo\nhello\n' | napl --in text -e "R stdin"      # 2D char matrix -> 2 5
printf 'abc\nxyz\n' | napl --lines -e "O@| line"         # per-line filter -> cba / zyx
napl --plain -e "0 - I 5"                                # ASCII '-' & no wrapping -> -1 -2 -3 -4 -5
```

### Embedding in Python

Every `Session` is completely isolated (zero module-level mutable state):

```python
import numpy as np
from napl import Session

apl = Session(io=0)
apl.let(m=np.arange(1, 7).reshape(2, 3))

row_sums = apl("+/ J@: 1 m")          # array([6., 15.])
diffs    = apl("`2 -/ 1 3 6 10")      # array([2., 3., 4.])
root2    = apl("{ 0.5 X W + 2 % W } *@: = 1")  # 1.414213562373095

apl.eval("hyp <- { (+/ W * 2) * 0.5 }")
print(apl.v.hyp([3, 4]))              # 5.0
```

## ASCII mapping & Unicode Quick Reference

| ASCII mapping | Unicode | Meaning |
| :--- | :--- | :--- |
| `<-` | `←` | assign |
| `->` | `→` | branch / goto |
| `<@>` | `⋄` | diamond statement separator |
| `{ ... }` | `{ ... }` | dfn (`A`/`⍺` = left, `W`/`⍵` = right, `G`/`∇` = self) |
| `R` / `I` | `⍴` / `⍳` | shape & reshape / iota & index-of |
| `X` / `%` | `×` / `÷` | multiply / divide |
| `` `1 `` / `3J4` | `¯1` / `3J4` | high-minus negative / complex literal |
| `~@:` | `⍨` | commute / selfie / constant |
| `J.` / `J` | `∘.` / `∘` | outer product / bind & beside |
| `J@:` | `⍤` | rank / atop |
| `*@:` | `⍣` | power / fixed-point convergence |
| `O@\|` / `O@\` | `⌽` / `⍉` | reverse & rotate / transpose |
| `%@L` | `⌹` | matrix inverse / least-squares solve (domino) |
| `L` / `Lio` | `⎕` / `⎕io` | quad / index origin (see `)help quad`) |
| `J@C` | `⍝` | comment to end of line |

Run `)help font` in the REPL for the complete table (or `)help` for all help topics).

## Complete ASCII Font Table (`)help font`)

```text
    1 2.3 4e5 : numbers              || <@= or $ : less than or equal
`1 `2.3 `4e`5 : negative numbers     ||        = : equal
            + : add                  || >@= or & : greater than or equal
            - : subtract             ||        > : greater than
            X : multiply             || /@= or # : not equal
            % : divide               ||        L : quad (Lio Lct Lpp Lpw Lav)
            * : power                ||       -> : right arrow (branch)
          *@O : log                  ||      <@> : diamond (statement sep)
           <- : assign               ||  { ... } : dfn (A=left, W=right)
            I : index (iota)         ||      ~@: : commute / selfie
            R : dimension (rho)      ||      J@: : rank
            | : abs / residue        ||      *@: : power
            , : ravel / catenate     ||        V : or
            / : reduce / compress    ||        ^ : and
          -@/ : reduce on first axis ||        D : floor / minimum
            \ : scan / expand        ||        S : ceiling / maximum
          -@\ : scan on first axis   ||        O : circle (trig)
          O@| : rotate               ||        ! : factorial / binomial
          O@- : rotate on first axis ||        N : encode
          O@\ : transpose            ||        B : decode
          %@L : invert (domino)      ||        Y : take
           J. : outer product        ||        U : drop
            J : bind / beside        ||        E : member of
            . : inner product        ||        ? : roll / deal
   A@| or H@| : grade up             ||        ~ : not
   V@| or G@| : grade down           ||      ~@V : nor
          J@N : format               ||      ~@^ : nand
          B@J : execute              ||        G : del (function def)
            ' : quote (string)       ||      '@L : quote quad
            < : less than            ||      J@C : comment
```

## Running Tests

```bash
pytest -v
```

The test suite includes 100 unit tests covering the core VM, complex auto-promotion, modern primitives, dfns/closures, operators, tacit trains, and CLI pipelines, plus an oracle harness (`tests/test_qa_oracle.py`) that validates all 22 `aplette/qa` suites when the legacy repository `../aplette` from [aplette](https://github.com/gregfjohnson/aplette) is present.

## Documentation

- [NUMPY_TO_APL.md](https://github.com/gregfjohnson/napl/blob/main/NUMPY_TO_APL.md) — guide mapping common NumPy operations to `napl` (with `⎕io = 0`).
- [DESIGN.md](https://github.com/gregfjohnson/napl/blob/main/DESIGN.md) — architecture, loop invariants, Frame/ExprMachine trampoline, and ownership model.
- [ROADMAP.md](https://github.com/gregfjohnson/napl/blob/main/ROADMAP.md) — post-v1 roadmap and ergonomics notes.

## License & Lineage

`napl` is free software licensed under the **GNU General Public License v2.0** (see [LICENSE](https://github.com/gregfjohnson/napl/blob/main/LICENSE)).

`napl` is a clean-room Python + NumPy reimplementation inspired by and validated against [aplette](https://github.com/gregfjohnson/aplette).
