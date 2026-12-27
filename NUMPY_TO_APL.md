# APL for NumPy Users

This guide maps common NumPy array operations to `pynapl`. 
Included are notes on some semantic differences that commonly trip up NumPy users.

All APL examples below assume **0-origin indexing (`Lio = 0`)** so that indices and axes align directly with NumPy:

```bash
pynapl --io 0
```

```python
from pynapl import Session
apl = Session(io=0)
```

*(By default, the `pynapl` CLI starts in classic 1-origin mode `Lio = 1`; you can switch mid-session with `Lio { 0` or `⎕IO ← 0`.)*

Examples show **touchtype ASCII** first and **Unicode APL** in parentheses when they differ. Both work interchangeably in `pynapl`.

---

## 1. Five Mental-Model Differences

Before looking at individual operations, five rules differ fundamentally from Python/NumPy:

1. **No operator precedence—strict right-to-left evaluation.**
   Every function takes everything to its right as its right argument, and only the value immediately to its left as its left argument:
   - `2 X 3 + 4` is `2 * (3 + 4) = 14`, not `10`.
   - `(I 3) J.= I 3` needs parentheses around `I 3`; without them, `I 3 J.= I 3` parses as `I (3 J.= (I 3))`.

2. **Negative numbers use a high-minus prefix (`` ` `` / `¯`), not unary `-`.**
   - `` 1 `2 3 `` is the vector `[1, -2, 3]`.
   - `1 - 2 3` subtracts `[2, 3]` from `1`, yielding `[-1, -2]`.

3. **Value semantics (no views or aliasing).**
   NumPy slices (`b = a[0]`) share memory with `a`. In `pynapl`, arrays are immutable values (copy-on-write on indexed assignment): after `b { a` and `b[0] { 99`, `a` is unchanged.

4. **Flat, homogeneous arrays with limited dtypes.**
   Every `pynapl` array is `float64` (auto-promoting to `complex128` when needed) or single-character `U1`. There are no `int8`/`float32`/`bool`/structured dtypes and no ragged/nested arrays. Booleans are `0.0` and `1.0`.

5. **Comparison tolerance (`Lct` / `⎕CT`).**
   Floating-point equality (`=`, `≠`, `<`, `≤`, `>`, `≥`, `D`, `S`, `I`) uses a relative tolerance (`Lct`, default `1e-13`) rather than exact IEEE-754 bit equality. Set `Lct { 0` for exact comparisons.

---

## 2. Creation and Reshaping

| Task | NumPy | `pynapl` (`Lio = 0`) | Notes |
| :--- | :--- | :--- | :--- |
| Range `0..n-1` | `np.arange(n)` | `I n` (`⍳n`) | 1D vector |
| Zeros / constant | `np.zeros((2, 3))` / `np.full((2, 3), 7)` | `2 3 R 0` / `2 3 R 7` (`⍴`) | `R` repeats any right arg cyclically |
| Cyclic fill | `np.resize([1, 2], (2, 3, 4))` | `2 3 4 R 1 2` | Unlike `arr.resize()`, `np.resize` repeats rather than zero-padding |
| Identity matrix | `np.eye(3)` | `(I 3) J.= I 3` (`(⍳3) ∘.= ⍳3`) | NumPy's `np.eye` is more direct |
| Shape / leading length | `a.shape` / `len(a)` | `R a` (`⍴a`) / `≢ a` | `R` returns a vector; `≢` returns a scalar |
| Flatten | `a.ravel()` | `, a` | Always returns a 1D vector |
| Reshape | `a.reshape(3, 2)` | `3 2 R a` | NumPy errors on size mismatch; APL silently truncates or cycles |

---

## 3. Indexing, Slicing, and Masking

Assume `m` has shape `(2, 3)` (`m { 2 3 R I 6`) and `v` is `` `2 `1 0 3 5 ``.

| Task | NumPy | `pynapl` (`Lio = 0`) | Notes |
| :--- | :--- | :--- | :--- |
| Element | `m[1, 2]` | `m[1; 2]` | Semicolons separate axes |
| Row / column | `m[1, :]` / `m[:, 2]` | `m[1;]` / `m[; 2]` | Omitted axis selects all indices |
| First / last `k` | `v[:3]` / `v[-3:]` | `3 Y v` / `` `3 Y v `` (`↑`) | Negative takes from the end |
| Drop first / last `k` | `v[2:]` / `v[:-2]` | `2 U v` / `` `2 U v `` (`↓`) | Negative drops from the end |
| Boolean filter | `v[v > 0]` | `(v > 0) / v` | `/` replicates each element by its count (`0` or `1`) |
| Indices of truthy | `np.nonzero(v > 0)[0]` | `⍸ v > 0` | Returns 1D indices for 1D masks |
| Strided slice | `v[1:5:2]` | `v[1 + 2 X I 2]` | NumPy's `start:stop:step` slicing is cleaner |
| Conditional select | `np.where(c, x, y)` | `(c X x) + (~c) X y` | NumPy's `np.where` is clearer and avoids multiplying `NaN`/`Inf` |
| Clip to `[0, 10]` | `np.clip(v, 0, 10)` | `0 S 10 D v` (`0 ⌈ 10 ⌊ v`) | `S` = max, `D` = min |

---

## 4. Concatenation, Stacking, and Padding

Assume `a` has shape `(2, 3, 4)`.

| Task | NumPy | `pynapl` (`Lio = 0`) | Notes |
| :--- | :--- | :--- | :--- |
| Append along last axis | `np.concatenate([x, y], axis=-1)` | `x , y` | Scalar right arg broadcasts automatically |
| Stack along first axis | `np.concatenate([x, y], axis=0)` | `x ⍪ y` or `x ,[0] y` | `⍪` also promotes 1D vectors to 2D rows |
| Concat along axis `k` | `np.concatenate([x, y], axis=k)` | `x ,[k] y` | `k` is 0-based when `Lio = 0` |
| Append scalar `3` on axis 1 | `np.insert(a, a.shape[1], 3, axis=1)` or `np.concatenate([a, np.full((2, 1, 4), 3)], axis=1)` | `a ,[1] 3` | Result shape `(2, 4, 4)`; NumPy's `concatenate` does not broadcast scalars |
| Right-pad with zeros to length 5 | `np.pad([1, 2, 3], (0, 2))` | `5 Y 1 2 3` (`5 ↑ 1 2 3`) | Take past length pads with `0` (numeric) or `' '` (char) |

---

## 5. Rearranging and Transposing

| Task | NumPy | `pynapl` (`Lio = 0`) | Notes |
| :--- | :--- | :--- | :--- |
| Reverse last / first axis | `m[:, ::-1]` / `m[::-1, :]` | `O@\| m` (`⌽m`) / `O@- m` (`⊖m`) | Axis spec `O@\|[k]` works on any axis |
| Circular shift | `np.roll(v, -2)` | `2 O@\| v` (`2 ⌽ v`) | **Opposite sign:** positive rotates left in APL, right in `np.roll` |
| 2D transpose | `m.T` | `O@\ m` (`⍉m`) | Monadic `⍉` reverses all axes |
| General axis permute | `np.transpose(t, (2, 0, 1))` | `1 2 0 O@\ t` (`1 2 0 ⍉ t`) | **Inverse convention:** APL's left arg maps `old_axis -> new_axis`; NumPy maps `new_axis -> old_axis` |
| Main diagonal of 2D `M` | `np.diag(M)` | `0 0 O@\ M` (`0 0 ⍉ M`) | Mapping two axes to the same target extracts the diagonal |

---

## 6. Reductions, Scans, and Windowed Operations

| Task | NumPy | `pynapl` (`Lio = 0`) | Notes |
| :--- | :--- | :--- | :--- |
| Sum along last axis | `m.sum(axis=-1)` | `+/ m` | Works for any dyadic function `f/` |
| Sum along first axis | `m.sum(axis=0)` | `+-@/ m` (`+⌿m`) or `+/[0] m` | First-axis reduce |
| Product / max / min | `m.prod(-1)` / `m.max(-1)` / `m.min(-1)` | `X/ m` / `S/ m` / `D/ m` | Same `/` operator |
| All / any | `np.all(b)` / `np.any(b)` | `^/ b` (`∧/b`) / `V/ b` (`∨/b`) | |
| Cumulative sum | `np.cumsum(v)` | `+\ v` | Scan `f\` generalizes to any `f` (`X\`, `S\`, `D\`, ...) |
| Pairwise differences | `np.diff(v)` | `` `2 -/ v `` | Negative window reverses each 2-element pair (`b - a`) |
| 2-element moving sums | `v[:-1] + v[1:]` | `2 +/ v` | Generalizes to any window width `n` and function `f` |
| Mean of a vector | `np.mean(v)` | `(+/ % ≢) v` | 3-train fork `(f g h) x` = `(f x) g (h x)` |
| Apply along `k`-cells | `np.apply_along_axis(...)` | `f J@: k a` (`f ⍤ k a`) | Rank operator; e.g. `+/ J@: 1 m` sums each row |

---

## 7. Linear Algebra, Inner/Outer Products, and Searching

| Task | NumPy | `pynapl` (`Lio = 0`) | Notes |
| :--- | :--- | :--- | :--- |
| Matrix multiply | `A @ B` | `A +.X B` (`A +.× B`) | `f.g` generalizes to any pair of functions (e.g. `S.+`, `V.^`) |
| Outer product | `np.outer(u, v)` | `u J.X v` (`u ∘.× v`) | `J.f` works for any `f` (`J.+`, `J.=`, `J.<`, ...) |
| Solve `Ax = b` / lstsq | `np.linalg.solve(A, b)` | `b %@L A` (`b ⌹ A`) | **Argument order:** `b` is on the left, `A` on the right |
| Matrix inverse | `np.linalg.inv(A)` | `%@L A` (`⌹A`) | |
| `argsort` / `sort` | `np.argsort(u)` / `np.sort(u)` | `A@\| u` (`⍋u`) / `u[A@\| u]` | Descending grade is `V@\| u` (`⍒u`) |
| `argmax` / `argmin` | `np.argmax(u)` / `np.argmin(u)` | `u I S/ u` / `u I D/ u` | Dyadic `I` finds first index of match (1D) |
| Membership | `np.isin(a, b)` | `a E b` (`a ∊ b`) | Returns `0`/`1` array matching `shape(a)` |
| Unique | `np.unique(u)` | `∪ u` | `np.unique` sorts; APL `∪` preserves first-seen order |
| Intersect / union / diff | `np.intersect1d` / `union1d` / `setdiff1d` | `a ∩ b` / `a ∪ b` / `a ~ b` | APL preserves input order rather than sorting |
| Interval index | `np.searchsorted(bins, x, side="right") - 1` | `bins ⍸ x` | With `Lio = 0`, returns `-1` for values below `bins[0]` |

---

## 8. Where Each Tool Fits Best

Neither notation wins everywhere—the point of `pynapl` is having both in one session:

- **APL tends to be cleaner for:**
  - Composing reductions, scans, inner/outer products, and windowed operations (`+/`, `+\`, `+.X`, `J.=`, `2 +/`) without hunting for specialized function names.
  - Structural operations with automatic scalar broadcasting (`a ,[1] 3`, `5 Y v`, `2 3 4 R 1 2`).
  - Interactive right-to-left pipelines without assigning throwaway temporary variables.

- **NumPy / Python tends to be cleaner for:**
  - Strided and negative slicing (`a[1:10:2]`, `a[..., -1]`) and explicit multi-axis broadcasting (`a[:, None] + b[None, :]`).
  - Controlling memory layout, in-place mutation, zero-copy views, and specific dtypes (`int32`, `float32`, `bool`, structured arrays).
  - Anything beyond core array primitives: eigendecompositions, SVD, FFTs, random distributions, I/O, plotting (`scipy`, `pandas`, `matplotlib`).

In the `pynapl` REPL, you can mix both freely—reshape and transform in APL, hop into `)py` for `np.linalg.svd` or plotting, and continue in APL.

In python, APL variables are available in a variable `v`.  If a matrix named `mat` is
created inside APL, it can be referenced as `v.mat` in python.

For convenience, reading of APL variables can sometimes omit the `v.`

In this example, `mat` could be used to read that APL
variable.  The `v.` prefix is needed to write objects, for references to APL variables
inside python functions, and in case of name collisions.  (Because of these caveats, it is advisable double-check that you got what you expected
if you omit the `v.` suffix.)

```text
      a { 2 3 4 R 1 2
      b { a ,[1] 3
      )py
>>> b.shape
(2, 4, 4)
>>> v.s = np.linalg.svd(b[0], compute_uv=False)
>>> exit()
Returning to APL.
      s
```
