"""Core APL array value container with strict immutability and dtype invariants.

Invariants enforced by AplValue:
1. Homogeneous dtype: strictly np.float64 (numeric) or dtype='<U1' (char).
   Never ragged, never object, never complex.
2. Immutability: the underlying ndarray ALWAYS has write=False.
   Slices/reshapes/transposes may share memory safely; indexed assignment
   performs copy-on-write and rebinds.
3. True rank preservation: 0-rank scalars (shape == ()) are distinct from
   1-element vectors (shape == (1,)). Empty arrays preserve dtype and full shape.
4. Ownership boundary:
   - Python -> APL copies writable incoming arrays and freezes the copy read-only.
   - APL -> Python (`to_python()`) returns a fresh writable ndarray copy.
   - Live inspection (`raw_array`) returns the read-only ndarray directly.
"""

from __future__ import annotations

from typing import Any, Sequence, Tuple

import numpy as np

from .errors import AplDomainError, AplLengthError, AplRankError
from .fuzz import DEFAULT_CT, fuzz_cmp, fuzz_eq_array, fuzz_to_int

CHAR_DTYPE = np.dtype("U1")
NUM_DTYPE = np.dtype(np.float64)


def _freeze(arr: np.ndarray) -> np.ndarray:
    """Return a read-only ndarray, copying if necessary so callers cannot mutate."""
    if arr.flags.writeable:
        arr = arr.copy()
    arr.setflags(write=False)
    return arr


class AplValue:
    """Immutable wrapper around a homogeneous read-only NumPy array."""

    __slots__ = ("_arr",)

    def __init__(self, arr: np.ndarray, *, _already_frozen: bool = False) -> None:
        if arr.dtype == NUM_DTYPE:
            pass
        elif arr.dtype == CHAR_DTYPE:
            pass
        else:
            raise AplDomainError(f"unsupported internal dtype {arr.dtype!r}")

        if _already_frozen:
            assert not arr.flags.writeable, "AplValue invariant violated: array is writable"
            self._arr = arr
        else:
            self._arr = _freeze(arr)

    # ------------------------------------------------------------------
    # Properties & metadata
    # ------------------------------------------------------------------

    @property
    def arr(self) -> np.ndarray:
        """Read-only internal ndarray (safe for inspection, e.g. v.A in )py)."""
        return self._arr

    @property
    def is_numeric(self) -> bool:
        return self._arr.dtype == NUM_DTYPE

    @property
    def is_char(self) -> bool:
        return self._arr.dtype == CHAR_DTYPE

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._arr.shape

    @property
    def rank(self) -> int:
        return self._arr.ndim

    @property
    def size(self) -> int:
        return int(self._arr.size)

    @property
    def is_scalar(self) -> bool:
        return self._arr.ndim == 0

    @property
    def is_empty(self) -> bool:
        return self._arr.size == 0

    @property
    def fill_element(self) -> float | str:
        return 0.0 if self.is_numeric else " "

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_array_unchecked(cls, arr: np.ndarray) -> AplValue:
        """Freeze a newly-created internal ndarray without an extra copy.

        Caller MUST guarantee `arr` has dtype float64 or U1 and holds no
        external mutable aliases.
        """
        arr.setflags(write=False)
        return cls(arr, _already_frozen=True)

    @classmethod
    def scalar_num(cls, value: float | int | bool) -> AplValue:
        val = float(value)
        if val == 0.0:
            val = 0.0  # avoid -0.0
        arr = np.array(val, dtype=NUM_DTYPE)
        return cls.from_array_unchecked(arr)

    @classmethod
    def scalar_char(cls, ch: str) -> AplValue:
        if not isinstance(ch, str) or len(ch) != 1:
            raise AplDomainError("expected single character")
        arr = np.array(ch, dtype=CHAR_DTYPE)
        return cls.from_array_unchecked(arr)

    @classmethod
    def from_str(cls, s: str) -> AplValue:
        """Create an APL character value from a Python str.

        In APL:
        - '' -> empty char vector, shape (0,)
        - 'a' (len 1) -> char scalar, shape ()
        - 'abc' (len > 1) -> char vector, shape (len(s),)
        """
        if len(s) == 1:
            return cls.scalar_char(s)
        arr = np.array(list(s), dtype=CHAR_DTYPE)
        return cls.from_array_unchecked(arr)

    @classmethod
    def vector_num(cls, values: Sequence[float | int | bool]) -> AplValue:
        arr = np.array(values, dtype=NUM_DTYPE).reshape((-1,))
        return cls.from_array_unchecked(arr)

    @classmethod
    def empty_num(cls, shape: Tuple[int, ...] = (0,)) -> AplValue:
        return cls._make_empty(shape, NUM_DTYPE)

    @classmethod
    def empty_char(cls, shape: Tuple[int, ...] = (0,)) -> AplValue:
        return cls._make_empty(shape, CHAR_DTYPE)

    @classmethod
    def _make_empty(cls, shape: Tuple[int, ...], dtype: np.dtype) -> AplValue:
        """Create a read-only zero-size ndarray of arbitrary shape without stride overflow."""
        try:
            arr = np.empty(shape, dtype=dtype)
        except MemoryError:
            # Broadcast a minimal zero-size seed array (0 bytes allocated)
            seed_shape = tuple(0 if d == 0 else 1 for d in shape)
            arr = np.broadcast_to(np.empty(seed_shape, dtype=dtype), shape)
            return cls(arr, _already_frozen=True)
        return cls.from_array_unchecked(arr)

    @classmethod
    def from_python(cls, obj: Any) -> AplValue:
        """Coerce a Python/NumPy object across the Python -> APL boundary.

        Always copies writable arrays and freezes the internal ndarray read-only.
        """
        if isinstance(obj, AplValue):
            return obj

        if isinstance(obj, str):
            return cls.from_str(obj)

        if isinstance(obj, (bool, np.bool_, int, np.integer, float, np.floating)):
            return cls.scalar_num(float(obj))

        if isinstance(obj, (complex, np.complexfloating)):
            raise AplDomainError("complex numbers are not supported")

        if isinstance(obj, np.ndarray):
            if np.issubdtype(obj.dtype, np.complexfloating):
                raise AplDomainError("complex arrays are not supported")
            if obj.dtype == np.object_:
                raise AplDomainError("object/mixed arrays are not supported")
            if np.issubdtype(obj.dtype, np.number) or obj.dtype == np.bool_:
                arr = np.array(obj, dtype=NUM_DTYPE, copy=True)
                return cls.from_array_unchecked(arr)
            if obj.dtype.kind == "U":
                if obj.dtype == CHAR_DTYPE:
                    arr = np.array(obj, dtype=CHAR_DTYPE, copy=True)
                    return cls.from_array_unchecked(arr)
                # Multi-char U<n> array only allowed if every element is length 1
                flat = obj.ravel()
                if all(len(str(x)) == 1 for x in flat):
                    arr = np.array([str(x) for x in flat], dtype=CHAR_DTYPE).reshape(obj.shape)
                    return cls.from_array_unchecked(arr)
                raise AplDomainError("character array elements must be single characters")
            raise AplDomainError(f"unsupported array dtype {obj.dtype!r}")

        if isinstance(obj, (list, tuple)):
            try:
                raw = np.asarray(obj)
            except Exception as exc:
                raise AplDomainError(f"cannot coerce sequence to APL array: {exc}") from exc
            return cls.from_python(raw)

        raise AplDomainError(f"cannot coerce {type(obj).__name__} to APL value")

    # ------------------------------------------------------------------
    # Export across APL -> Python boundary
    # ------------------------------------------------------------------

    def to_python(self) -> np.ndarray:
        """Return a fresh writable NumPy copy for Python callers."""
        out = self._arr.copy()
        out.setflags(write=True)
        return out

    # ------------------------------------------------------------------
    # Scalar / integer / boolean coercion helpers
    # ------------------------------------------------------------------

    def require_numeric(self) -> np.ndarray:
        if not self.is_numeric:
            raise AplDomainError("expected numeric array")
        return self._arr

    def require_char(self) -> np.ndarray:
        if not self.is_char:
            raise AplDomainError("expected character array")
        return self._arr

    def as_scalar_num(self) -> float:
        """Extract a single float from a scalar or 1-element array (APL scalar rule)."""
        self.require_numeric()
        if self.size != 1:
            raise AplLengthError("expected scalar or 1-element array")
        return float(self._arr.reshape(()))

    def as_int_scalar(self, ct: float = DEFAULT_CT) -> int:
        """Extract a single integer (rank 0 or 1-element vector) using fuzz."""
        self.require_numeric()
        if self.rank > 1:
            raise AplRankError("expected scalar or 1-element vector")
        if self.size != 1:
            raise AplLengthError("expected scalar or 1-element vector")
        return fuzz_to_int(float(self._arr.reshape(())), ct)

    def as_int_array(self, ct: float = DEFAULT_CT) -> np.ndarray:
        """Vectorized conversion to intp ndarray using fuzz tolerance."""
        arr = self.require_numeric()
        if arr.size == 0:
            return np.empty(arr.shape, dtype=np.intp)
        if not np.all(np.isfinite(arr)):
            raise AplDomainError("expected integer")
        rounded = np.rint(arr)
        if not np.all(fuzz_eq_array(arr, rounded, ct).astype(bool)):
            raise AplDomainError("expected integer")
        return rounded.astype(np.intp)

    def as_int_vector(self, ct: float = DEFAULT_CT) -> list[int]:
        """Extract a 1D list of integers (scalar allowed as length-1)."""
        self.require_numeric()
        if self.rank > 1:
            raise AplRankError("expected scalar or vector")
        return self.as_int_array(ct).ravel().tolist()

    def as_bool_array(self, ct: float = DEFAULT_CT) -> np.ndarray:
        """Vectorized validation that elements are 0 or 1 within fuzz tolerance."""
        arr = self.require_numeric()
        if arr.size == 0:
            return np.empty(arr.shape, dtype=bool)
        is_zero = fuzz_eq_array(arr, np.zeros((), dtype=NUM_DTYPE), ct).astype(bool)
        is_one = fuzz_eq_array(arr, np.ones((), dtype=NUM_DTYPE), ct).astype(bool)
        if not np.all(is_zero | is_one):
            raise AplDomainError("expected boolean (0 or 1)")
        return is_one

    def __repr__(self) -> str:
        kind = "num" if self.is_numeric else "char"
        return f"AplValue({kind}, shape={self.shape}, {self._arr!r})"
