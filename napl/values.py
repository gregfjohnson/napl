# Copyright (C) 2026 Greg Johnson
# SPDX-License-Identifier: GPL-2.0-only

"""Core APL array value container with strict immutability and dtype invariants.

Invariants enforced by AplValue:
1. Homogeneous dtype: strictly np.float64 (real numeric), np.complex128
   (auto-promoted complex numeric), or dtype='<U1' (char).
   Never ragged, never object.
2. Auto-promotion / auto-demotion:
   Real arrays remain np.float64 (zero penalty for real math & matplotlib/SciPy).
   Complex arrays use np.complex128 and demote back to np.float64 whenever all
   imaginary parts are exactly zero.
3. Immutability: the underlying ndarray ALWAYS has write=False.
4. True rank preservation: 0-rank scalars (shape == ()) are distinct from
   1-element vectors (shape == (1,)). Empty arrays preserve dtype and full shape.
5. Ownership boundary:
   - Python -> APL copies writable incoming arrays and freezes the copy read-only.
   - APL -> Python (`to_python()`) returns a fresh writable ndarray copy.
   - Live inspection (`arr`) returns the read-only ndarray directly.
"""

from __future__ import annotations

from typing import Any, Sequence, Tuple

import numpy as np

from .errors import AplDomainError, AplLengthError, AplRankError
from .fuzz import DEFAULT_CT, fuzz_eq_array, fuzz_to_int

CHAR_DTYPE = np.dtype("U1")
NUM_DTYPE = np.dtype(np.float64)
COMPLEX_DTYPE = np.dtype(np.complex128)


def _freeze(arr: np.ndarray) -> np.ndarray:
    """Return a read-only ndarray, copying if necessary so callers cannot mutate."""
    if arr.flags.writeable:
        arr = arr.copy()
    arr.setflags(write=False)
    return arr


def _clean_real_zero(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr
    return np.where(arr == 0.0, 0.0, arr)


def _demote_if_real(arr: np.ndarray) -> np.ndarray:
    """Demote complex128 ndarray to float64 if all imaginary parts are zero."""
    if arr.dtype != COMPLEX_DTYPE:
        return arr
    if arr.size == 0:
        return arr
    re = _clean_real_zero(arr.real)
    im = _clean_real_zero(arr.imag)
    if np.all(im == 0.0):
        return np.array(re, dtype=NUM_DTYPE, copy=True)
    return np.array(re + 1j * im, dtype=COMPLEX_DTYPE, copy=True)


class AplValue:
    """Immutable wrapper around a homogeneous read-only NumPy array."""

    __slots__ = ("_arr",)

    def __init__(self, arr: np.ndarray, *, _already_frozen: bool = False) -> None:
        if arr.dtype not in (NUM_DTYPE, COMPLEX_DTYPE, CHAR_DTYPE):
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
        return self._arr.dtype in (NUM_DTYPE, COMPLEX_DTYPE)

    @property
    def is_real(self) -> bool:
        return self._arr.dtype == NUM_DTYPE

    @property
    def is_complex(self) -> bool:
        return self._arr.dtype == COMPLEX_DTYPE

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
    def fill_element(self) -> float | complex | str:
        if self.is_char:
            return " "
        if self.is_complex:
            return 0.0 + 0.0j
        return 0.0

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_array_unchecked(cls, arr: np.ndarray) -> AplValue:
        """Freeze a newly-created internal ndarray without an extra copy.

        Caller MUST guarantee `arr` has dtype float64, complex128, or U1
        and holds no external mutable aliases.
        """
        arr.setflags(write=False)
        return cls(arr, _already_frozen=True)

    @classmethod
    def from_numeric_array(cls, arr: np.ndarray) -> AplValue:
        """Construct a numeric AplValue, auto-demoting complex128 -> float64 when real."""
        if arr.dtype == COMPLEX_DTYPE:
            arr = _demote_if_real(arr)
        elif arr.dtype != NUM_DTYPE:
            arr = np.array(arr, dtype=NUM_DTYPE, copy=True)
        else:
            arr = _clean_real_zero(arr)
            if not arr.flags.writeable:
                arr = arr.copy()
        return cls.from_array_unchecked(arr)

    @classmethod
    def scalar_num(cls, value: float | int | bool | complex) -> AplValue:
        if isinstance(value, (complex, np.complexfloating)):
            im = float(value.imag)
            re = float(value.real)
            if im != 0.0:
                re = 0.0 if re == 0.0 else re
                im = 0.0 if im == 0.0 else im
                return cls.from_array_unchecked(np.array(complex(re, im), dtype=COMPLEX_DTYPE))
            value = re
        val = float(value)
        if val == 0.0:
            val = 0.0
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
        if len(s) == 1:
            return cls.scalar_char(s)
        arr = np.array(list(s), dtype=CHAR_DTYPE)
        return cls.from_array_unchecked(arr)

    @classmethod
    def vector_num(cls, values: Sequence[float | int | bool | complex]) -> AplValue:
        has_complex = any(
            isinstance(v, (complex, np.complexfloating)) and float(v.imag) != 0.0
            for v in values
        )
        dtype = COMPLEX_DTYPE if has_complex else NUM_DTYPE
        arr = np.array(values, dtype=dtype).reshape((-1,))
        return cls.from_numeric_array(arr)

    @classmethod
    def empty_num(cls, shape: Tuple[int, ...] = (0,)) -> AplValue:
        return cls._make_empty(shape, NUM_DTYPE)

    @classmethod
    def empty_complex(cls, shape: Tuple[int, ...] = (0,)) -> AplValue:
        return cls._make_empty(shape, COMPLEX_DTYPE)

    @classmethod
    def empty_char(cls, shape: Tuple[int, ...] = (0,)) -> AplValue:
        return cls._make_empty(shape, CHAR_DTYPE)

    @classmethod
    def _make_empty(cls, shape: Tuple[int, ...], dtype: np.dtype) -> AplValue:
        """Create a read-only zero-size ndarray of arbitrary shape without stride overflow."""
        try:
            arr = np.empty(shape, dtype=dtype)
        except MemoryError:
            seed_shape = tuple(0 if d == 0 else 1 for d in shape)
            arr = np.broadcast_to(np.empty(seed_shape, dtype=dtype), shape)
            return cls(arr, _already_frozen=True)
        return cls.from_array_unchecked(arr)

    @classmethod
    def from_python(cls, obj: Any) -> AplValue:
        """Coerce a Python/NumPy object across the Python -> APL boundary.

        Always copies writable arrays and freezes the internal ndarray read-only.
        Accepts real numeric, complex numeric (auto-demoting if all real), and single-char U1/str.
        """
        if isinstance(obj, AplValue):
            return obj

        if isinstance(obj, str):
            return cls.from_str(obj)

        if isinstance(obj, (bool, np.bool_, int, np.integer, float, np.floating)):
            return cls.scalar_num(float(obj))

        if isinstance(obj, (complex, np.complexfloating)):
            return cls.scalar_num(complex(obj))

        if isinstance(obj, np.ndarray):
            if obj.dtype == np.object_:
                raise AplDomainError("object/mixed arrays are not supported")
            if np.issubdtype(obj.dtype, np.complexfloating):
                arr = np.array(obj, dtype=COMPLEX_DTYPE, copy=True)
                return cls.from_numeric_array(arr)
            if np.issubdtype(obj.dtype, np.number) or obj.dtype == np.bool_:
                arr = np.array(obj, dtype=NUM_DTYPE, copy=True)
                return cls.from_array_unchecked(_clean_real_zero(arr))
            if obj.dtype.kind == "U":
                if obj.dtype == CHAR_DTYPE:
                    arr = np.array(obj, dtype=CHAR_DTYPE, copy=True)
                    return cls.from_array_unchecked(arr)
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
    # Coercion helpers
    # ------------------------------------------------------------------

    def require_numeric(self) -> np.ndarray:
        if not self.is_numeric:
            raise AplDomainError("expected numeric array")
        return self._arr

    def require_real(self, ct: float = DEFAULT_CT) -> np.ndarray:
        """Return float64 ndarray, raising DomainError if any imaginary part is non-zero."""
        if not self.is_numeric:
            raise AplDomainError("expected numeric array")
        if self.is_real:
            return self._arr
        re = self._arr.real
        im = self._arr.imag
        if self._arr.size > 0:
            if ct == 0.0:
                if np.any(im != 0.0):
                    raise AplDomainError("expected real number")
            else:
                tol = np.abs(re) * ct
                if np.any(np.abs(im) > tol):
                    raise AplDomainError("expected real number")
        return np.array(re, dtype=NUM_DTYPE)

    def require_char(self) -> np.ndarray:
        if not self.is_char:
            raise AplDomainError("expected character array")
        return self._arr

    def as_scalar_num(self, ct: float = DEFAULT_CT) -> float:
        """Extract a single real float from a scalar or 1-element array."""
        arr = self.require_real(ct)
        if self.size != 1:
            raise AplLengthError("expected scalar or 1-element array")
        return float(arr.reshape(()))

    def as_int_scalar(self, ct: float = DEFAULT_CT) -> int:
        arr = self.require_real(ct)
        if self.rank > 1:
            raise AplRankError("expected scalar or 1-element vector")
        if self.size != 1:
            raise AplLengthError("expected scalar or 1-element vector")
        return fuzz_to_int(float(arr.reshape(())), ct)

    def as_int_array(self, ct: float = DEFAULT_CT) -> np.ndarray:
        """Vectorized conversion to intp ndarray using fuzz tolerance."""
        arr = self.require_real(ct)
        if arr.size == 0:
            return np.empty(arr.shape, dtype=np.intp)
        if not np.all(np.isfinite(arr)):
            raise AplDomainError("expected integer")
        rounded = np.rint(arr)
        if not np.all(fuzz_eq_array(arr, rounded, ct).astype(bool)):
            raise AplDomainError("expected integer")
        return rounded.astype(np.intp)

    def as_int_vector(self, ct: float = DEFAULT_CT) -> list[int]:
        self.require_real(ct)
        if self.rank > 1:
            raise AplRankError("expected scalar or vector")
        return self.as_int_array(ct).ravel().tolist()

    def as_bool_array(self, ct: float = DEFAULT_CT) -> np.ndarray:
        """Vectorized validation that elements are 0 or 1 within fuzz tolerance."""
        arr = self.require_real(ct)
        if arr.size == 0:
            return np.empty(arr.shape, dtype=bool)
        is_zero = fuzz_eq_array(arr, np.zeros((), dtype=NUM_DTYPE), ct).astype(bool)
        is_one = fuzz_eq_array(arr, np.ones((), dtype=NUM_DTYPE), ct).astype(bool)
        if not np.all(is_zero | is_one):
            raise AplDomainError("expected boolean (0 or 1)")
        return is_one

    def __repr__(self) -> str:
        kind = "char" if self.is_char else ("complex" if self.is_complex else "num")
        return f"AplValue({kind}, shape={self.shape}, {self._arr!r})"
