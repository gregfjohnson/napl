# Copyright (C) 2026 Greg Johnson
# SPDX-License-Identifier: GPL-2.0-only

"""napl: Python + NumPy reimplementation of aplette (openAPL)."""

__version__ = "0.1.0"

from .errors import (
    AplAxisError,
    AplBotchError,
    AplDomainError,
    AplError,
    AplImplicitError,
    AplIndexError,
    AplInterruptError,
    AplLengthError,
    AplLimitError,
    AplRankError,
    AplSecurityError,
    AplSyntaxError,
    AplValueError,
)
from .session import Session
from .values import AplValue

__all__ = [
    "__version__",
    "Session",
    "AplValue",
    "AplError",
    "AplAxisError",
    "AplBotchError",
    "AplDomainError",
    "AplImplicitError",
    "AplIndexError",
    "AplInterruptError",
    "AplLengthError",
    "AplLimitError",
    "AplRankError",
    "AplSecurityError",
    "AplSyntaxError",
    "AplValueError",
]
