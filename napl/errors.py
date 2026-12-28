# Copyright (C) 2026 Greg Johnson
# SPDX-License-Identifier: GPL-2.0-only

"""APL error hierarchy matching aplette error classes."""

from __future__ import annotations


class AplError(Exception):
    """Base class for all APL runtime and syntax errors."""

    error_class: str = "Error"

    def __init__(self, detail: str = "") -> None:
        self.detail = detail
        super().__init__(self.format_message())

    def format_message(self) -> str:
        if self.detail:
            return f"{self.error_class}: {self.detail}."
        return f"{self.error_class}."


class AplAxisError(AplError):
    error_class = "Axis Error"


class AplDomainError(AplError):
    error_class = "Domain Error"


class AplImplicitError(AplError):
    error_class = "Implicit Error"


class AplIndexError(AplError):
    error_class = "Index Error"


class AplLengthError(AplError):
    error_class = "Length Error"


class AplLimitError(AplError):
    error_class = "Limit Error"


class AplRankError(AplError):
    error_class = "Rank Error"


class AplSyntaxError(AplError):
    error_class = "Syntax Error"


class AplValueError(AplError):
    error_class = "Value Error"


class AplInterruptError(AplError):
    error_class = "Interrupt"


class AplBotchError(AplError):
    error_class = "Botch Error"


class AplSecurityError(AplError):
    error_class = "Security Error"
