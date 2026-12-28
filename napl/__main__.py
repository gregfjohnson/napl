# Copyright (C) 2026 Greg Johnson
# SPDX-License-Identifier: GPL-2.0-only

"""Allow running napl via `python3 -m napl`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
