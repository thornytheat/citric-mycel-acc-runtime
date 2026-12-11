"""Package entry point for `python3 -m citric_mycel_acc`."""

from __future__ import annotations

import sys

from citric_mycel_acc.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
