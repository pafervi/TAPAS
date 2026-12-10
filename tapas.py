#!/usr/bin/env python3
"""TAPAS command line: `python tapas.py --help` (same as `python -m tapas` or the `tapas` command).

Thin launcher; the interface lives in tapas/cli.py.
"""

import sys

from tapas.cli import main

if __name__ == "__main__":
    sys.exit(main())
