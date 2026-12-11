"""CLI entrypoint for Day 4: Python Error Analyser."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from error_analyzer.cli import run_cli  # noqa: E402


def main() -> int:
    """Run the Python Error Analyser CLI."""
    return run_cli()


if __name__ == "__main__":
    raise SystemExit(main())
