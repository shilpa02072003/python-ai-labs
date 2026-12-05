from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analyzer import analyze_file
from src.report import build_output_path, format_summary, save_report


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Inspect a Python source file using AST and output a JSON report."
    )
    parser.add_argument(
        "file_path",
        help="Path to the Python file to analyze.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Optional output JSON file path (defaults to output/<name>_report.json).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the CLI workflow and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        analysis = analyze_file(args.file_path)
    except (FileNotFoundError, IsADirectoryError, UnicodeDecodeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    output_path = (
        Path(args.output)
        if args.output is not None
        else build_output_path(args.file_path)
    )

    try:
        saved_path = save_report(analysis, output_path)
    except (IsADirectoryError, OSError) as exc:
        print(f"Error writing report: {exc}", file=sys.stderr)
        return 1

    print(format_summary(analysis))
    print(f"\nReport saved to: {saved_path}")

    return 1 if analysis["status"] == "error" else 0


if __name__ == "__main__":
    raise SystemExit(main())
