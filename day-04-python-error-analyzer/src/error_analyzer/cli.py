"""Command-line interface for the Python Error Analyser."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence, TextIO

from . import analyze_traceback, format_json_report, format_terminal_report


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the CLI."""
    parser = argparse.ArgumentParser(
        prog="error-analyzer",
        description=(
            "Deterministic rule-based analyzer for Python tracebacks. "
            "Reads a traceback from a file, standard input, or interactive prompt."
        ),
    )
    parser.add_argument(
        "input_file",
        nargs="?",
        help="Path to a text file containing a Python traceback.",
    )
    parser.add_argument(
        "-f",
        "--file",
        dest="file_flag",
        help="Path to a text file containing a Python traceback.",
    )
    parser.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help="Prompt for interactive multiline traceback input.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Output the analysis result as formatted JSON.",
    )
    return parser


def _read_file_text(file_path: str) -> str:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Traceback file not found: '{file_path}'")
    if path.is_dir():
        raise IsADirectoryError(f"Expected a file, but got a directory: '{file_path}'")
    return path.read_text(encoding="utf-8")


def _read_interactive_input(stdin: TextIO, stderr: TextIO) -> str:
    stderr.write(
        "Paste a Python traceback below. Enter an empty line twice (or EOF) to analyze:\n"
    )
    stderr.flush()
    collected: list[str] = []
    consecutive_empty = 0
    while True:
        line = stdin.readline()
        if line == "":
            break
        if line.strip() == "":
            consecutive_empty += 1
            if consecutive_empty >= 2 and any(item.strip() for item in collected):
                break
            collected.append(line)
        else:
            consecutive_empty = 0
            collected.append(line)
    return "".join(collected)


def run_cli(
    argv: Sequence[str] | None = None,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Execute the CLI and return a process exit code."""
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout
    err_stream = stderr if stderr is not None else sys.stderr

    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.input_file and args.file_flag:
        err_stream.write(
            "Error: Specify the traceback file either positionally or with --file, not both.\n"
        )
        return 2

    target_file = args.file_flag or args.input_file

    try:
        if target_file:
            raw_text = _read_file_text(target_file)
        elif args.interactive or in_stream.isatty():
            raw_text = _read_interactive_input(in_stream, err_stream)
        else:
            raw_text = in_stream.read()
    except (FileNotFoundError, IsADirectoryError, PermissionError, OSError) as exc:
        err_stream.write(f"Error: {exc}\n")
        return 1
    except UnicodeDecodeError as exc:
        err_stream.write(
            f"Error: Unable to decode file '{target_file}' as UTF-8: {exc}\n"
        )
        return 1

    if not raw_text.strip():
        err_stream.write(
            "Error: Input is empty. Provide a Python traceback via file, stdin, or interactive mode.\n"
        )
        return 1

    result = analyze_traceback(raw_text)
    rendered = (
        format_json_report(result)
        if args.json_output
        else format_terminal_report(result)
    )
    out_stream.write(rendered + "\n")
    return 0
