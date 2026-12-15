"""CLI entry point for Day 5: Python Test Case Generator."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from test_generator import (  # noqa: E402
    ProviderConfig,
    TestCaseGenerator,
    TestGeneratorError,
    create_provider,
)


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="test-case-generator",
        description=(
            "Convert natural-language software requirements or user stories into "
            "structured, validated JSON test case specifications."
        ),
    )
    parser.add_argument(
        "requirement",
        nargs="?",
        help="Software requirement or user story text.",
    )
    parser.add_argument(
        "-f",
        "--file",
        dest="input_file",
        help="Path to a UTF-8 text file containing the software requirement.",
    )
    parser.add_argument(
        "--provider",
        choices=("mock", "ollama"),
        default=None,
        help="LLM provider override (defaults to TEST_GENERATOR_LLM_PROVIDER or 'mock').",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name override (defaults to TEST_GENERATOR_LLM_MODEL or 'qwen2.5-coder:7b').",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Ollama base URL override (defaults to TEST_GENERATOR_OLLAMA_BASE_URL or 'http://localhost:11434').",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Provider request timeout in seconds (defaults to TEST_GENERATOR_LLM_TIMEOUT_SECONDS or 60).",
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="output_file",
        default=None,
        help="Optional file path to save the generated JSON output.",
    )
    return parser


def _read_requirement_file(file_path: str) -> str:
    """Read requirement text from a UTF-8 file with explicit path checks."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Requirement file not found: '{file_path}'")
    if path.is_dir():
        raise IsADirectoryError(f"Expected a file, but got a directory: '{file_path}'")
    return path.read_text(encoding="utf-8")


def run_cli(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Execute the CLI and return a process exit code."""
    out_stream = stdout if stdout is not None else sys.stdout
    err_stream = stderr if stderr is not None else sys.stderr

    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.requirement is not None and args.input_file is not None:
        err_stream.write(
            "Error: Provide either a requirement argument or --file, not both.\n"
        )
        return 2

    if args.requirement is None and args.input_file is None:
        err_stream.write(
            "Error: A requirement string or --file path is required. "
            "Run with --help for usage.\n"
        )
        return 2

    try:
        if args.input_file is not None:
            requirement_text = _read_requirement_file(args.input_file)
        else:
            requirement_text = args.requirement
    except (FileNotFoundError, IsADirectoryError, PermissionError, OSError) as exc:
        err_stream.write(f"Error: {exc}\n")
        return 1
    except UnicodeDecodeError as exc:
        err_stream.write(
            f"Error: Unable to decode file '{args.input_file}' as UTF-8: {exc}\n"
        )
        return 1

    try:
        config = ProviderConfig.from_env(
            provider=args.provider,
            model=args.model,
            ollama_base_url=args.base_url,
            timeout_seconds=args.timeout,
        )
        provider = create_provider(config)
        generator = TestCaseGenerator(provider)
        result = generator.generate(requirement_text)
    except TestGeneratorError as exc:
        err_stream.write(f"Error ({type(exc).__name__}): {exc}\n")
        return 1

    rendered_json = json.dumps(result.to_dict(), indent=2)

    if args.output_file is not None:
        output_path = Path(args.output_file)
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(rendered_json + "\n", encoding="utf-8")
        except OSError as exc:
            err_stream.write(
                f"Error: Failed to write output file '{args.output_file}': {exc}\n"
            )
            return 1

    out_stream.write(rendered_json + "\n")
    return 0


def main() -> int:
    """Entrypoint wrapper returning process exit code."""
    return run_cli()


if __name__ == "__main__":
    raise SystemExit(main())
