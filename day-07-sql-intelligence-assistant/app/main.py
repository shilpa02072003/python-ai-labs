"""Command-line interface for Day 7: AI-Powered SQL Intelligence Assistant."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from sql_assistant import (  # noqa: E402
    ConfigurationError,
    InvalidSQLError,
    SQLAssistantConfig,
    SQLAssistantError,
    SQLIntelligenceAssistant,
    UnsafeSQLError,
    format_json_report,
    format_terminal_report,
)

EXIT_SUCCESS = 0
EXIT_OPERATIONAL_ERROR = 1
EXIT_USAGE_ERROR = 2
EXIT_SQL_REJECTED = 3


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    epilog = (
        "Exit codes:\n"
        "  0  Analysis succeeded (with AI explanation or --no-ai)\n"
        "  1  Operational failure (file/DB I/O, config, SQLite error, or AI failure)\n"
        "  2  Invalid or conflicting CLI arguments\n"
        "  3  SQL rejected by safety or syntax validation\n"
    )
    parser = argparse.ArgumentParser(
        prog="sql-assistant",
        description=(
            "Analyze read-only SQL SELECT queries using SQLite EXPLAIN QUERY PLAN, "
            "deterministic rules, and grounded advisory AI explanations."
        ),
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "sql",
        nargs="?",
        help="Read-only SQL query string to analyze.",
    )
    parser.add_argument(
        "-f",
        "--file",
        dest="sql_file",
        help="Path to a UTF-8 file containing the SQL query to analyze.",
    )
    parser.add_argument(
        "--stdin",
        action="store_true",
        help="Read the SQL query from standard input.",
    )
    parser.add_argument(
        "-s",
        "--schema",
        dest="schema_file",
        help="Path to a UTF-8 schema DDL file for isolated in-memory inspection.",
    )
    parser.add_argument(
        "-d",
        "--db",
        dest="db_path",
        help="Path to an existing SQLite database file (opened read-only).",
    )
    parser.add_argument(
        "--no-ai",
        action="store_true",
        help="Run deterministic SQLite plan and rule analysis without calling an LLM.",
    )
    parser.add_argument(
        "--provider",
        choices=("mock", "ollama"),
        default=None,
        help="LLM provider override (defaults to SQL_ASSISTANT_LLM_PROVIDER or 'mock').",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use offline MockLLMProvider (shortcut for --provider mock).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name override (defaults to SQL_ASSISTANT_LLM_MODEL or 'qwen2.5-coder:7b').",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Ollama base URL override (defaults to SQL_ASSISTANT_OLLAMA_BASE_URL or 'http://localhost:11434').",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Timeout in seconds for Ollama and SQLite inspection.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit the analysis report as formatted JSON.",
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="output_file",
        default=None,
        help="Optional file path to save the rendered report (never overwrites input files).",
    )
    return parser


def _read_utf8_file(file_path: str, label: str) -> str:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"{label} file not found: '{file_path}'")
    if path.is_dir():
        raise IsADirectoryError(f"Expected a {label.lower()} file, got a directory: '{file_path}'")
    return path.read_text(encoding="utf-8")


def _validate_output_path(
    output_file: str,
    protected_paths: Sequence[tuple[str, str]],
) -> Path:
    output_path = Path(output_file)
    if output_path.exists() and output_path.is_dir():
        raise IsADirectoryError(
            f"Output path points to a directory, not a file: '{output_file}'"
        )

    resolved_output = os.path.normcase(str(output_path.resolve(strict=False)))
    for label, candidate in protected_paths:
        resolved_protected = os.path.normcase(str(Path(candidate).resolve(strict=False)))
        if resolved_output == resolved_protected:
            raise PermissionError(
                f"Refusing to overwrite {label} file '{candidate}' with output path '{output_file}'."
            )
    return output_path


def run_cli(
    argv: Sequence[str] | None = None,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Execute the SQL Intelligence Assistant CLI and return an exit code."""
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout
    err_stream = stderr if stderr is not None else sys.stderr

    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        code = exc.code
        return int(code) if isinstance(code, int) else EXIT_USAGE_ERROR

    sql_sources = sum(
        1
        for active in (
            args.sql is not None,
            args.sql_file is not None,
            bool(args.stdin),
        )
        if active
    )
    if sql_sources == 0:
        err_stream.write(
            "Error: Provide a SQL query argument, --file, or --stdin. "
            "Run with --help for usage.\n"
        )
        return EXIT_USAGE_ERROR
    if sql_sources > 1:
        err_stream.write(
            "Error: Specify only one of positional SQL, --file, or --stdin.\n"
        )
        return EXIT_USAGE_ERROR

    if args.schema_file is not None and args.db_path is not None:
        err_stream.write(
            "Error: Specify either --schema or --db, not both.\n"
        )
        return EXIT_USAGE_ERROR

    if args.mock and args.provider == "ollama":
        err_stream.write(
            "Error: --mock cannot be combined with --provider ollama.\n"
        )
        return EXIT_USAGE_ERROR

    protected_paths: list[tuple[str, str]] = []
    if args.sql_file is not None:
        protected_paths.append(("SQL input", args.sql_file))
    if args.schema_file is not None:
        protected_paths.append(("schema", args.schema_file))
    if args.db_path is not None:
        protected_paths.append(("database", args.db_path))

    output_path: Path | None = None
    if args.output_file is not None:
        try:
            output_path = _validate_output_path(args.output_file, protected_paths)
        except (IsADirectoryError, PermissionError, OSError) as exc:
            err_stream.write(f"Error: {exc}\n")
            return EXIT_OPERATIONAL_ERROR

    try:
        if args.sql_file is not None:
            sql_text = _read_utf8_file(args.sql_file, "SQL")
        elif args.stdin:
            sql_text = in_stream.read()
        else:
            sql_text = args.sql

        schema_sql: str | None = None
        if args.schema_file is not None:
            schema_sql = _read_utf8_file(args.schema_file, "Schema")
    except (FileNotFoundError, IsADirectoryError, PermissionError, OSError) as exc:
        err_stream.write(f"Error: {exc}\n")
        return EXIT_OPERATIONAL_ERROR
    except UnicodeDecodeError as exc:
        err_stream.write(f"Error: Unable to decode input file as UTF-8: {exc}\n")
        return EXIT_OPERATIONAL_ERROR

    provider_override = "mock" if args.mock else args.provider

    try:
        config = SQLAssistantConfig.from_env(
            provider=provider_override,
            model=args.model,
            ollama_base_url=args.base_url,
            timeout_seconds=args.timeout,
        )
        assistant = SQLIntelligenceAssistant(config=config)
        result = assistant.analyze(
            sql_text,
            schema_sql=schema_sql,
            db_path=args.db_path,
            include_ai=not bool(args.no_ai),
        )
    except (InvalidSQLError, UnsafeSQLError) as exc:
        err_stream.write(f"SQL Error ({type(exc).__name__}): {exc}\n")
        return EXIT_SQL_REJECTED
    except ConfigurationError as exc:
        err_stream.write(f"Configuration Error: {exc}\n")
        return EXIT_OPERATIONAL_ERROR
    except SQLAssistantError as exc:
        err_stream.write(f"Error ({type(exc).__name__}): {exc}\n")
        return EXIT_OPERATIONAL_ERROR
    except KeyboardInterrupt:
        err_stream.write("Interrupted.\n")
        return 130

    rendered = (
        format_json_report(result)
        if args.json_output
        else format_terminal_report(result)
    )

    if output_path is not None:
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(rendered + "\n", encoding="utf-8")
        except OSError as exc:
            err_stream.write(
                f"Error: Failed to write output file '{args.output_file}': {exc}\n"
            )
            return EXIT_OPERATIONAL_ERROR

    out_stream.write(rendered + "\n")

    if result.ai_status == "failed":
        err_stream.write(
            f"Warning: AI explanation failed ({result.ai_error}); "
            "deterministic findings remain intact above.\n"
        )
        return EXIT_OPERATIONAL_ERROR

    return EXIT_SUCCESS


def main() -> int:
    """CLI entrypoint returning process exit code."""
    return run_cli()


if __name__ == "__main__":
    raise SystemExit(main())
