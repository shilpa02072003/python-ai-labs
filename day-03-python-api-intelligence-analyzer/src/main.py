"""CLI entrypoint for Python API Intelligence Analyzer."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from .analyzer import analyze_response
from .api_client import DEFAULT_TIMEOUT_SECONDS, APIClientError, fetch_endpoint
from .report import (
    build_report,
    default_output_path,
    format_terminal_summary,
    save_json_report,
)


def _normalize_expected_fields(raw_fields: Sequence[str] | None) -> list[str]:
    """Support both space-separated and comma-separated expected field arguments."""
    if not raw_fields:
        return []
    normalized: list[str] = []
    for token in raw_fields:
        for part in token.split(","):
            cleaned = part.strip()
            if cleaned:
                normalized.append(cleaned)
    return normalized


def build_argument_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="py -m src.main",
        description=(
            "Send an HTTP GET request to an API endpoint, analyze its response "
            "format and JSON structure, and generate a structured report."
        ),
    )
    parser.add_argument(
        "url",
        help="Target HTTP or HTTPS API endpoint URL.",
    )
    parser.add_argument(
        "-t",
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"Request timeout in seconds (default: {DEFAULT_TIMEOUT_SECONDS}).",
    )
    parser.add_argument(
        "-e",
        "--expected-fields",
        nargs="+",
        default=None,
        help=(
            "Optional field names or dot-paths expected in a JSON response "
            "(e.g. --expected-fields id meta.request_id users[].email)."
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional output path for the JSON report (defaults to output/report_*.json).",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Print the terminal summary without writing a JSON report file.",
    )
    return parser


def run_analyzer(
    url: str,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    expected_fields: Sequence[str] | None = None,
    output_path: Path | None = None,
    save_report: bool = True,
) -> int:
    """Execute the end-to-end API analysis pipeline and return a process exit code."""
    normalized_fields = _normalize_expected_fields(expected_fields)

    api_response = None
    analysis = None
    request_error: str | None = None

    try:
        api_response = fetch_endpoint(url=url, timeout=timeout)
    except (APIClientError, ValueError) as exc:
        request_error = str(exc)
    else:
        analysis = analyze_response(api_response, expected_fields=normalized_fields)

    report = build_report(
        requested_url=url,
        api_response=api_response,
        analysis=analysis,
        error=request_error,
    )

    saved_path: Path | None = None
    if save_report:
        target_path = output_path if output_path is not None else default_output_path(url)
        try:
            saved_path = save_json_report(report, target_path)
        except OSError as exc:
            report["errors"].append(f"Failed to write report to {target_path}: {exc}")
            report["status"] = "error"

    summary = format_terminal_summary(report, saved_path=saved_path)
    print(summary)

    if request_error is not None:
        return 1
    if api_response is not None and api_response.is_http_error:
        return 1
    if analysis is not None and analysis.detected_format == "json" and not analysis.is_valid_json:
        return 1
    if (
        analysis is not None
        and analysis.field_validation is not None
        and not analysis.field_validation.all_present
    ):
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint wrapper."""
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    return run_analyzer(
        url=args.url,
        timeout=args.timeout,
        expected_fields=args.expected_fields,
        output_path=args.output,
        save_report=not args.no_save,
    )


if __name__ == "__main__":
    sys.exit(main())
