"""Report generation, JSON serialization, and terminal summary formatting."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlparse

from .analyzer import AnalysisResult
from .api_client import APIResponse

DEFAULT_OUTPUT_DIR: Path = Path("output")


def default_output_path(url: str, output_dir: Path = DEFAULT_OUTPUT_DIR) -> Path:
    """Create a deterministic, filesystem-safe JSON report path under output_dir."""
    parsed = urlparse(url)
    raw_host = parsed.netloc or "endpoint"
    safe_host = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_host).strip("_") or "endpoint"
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")
    return output_dir / f"report_{safe_host}_{timestamp}.json"


def build_report(
    requested_url: str,
    api_response: APIResponse | None,
    analysis: AnalysisResult | None,
    error: str | None = None,
) -> dict[str, Any]:
    """Assemble a JSON-serializable report dictionary from request and analysis data."""
    errors: list[str] = []
    if error:
        errors.append(error)
    if api_response and api_response.http_error:
        errors.append(api_response.http_error)
    if analysis and analysis.json_error:
        errors.append(analysis.json_error)

    response_metadata: dict[str, Any] | None = None
    if api_response is not None:
        response_metadata = {
            "final_url": api_response.url,
            "status_code": api_response.status_code,
            "reason": api_response.reason,
            "is_http_error": api_response.is_http_error,
            "content_type": api_response.content_type,
            "response_time_ms": api_response.response_time_ms,
            "content_length_bytes": api_response.content_length_bytes,
            "headers": api_response.headers,
        }

    analysis_dict: dict[str, Any] | None = None
    validation_dict: dict[str, Any] | None = None
    if analysis is not None:
        analysis_dict = {
            "detected_format": analysis.detected_format,
            "is_valid_json": analysis.is_valid_json,
            "json_error": analysis.json_error,
            "json_structure": (
                asdict(analysis.json_structure)
                if analysis.json_structure is not None
                else None
            ),
            "text_summary": analysis.text_summary,
            "other_summary": analysis.other_summary,
        }
        if analysis.field_validation is not None:
            validation_dict = asdict(analysis.field_validation)

    return {
        "analyzed_at_utc": datetime.now(timezone.utc).isoformat(),
        "requested_url": requested_url,
        "status": "error" if errors else "success",
        "response_metadata": response_metadata,
        "analysis": analysis_dict,
        "expected_field_validation": validation_dict,
        "errors": errors,
    }


def save_json_report(report: dict[str, Any], output_path: Path) -> Path:
    """Write the report dictionary as formatted UTF-8 JSON using pathlib."""
    resolved = Path(output_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    resolved.write_text(serialized, encoding="utf-8")
    return resolved


def format_terminal_summary(
    report: dict[str, Any],
    saved_path: Path | None = None,
) -> str:
    """Format a human-readable terminal summary from a generated report dictionary."""
    lines: list[str] = []
    divider = "=" * 68
    sub_divider = "-" * 68

    lines.append(divider)
    lines.append("Python API Intelligence Analyzer - Report Summary")
    lines.append(divider)
    lines.append(f"Endpoint      : {report['requested_url']}")
    lines.append(f"Analyzed (UTC): {report['analyzed_at_utc']}")
    lines.append(f"Overall Status: {report['status'].upper()}")

    meta = report.get("response_metadata")
    if meta is not None:
        lines.append("")
        lines.append("HTTP Metadata")
        lines.append(sub_divider)
        status_label = f"{meta['status_code']} {meta['reason']}".strip()
        if meta["is_http_error"]:
            status_label += " [HTTP ERROR]"
        lines.append(f"Final URL     : {meta['final_url']}")
        lines.append(f"Status Code   : {status_label}")
        lines.append(f"Response Time : {meta['response_time_ms']} ms")
        lines.append(f"Content-Type  : {meta['content_type'] or '(none)'}")
        lines.append(f"Payload Size  : {meta['content_length_bytes']} bytes")
        lines.append(f"Header Count  : {len(meta['headers'])}")

    analysis = report.get("analysis")
    if analysis is not None:
        lines.append("")
        lines.append("Response Analysis")
        lines.append(sub_divider)
        lines.append(f"Detected Format: {analysis['detected_format']}")

        if analysis["detected_format"] == "json":
            lines.append(f"Valid JSON     : {analysis['is_valid_json']}")
            struct = analysis.get("json_structure")
            if struct is not None:
                lines.append(f"Root Type      : {struct['root_type']}")
                lines.append(f"Max Depth      : {struct['max_depth']}")
                lines.append(f"Unique Paths   : {struct['unique_paths']}")
                lines.append(
                    f"Field Names ({len(struct['field_names'])}): "
                    + (", ".join(struct["field_names"]) if struct["field_names"] else "(none)")
                )
                lines.append(
                    f"Nested Objects ({len(struct['nested_objects'])}): "
                    + (", ".join(struct["nested_objects"]) if struct["nested_objects"] else "(none)")
                )
                lines.append(
                    f"Arrays ({len(struct['arrays'])}): "
                    + (", ".join(struct["arrays"]) if struct["arrays"] else "(none)")
                )

                if struct["fields"]:
                    lines.append("")
                    lines.append("Field Paths & Data Types")
                    lines.append(sub_divider)
                    for path, details in struct["fields"].items():
                        types_str = " | ".join(details["types"])
                        lines.append(
                            f"  - {path}: {types_str} (depth={details['depth']})"
                        )
        elif analysis.get("text_summary") is not None:
            text_info = analysis["text_summary"]
            lines.append(f"Characters     : {text_info['char_count']}")
            lines.append(f"Lines          : {text_info['line_count']}")
            lines.append(f"Preview        : {text_info['preview']!r}")
        elif analysis.get("other_summary") is not None:
            other_info = analysis["other_summary"]
            lines.append(f"Content-Type   : {other_info['content_type']}")
            lines.append(f"Bytes          : {other_info['content_length_bytes']}")

    validation = report.get("expected_field_validation")
    if validation is not None:
        lines.append("")
        lines.append("Expected-Field Validation")
        lines.append(sub_divider)
        verdict = "PASS" if validation["all_present"] else "FAIL"
        lines.append(f"Result         : {verdict}")
        lines.append(f"Expected       : {', '.join(validation['expected'])}")
        lines.append(
            f"Present        : {', '.join(validation['present']) if validation['present'] else '(none)'}"
        )
        lines.append(
            f"Missing        : {', '.join(validation['missing']) if validation['missing'] else '(none)'}"
        )
        if validation.get("reason"):
            lines.append(f"Note           : {validation['reason']}")

    errors = report.get("errors") or []
    if errors:
        lines.append("")
        lines.append("Errors")
        lines.append(sub_divider)
        for err in errors:
            lines.append(f"  ! {err}")

    if saved_path is not None:
        lines.append("")
        lines.append(f"JSON Report Saved: {saved_path}")

    lines.append(divider)
    return "\n".join(lines)
