"""Unit tests for src.analyzer, src.report, and src.main CLI flow."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from src.analyzer import (
    analyze_json_structure,
    analyze_response,
    detect_response_format,
    infer_json_type,
    validate_expected_fields,
)
from src.api_client import APIResponse
from src.main import run_analyzer
from src.report import build_report, format_terminal_summary, save_json_report

SAMPLE_JSON_PATH = Path(__file__).resolve().parent.parent / "sample" / "sample_response.json"


def _make_response(
    *,
    body_text: str,
    content_type: str = "application/json",
    status_code: int = 200,
    is_http_error: bool = False,
    http_error: str | None = None,
) -> APIResponse:
    """Create an APIResponse test fixture without performing network I/O."""
    return APIResponse(
        requested_url="https://api.example.com/v1/users",
        url="https://api.example.com/v1/users",
        status_code=status_code,
        reason="OK" if not is_http_error else "Error",
        is_http_error=is_http_error,
        http_error=http_error,
        headers={"Content-Type": content_type} if content_type else {},
        content_type=content_type,
        response_time_ms=12.34,
        body_text=body_text,
        content_length_bytes=len(body_text.encode("utf-8")),
    )


class TestFormatDetectionAndTypes:
    """Tests for format detection and JSON primitive type inference."""

    @pytest.mark.parametrize(
        ("content_type", "body", "expected"),
        [
            ("application/json", "{}", "json"),
            ("application/problem+json; charset=utf-8", "{}", "json"),
            ("text/plain; charset=utf-8", "hello", "text"),
            ("text/html", "<html></html>", "text"),
            ("application/xml", "<root />", "text"),
            ("application/octet-stream", "\x00\x01", "other"),
            ("", '{"a": 1}', "json"),
            ("", "plain fallback text", "text"),
            ("", "", "other"),
        ],
    )
    def test_detect_response_format(self, content_type: str, body: str, expected: str) -> None:
        assert detect_response_format(content_type, body) == expected

    def test_infer_json_type_distinguishes_bool_and_int(self) -> None:
        assert infer_json_type(True) == "boolean"
        assert infer_json_type(False) == "boolean"
        assert infer_json_type(42) == "integer"
        assert infer_json_type(3.14) == "float"
        assert infer_json_type("abc") == "string"
        assert infer_json_type(None) == "null"
        assert infer_json_type({}) == "object"
        assert infer_json_type([]) == "array"


class TestRecursiveJsonAnalysis:
    """Tests for recursive JSON parsing, structure mapping, and field validation."""

    def test_analyzes_sample_response_fixture(self) -> None:
        raw_text = SAMPLE_JSON_PATH.read_text(encoding="utf-8")
        response = _make_response(body_text=raw_text)

        result = analyze_response(
            response,
            expected_fields=["service", "meta.request_id", "users[].profile.email"],
        )

        assert result.detected_format == "json"
        assert result.is_valid_json is True
        assert result.json_error is None
        assert result.json_structure is not None

        struct = result.json_structure
        assert struct.root_type == "object"
        assert struct.max_depth == 4
        assert "meta" in struct.nested_objects
        assert "users[].profile" in struct.nested_objects
        assert "users" in struct.arrays
        assert "users[].roles" in struct.arrays
        assert struct.fields["active"]["types"] == ["boolean"]
        assert struct.fields["page"]["types"] == ["integer"]
        assert struct.fields["latency_budget_ms"]["types"] == ["float"]
        assert struct.fields["meta.deprecated"]["types"] == ["null"]
        assert struct.fields["users[].profile.email"]["types"] == ["string"]

        assert result.field_validation is not None
        assert result.field_validation.all_present is True
        assert result.field_validation.missing == []

    def test_handles_top_level_array_with_heterogeneous_values(self) -> None:
        payload = [{"score": 10}, {"score": 10.5, "note": None}]
        struct = analyze_json_structure(payload)

        assert struct.root_type == "array"
        assert "<root>" in struct.arrays
        assert struct.fields["[].score"]["types"] == ["integer", "float"]
        assert struct.fields["[].note"]["types"] == ["null"]

    def test_expected_field_validation_reports_missing_fields(self) -> None:
        struct = analyze_json_structure({"id": 1, "user": {"name": "Ada"}})
        validation = validate_expected_fields(
            struct,
            expected_fields=["id", "user.name", "user.email", "missing_top"],
            is_valid_json=True,
        )

        assert validation.all_present is False
        assert validation.present == ["id", "user.name"]
        assert validation.missing == ["user.email", "missing_top"]

    def test_handles_invalid_json_safely(self) -> None:
        response = _make_response(body_text='{"broken": ', content_type="application/json")
        result = analyze_response(response, expected_fields=["broken"])

        assert result.detected_format == "json"
        assert result.is_valid_json is False
        assert result.json_error is not None
        assert "Invalid JSON" in result.json_error
        assert result.json_structure is None
        assert result.field_validation is not None
        assert result.field_validation.all_present is False
        assert result.field_validation.missing == ["broken"]

    def test_analyzes_text_and_other_formats(self) -> None:
        text_resp = _make_response(body_text="line1\nline2", content_type="text/plain")
        text_result = analyze_response(text_resp)
        assert text_result.detected_format == "text"
        assert text_result.text_summary == {
            "char_count": 11,
            "line_count": 2,
            "preview": "line1\nline2",
        }

        bin_resp = _make_response(body_text="raw", content_type="application/octet-stream")
        bin_result = analyze_response(bin_resp)
        assert bin_result.detected_format == "other"
        assert bin_result.other_summary == {
            "content_type": "application/octet-stream",
            "content_length_bytes": 3,
        }


class TestReportAndCliFlow:
    """Tests for JSON report serialization, terminal summary, and CLI orchestration."""

    def test_saves_and_formats_report(self, tmp_path: Path) -> None:
        raw_text = SAMPLE_JSON_PATH.read_text(encoding="utf-8")
        response = _make_response(body_text=raw_text)
        analysis = analyze_response(response, expected_fields=["service", "missing_key"])
        report = build_report(response.requested_url, response, analysis)

        target_file = tmp_path / "nested" / "report.json"
        saved = save_json_report(report, target_file)

        assert saved.exists()
        loaded = json.loads(saved.read_text(encoding="utf-8"))
        assert loaded["status"] == "success"
        assert loaded["expected_field_validation"]["missing"] == ["missing_key"]

        summary = format_terminal_summary(loaded, saved_path=saved)
        assert "Python API Intelligence Analyzer" in summary
        assert "users[].profile.email" in summary
        assert "FAIL" in summary

    @patch("src.api_client.requests.Session.get")
    def test_run_analyzer_end_to_end_with_mock_http(
        self,
        mock_get: Mock,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        raw_text = SAMPLE_JSON_PATH.read_text(encoding="utf-8")
        mock_response = Mock()
        mock_response.url = "https://api.example.com/users"
        mock_response.status_code = 200
        mock_response.reason = "OK"
        mock_response.headers = {"Content-Type": "application/json"}
        mock_response.text = raw_text
        mock_response.content = raw_text.encode("utf-8")
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response

        report_file = tmp_path / "cli_report.json"
        exit_code = run_analyzer(
            url="https://api.example.com/users",
            timeout=5.0,
            expected_fields=["service,users[].id"],
            output_path=report_file,
            save_report=True,
        )

        captured = capsys.readouterr()
        assert exit_code == 0
        assert report_file.exists()
        assert "Expected-Field Validation" in captured.out
        assert "PASS" in captured.out

    def test_run_analyzer_handles_invalid_url_and_writes_error_report(
        self,
        tmp_path: Path,
    ) -> None:
        report_file = tmp_path / "error_report.json"
        exit_code = run_analyzer(
            url="not-a-valid-url",
            output_path=report_file,
            save_report=True,
        )

        assert exit_code == 1
        loaded = json.loads(report_file.read_text(encoding="utf-8"))
        assert loaded["status"] == "error"
        assert len(loaded["errors"]) == 1
