"""Unit tests for src.api_client using mocked HTTP requests."""

from __future__ import annotations

from unittest.mock import Mock, patch

import pytest
import requests

from src.api_client import (
    DEFAULT_HEADERS,
    DEFAULT_TIMEOUT_SECONDS,
    APIClientError,
    ConnectionFailureError,
    InvalidURLError,
    RequestTimeoutError,
    _build_http_session,
    _SystemSSLAdapter,
    fetch_endpoint,
    validate_timeout,
    validate_url,
)


class TestValidateUrl:
    """Tests for URL validation."""

    def test_accepts_valid_http_and_https_urls(self) -> None:
        assert validate_url("  https://api.example.com/v1/users  ") == "https://api.example.com/v1/users"
        assert validate_url("http://localhost:8000/health") == "http://localhost:8000/health"

    @pytest.mark.parametrize(
        "bad_url",
        [
            "",
            "   ",
            "api.example.com/users",
            "ftp://files.example.com/data.json",
            "https://",
            "https://example.com/has spaces",
        ],
    )
    def test_rejects_invalid_urls(self, bad_url: str) -> None:
        with pytest.raises(InvalidURLError):
            validate_url(bad_url)


class TestValidateTimeout:
    """Tests for timeout validation."""

    def test_accepts_positive_numbers(self) -> None:
        assert validate_timeout(5) == 5.0
        assert validate_timeout(2.5) == 2.5

    @pytest.mark.parametrize("bad_timeout", [0, -1, -0.5, True, False, float("nan"), float("inf")])
    def test_rejects_invalid_timeouts(self, bad_timeout: float) -> None:
        with pytest.raises(ValueError):
            validate_timeout(bad_timeout)


class TestFetchEndpoint:
    """Tests for HTTP GET execution and error handling with mocked requests."""

    def test_session_mounts_system_ssl_adapter_when_system_certs_exist(self) -> None:
        with _build_http_session() as session:
            adapter = session.get_adapter("https://example.com")
            if isinstance(adapter, _SystemSSLAdapter):
                assert adapter._ssl_context.check_hostname is True

    @patch("src.api_client.requests.Session.get")
    def test_successful_json_get_request(self, mock_get: Mock) -> None:
        mock_response = Mock()
        mock_response.url = "https://api.example.com/items"
        mock_response.status_code = 200
        mock_response.reason = "OK"
        mock_response.headers = {"content-type": "application/json; charset=utf-8", "X-Rate": "10"}
        mock_response.text = '{"ok": true}'
        mock_response.content = b'{"ok": true}'
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response

        result = fetch_endpoint("https://api.example.com/items", timeout=3.5)

        mock_get.assert_called_once_with(
            "https://api.example.com/items",
            timeout=3.5,
            headers=DEFAULT_HEADERS,
        )
        assert result.status_code == 200
        assert result.reason == "OK"
        assert result.is_http_error is False
        assert result.http_error is None
        assert result.content_type == "application/json; charset=utf-8"
        assert result.content_length_bytes == 12
        assert result.response_time_ms >= 0.0
        assert result.body_text == '{"ok": true}'

    @patch("src.api_client.requests.Session.get")
    def test_uses_default_timeout_when_not_specified(self, mock_get: Mock) -> None:
        mock_response = Mock()
        mock_response.url = "https://api.example.com/ping"
        mock_response.status_code = 200
        mock_response.reason = "OK"
        mock_response.headers = {"Content-Type": "text/plain"}
        mock_response.text = "pong"
        mock_response.content = b"pong"
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response

        fetch_endpoint("https://api.example.com/ping")

        mock_get.assert_called_once_with(
            "https://api.example.com/ping",
            timeout=DEFAULT_TIMEOUT_SECONDS,
            headers=DEFAULT_HEADERS,
        )

    @patch("src.api_client.requests.Session.get")
    def test_captures_http_error_status_and_payload(self, mock_get: Mock) -> None:
        mock_response = Mock()
        mock_response.url = "https://api.example.com/missing"
        mock_response.status_code = 404
        mock_response.reason = "Not Found"
        mock_response.headers = {"Content-Type": "application/json"}
        mock_response.text = '{"error": "Resource not found"}'
        mock_response.content = b'{"error": "Resource not found"}'
        mock_response.raise_for_status.side_effect = requests.exceptions.HTTPError(
            "404 Client Error: Not Found for url"
        )
        mock_get.return_value = mock_response

        result = fetch_endpoint("https://api.example.com/missing")

        assert result.status_code == 404
        assert result.is_http_error is True
        assert result.http_error is not None
        assert "404" in result.http_error
        assert result.body_text == '{"error": "Resource not found"}'

    @patch("src.api_client.requests.Session.get")
    def test_raises_request_timeout_error(self, mock_get: Mock) -> None:
        mock_get.side_effect = requests.exceptions.Timeout("Read timed out")

        with pytest.raises(RequestTimeoutError, match="timed out"):
            fetch_endpoint("https://api.example.com/slow", timeout=1.0)

    @patch("src.api_client.requests.Session.get")
    def test_raises_connection_failure_error(self, mock_get: Mock) -> None:
        mock_get.side_effect = requests.exceptions.ConnectionError("DNS resolution failed")

        with pytest.raises(ConnectionFailureError, match="Failed to connect"):
            fetch_endpoint("https://unreachable.example.com")

    @patch("src.api_client.requests.Session.get")
    def test_raises_invalid_url_error_from_requests(self, mock_get: Mock) -> None:
        mock_get.side_effect = requests.exceptions.InvalidURL("Invalid URL")

        with pytest.raises(InvalidURLError):
            fetch_endpoint("https://api.example.com")

    @patch("src.api_client.requests.Session.get")
    def test_raises_base_api_client_error_for_other_request_exceptions(self, mock_get: Mock) -> None:
        mock_get.side_effect = requests.exceptions.RequestException("Unexpected transport failure")

        with pytest.raises(APIClientError):
            fetch_endpoint("https://api.example.com")
