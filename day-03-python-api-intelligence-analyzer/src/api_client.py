"""HTTP client module for fetching API endpoints safely via requests."""

from __future__ import annotations

from dataclasses import dataclass
import math
import ssl
import time
from typing import Any, Mapping
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter

DEFAULT_TIMEOUT_SECONDS: float = 10.0

DEFAULT_HEADERS: dict[str, str] = {
    "Accept": "application/json, text/plain;q=0.9, */*;q=0.8",
    "User-Agent": "Python-API-Intelligence-Analyzer/1.0",
}


class APIClientError(Exception):
    """Base exception for errors encountered while calling an API endpoint."""


class InvalidURLError(APIClientError):
    """Raised when the provided endpoint URL is invalid or unsupported."""


class RequestTimeoutError(APIClientError):
    """Raised when an HTTP request exceeds the configured timeout."""


class ConnectionFailureError(APIClientError):
    """Raised when a network, DNS, or TLS connection error occurs."""


@dataclass(frozen=True)
class APIResponse:
    """Structured snapshot of an HTTP GET response and its transport metadata."""

    requested_url: str
    url: str
    status_code: int
    reason: str
    is_http_error: bool
    http_error: str | None
    headers: dict[str, str]
    content_type: str
    response_time_ms: float
    body_text: str
    content_length_bytes: int


def validate_url(url: str) -> str:
    """Validate that the input is a well-formed HTTP or HTTPS URL.

    Returns the stripped URL string or raises InvalidURLError.
    """
    if not isinstance(url, str):
        raise InvalidURLError("URL must be a string.")

    cleaned = url.strip()
    if not cleaned:
        raise InvalidURLError("URL cannot be empty.")

    if any(ch.isspace() for ch in cleaned):
        raise InvalidURLError(f"URL contains whitespace: {cleaned!r}")

    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise InvalidURLError(
            f"Unsupported or missing URL scheme in {cleaned!r}. Expected http:// or https://."
        )

    if not parsed.netloc:
        raise InvalidURLError(f"URL is missing a network host: {cleaned!r}")

    return cleaned


def validate_timeout(timeout: float) -> float:
    """Validate that the request timeout is a positive finite number in seconds."""
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise ValueError("Timeout must be a numeric value in seconds.")

    timeout_float = float(timeout)
    if not math.isfinite(timeout_float) or timeout_float <= 0:
        raise ValueError("Timeout must be greater than 0 seconds.")

    return timeout_float


class _SystemSSLAdapter(HTTPAdapter):
    """HTTPAdapter that uses Python's OS trust store for HTTPS verification."""

    def __init__(self, ssl_context: ssl.SSLContext | None = None, **kwargs: Any) -> None:
        self._ssl_context = ssl_context or ssl.create_default_context()
        super().__init__(**kwargs)

    def init_poolmanager(self, *args: Any, **kwargs: Any) -> Any:
        kwargs["ssl_context"] = self._ssl_context
        return super().init_poolmanager(*args, **kwargs)

    def proxy_manager_for(self, *args: Any, **kwargs: Any) -> Any:
        kwargs["ssl_context"] = self._ssl_context
        return super().proxy_manager_for(*args, **kwargs)


def _build_http_session() -> requests.Session:
    """Create a requests Session configured with the OS certificate trust store."""
    session = requests.Session()
    default_ctx = ssl.create_default_context()
    if default_ctx.get_ca_certs():
        session.mount("https://", _SystemSSLAdapter(ssl_context=default_ctx))
    return session


def _get_header_case_insensitive(headers: Mapping[str, str], target_name: str) -> str:
    """Look up an HTTP header value regardless of header key casing."""
    target_lower = target_name.lower()
    for key, value in headers.items():
        if str(key).lower() == target_lower:
            return str(value)
    return ""


def fetch_endpoint(
    url: str,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> APIResponse:
    """Send an HTTP GET request to the given URL and capture response metadata.

    HTTP 4xx and 5xx responses are returned inside APIResponse with
    is_http_error=True so callers can still inspect headers and error payloads.
    Transport-level failures (invalid URL, timeout, connection errors) raise
    specialized APIClientError subclasses.
    """
    clean_url = validate_url(url)
    valid_timeout = validate_timeout(timeout)

    start_time = time.perf_counter()
    try:
        with _build_http_session() as session:
            response = session.get(
                clean_url,
                timeout=valid_timeout,
                headers=DEFAULT_HEADERS,
            )
    except (
        requests.exceptions.InvalidURL,
        requests.exceptions.MissingSchema,
        requests.exceptions.InvalidSchema,
    ) as exc:
        raise InvalidURLError(f"Invalid URL {clean_url!r}: {exc}") from exc
    except requests.exceptions.Timeout as exc:
        raise RequestTimeoutError(
            f"Request to {clean_url} timed out after {valid_timeout:.2f}s."
        ) from exc
    except requests.exceptions.ConnectionError as exc:
        raise ConnectionFailureError(
            f"Failed to connect to {clean_url}: {exc}"
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise APIClientError(
            f"Unexpected request error for {clean_url}: {exc}"
        ) from exc

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    is_http_error = False
    http_error: str | None = None
    try:
        response.raise_for_status()
    except requests.exceptions.HTTPError as exc:
        is_http_error = True
        http_error = str(exc) or f"HTTP {response.status_code} {response.reason}".strip()

    headers = {str(k): str(v) for k, v in response.headers.items()}
    content_type = _get_header_case_insensitive(headers, "Content-Type")
    body_text = response.text if isinstance(response.text, str) else ""

    raw_content = getattr(response, "content", None)
    if isinstance(raw_content, (bytes, bytearray)):
        content_length_bytes = len(raw_content)
    else:
        content_length_bytes = len(body_text.encode("utf-8", errors="replace"))

    return APIResponse(
        requested_url=clean_url,
        url=str(getattr(response, "url", clean_url) or clean_url),
        status_code=int(response.status_code),
        reason=str(getattr(response, "reason", "") or ""),
        is_http_error=is_http_error,
        http_error=http_error,
        headers=headers,
        content_type=content_type,
        response_time_ms=round(elapsed_ms, 2),
        body_text=body_text,
        content_length_bytes=content_length_bytes,
    )
