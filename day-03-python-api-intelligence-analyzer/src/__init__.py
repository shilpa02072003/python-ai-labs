"""Python API Intelligence Analyzer package."""

from .analyzer import (
    AnalysisResult,
    FieldValidationResult,
    JSONStructureAnalysis,
    analyze_json_structure,
    analyze_response,
    detect_response_format,
    infer_json_type,
    validate_expected_fields,
)
from .api_client import (
    DEFAULT_TIMEOUT_SECONDS,
    APIClientError,
    APIResponse,
    ConnectionFailureError,
    InvalidURLError,
    RequestTimeoutError,
    fetch_endpoint,
    validate_timeout,
    validate_url,
)
from .report import (
    build_report,
    default_output_path,
    format_terminal_summary,
    save_json_report,
)

__version__ = "1.0.0"

__all__ = [
    "APIClientError",
    "APIResponse",
    "AnalysisResult",
    "ConnectionFailureError",
    "DEFAULT_TIMEOUT_SECONDS",
    "FieldValidationResult",
    "InvalidURLError",
    "JSONStructureAnalysis",
    "RequestTimeoutError",
    "__version__",
    "analyze_json_structure",
    "analyze_response",
    "build_report",
    "default_output_path",
    "detect_response_format",
    "fetch_endpoint",
    "format_terminal_summary",
    "infer_json_type",
    "save_json_report",
    "validate_expected_fields",
    "validate_timeout",
    "validate_url",
]
