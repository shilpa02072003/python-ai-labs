"""Exception classification for parsed Python tracebacks."""

from __future__ import annotations

SUPPORTED_EXCEPTIONS: tuple[str, ...] = (
    "TypeError",
    "ValueError",
    "NameError",
    "AttributeError",
    "IndexError",
    "KeyError",
    "ZeroDivisionError",
    "FileNotFoundError",
    "ModuleNotFoundError",
    "ImportError",
    "SyntaxError",
)

_SUPPORTED_SET: frozenset[str] = frozenset(SUPPORTED_EXCEPTIONS)
UNKNOWN_CATEGORY = "UnknownError"


def classify_exception(exception_type: str | None) -> str:
    """Classify an extracted exception name into a supported diagnostic category.

    Qualified names (such as ``builtins.TypeError``) are normalized to their
    trailing identifier before matching. Unrecognized or missing exception types
    return ``"UnknownError"``.
    """
    if not exception_type or not exception_type.strip():
        return UNKNOWN_CATEGORY

    normalized = exception_type.strip().rsplit(".", 1)[-1]
    if normalized in _SUPPORTED_SET:
        return normalized
    return UNKNOWN_CATEGORY
