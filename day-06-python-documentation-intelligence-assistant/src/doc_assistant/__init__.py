"""Python Documentation Intelligence Assistant package."""

from doc_assistant.assistant import DocumentationAssistant
from doc_assistant.config import AssistantConfig
from doc_assistant.models import (
    AssistantAnswer,
    Document,
    DocumentChunk,
    IndexedSourceInfo,
    IndexingSummary,
    RetrievedChunk,
)

__all__ = [
    "AssistantAnswer",
    "AssistantConfig",
    "Document",
    "DocumentChunk",
    "DocumentationAssistant",
    "IndexedSourceInfo",
    "IndexingSummary",
    "RetrievedChunk",
]
