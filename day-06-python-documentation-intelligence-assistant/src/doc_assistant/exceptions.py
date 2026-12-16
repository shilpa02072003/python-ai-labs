"""Custom exceptions for the Python Documentation Intelligence Assistant."""


class DocumentAssistantError(Exception):
    """Base exception for all Documentation Assistant failures."""


class ConfigurationError(DocumentAssistantError):
    """Raised when configuration values are invalid or missing."""


class DocumentLoadError(DocumentAssistantError):
    """Raised when discovering or reading source documents fails."""


class ChunkingError(DocumentAssistantError):
    """Raised when text chunking configuration or processing fails."""


class EmbeddingError(DocumentAssistantError):
    """Raised when embedding generation or validation fails."""


class OllamaConnectionError(DocumentAssistantError):
    """Raised when the local Ollama server cannot be reached or times out."""


class OllamaResponseError(DocumentAssistantError):
    """Raised when Ollama returns an HTTP error or malformed payload."""


class VectorStoreError(DocumentAssistantError):
    """Raised when SQLite vector store initialization, query, or write fails."""


class RetrievalError(DocumentAssistantError):
    """Raised when similarity computation or chunk retrieval fails."""


class AnswerGenerationError(DocumentAssistantError):
    """Raised when answer generation fails or returns an invalid answer."""
