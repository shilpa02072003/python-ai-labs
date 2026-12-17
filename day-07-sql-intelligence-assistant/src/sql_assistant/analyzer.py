"""Orchestrator combining deterministic SQL inspection/rules with advisory AI explanation."""

from __future__ import annotations

from pathlib import Path

from .config import SQLAssistantConfig
from .exceptions import (
    ConfigurationError,
    ProviderConfigurationError,
    ProviderError,
    ProviderResponseError,
    ResponseParseError,
    SQLiteInspectionError,
    ValidationError,
)
from .models import DeterministicAnalysis, SQLIntelligenceResult
from .prompts import build_messages
from .providers import LLMProvider, create_provider
from .response_parser import parse_ai_explanation
from .rules import analyze_query_plan
from .safety import validate_read_only_sql
from .sql_tokenizer import extract_sql_heuristics, tokenize_sql
from .sqlite_inspector import inspect_sqlite_query


class SQLIntelligenceAssistant:
    """Coordinates read-only SQL validation, EXPLAIN QUERY PLAN, rules, and advisory AI."""

    def __init__(
        self,
        provider: LLMProvider | None = None,
        *,
        config: SQLAssistantConfig | None = None,
    ) -> None:
        if config is not None and not isinstance(config, SQLAssistantConfig):
            raise ConfigurationError(
                "config must be a SQLAssistantConfig instance, "
                f"got {type(config).__name__}."
            )
        self.config = config if config is not None else SQLAssistantConfig.from_env()

        if provider is not None:
            if not hasattr(provider, "generate") or not hasattr(provider, "model_name"):
                raise ProviderConfigurationError(
                    "provider must implement generate(messages) and model_name."
                )
            self.provider = provider
        else:
            self.provider = create_provider(self.config)

    def analyze_deterministic(
        self,
        sql: str,
        *,
        schema_sql: str | None = None,
        db_path: Path | str | None = None,
    ) -> DeterministicAnalysis:
        """Run safety validation, heuristics, EXPLAIN QUERY PLAN, and deterministic rules."""
        if schema_sql is not None and db_path is not None:
            raise SQLiteInspectionError(
                "Provide either 'schema_sql' or 'db_path', not both."
            )

        normalized_sql = validate_read_only_sql(sql)
        tokens = tokenize_sql(normalized_sql)
        heuristics = extract_sql_heuristics(tokens)
        explain_plan = inspect_sqlite_query(
            normalized_sql,
            schema_sql=schema_sql,
            db_path=db_path,
            timeout_seconds=self.config.timeout_seconds,
        )
        findings = analyze_query_plan(explain_plan)

        return DeterministicAnalysis(
            normalized_sql=normalized_sql,
            syntax_valid=True,
            is_safe_read_only=True,
            heuristics=heuristics,
            explain_plan=explain_plan,
            findings=findings,
        )

    def analyze(
        self,
        sql: str,
        *,
        schema_sql: str | None = None,
        db_path: Path | str | None = None,
        include_ai: bool = True,
        raise_on_ai_error: bool = False,
    ) -> SQLIntelligenceResult:
        """Run deterministic analysis and optionally attach grounded advisory AI explanation."""
        if not isinstance(include_ai, bool):
            raise ConfigurationError("include_ai must be a boolean.")
        if not isinstance(raise_on_ai_error, bool):
            raise ConfigurationError("raise_on_ai_error must be a boolean.")

        deterministic = self.analyze_deterministic(
            sql,
            schema_sql=schema_sql,
            db_path=db_path,
        )

        if not include_ai:
            return SQLIntelligenceResult(
                query=sql,
                deterministic=deterministic,
                ai_explanation=None,
                ai_status="skipped",
                ai_error=None,
            )

        messages = build_messages(
            deterministic.normalized_sql,
            deterministic.explain_plan,
            deterministic.findings,
            schema_sql=schema_sql,
        )

        try:
            raw_response = self.provider.generate(messages)
            if not isinstance(raw_response, str):
                raise ProviderResponseError(
                    f"Provider returned {type(raw_response).__name__} instead of str."
                )
            ai_explanation = parse_ai_explanation(
                raw_response,
                model_name=self.provider.model_name,
            )
        except (ProviderError, ResponseParseError, ValidationError) as exc:
            if raise_on_ai_error:
                raise
            return SQLIntelligenceResult(
                query=sql,
                deterministic=deterministic,
                ai_explanation=None,
                ai_status="failed",
                ai_error=f"{type(exc).__name__}: {exc}",
            )

        return SQLIntelligenceResult(
            query=sql,
            deterministic=deterministic,
            ai_explanation=ai_explanation,
            ai_status="success",
            ai_error=None,
        )
