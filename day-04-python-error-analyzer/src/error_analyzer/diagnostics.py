"""Rule-based diagnostic knowledge base for Python exceptions.

Maps classified exceptions and message patterns to practical explanations,
likely causes, and suggested fixes while communicating uncertainty honestly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .classifier import UNKNOWN_CATEGORY
from .models import AnalysisResult, ParsedTraceback


@dataclass(frozen=True)
class DiagnosticEntry:
    """Base diagnostic guidance for a supported exception category."""

    explanation: str
    default_likely_cause: str
    default_suggested_fix: str


@dataclass(frozen=True)
class MessageRule:
    """Deterministic pattern rule matching a specific exception message."""

    pattern: re.Pattern[str]
    likely_cause: str
    suggested_fix: str


_BASE_DIAGNOSTICS: dict[str, DiagnosticEntry] = {
    "TypeError": DiagnosticEntry(
        explanation=(
            "A TypeError occurs when an operation, operator, or function is "
            "applied to an object of an incompatible or unexpected type."
        ),
        default_likely_cause=(
            "A variable or expression likely evaluated to an unexpected type "
            "(such as None, str, or int) for the operation being performed."
        ),
        default_suggested_fix=(
            "Inspect the types of all operands or arguments at the failing line "
            "and ensure inputs match what the operation or function expects."
        ),
    ),
    "ValueError": DiagnosticEntry(
        explanation=(
            "A ValueError occurs when an operation or function receives an "
            "argument of the right type, but with an inappropriate or invalid value."
        ),
        default_likely_cause=(
            "An input value likely failed validation, conversion, or unpacking "
            "constraints expected by the called function or operation."
        ),
        default_suggested_fix=(
            "Validate input values before conversion or unpacking, and inspect "
            "the exact data passed into the failing call."
        ),
    ),
    "NameError": DiagnosticEntry(
        explanation=(
            "A NameError occurs when Python attempts to reference a variable, "
            "function, or class name that is not defined in the current scope."
        ),
        default_likely_cause=(
            "An identifier is likely misspelled, missing an import, or only "
            "assigned inside a branch that did not execute."
        ),
        default_suggested_fix=(
            "Check the identifier spelling, verify required imports, and ensure "
            "the variable is initialized on all code paths before use."
        ),
    ),
    "AttributeError": DiagnosticEntry(
        explanation=(
            "An AttributeError occurs when code attempts to access or assign "
            "an attribute or method that does not exist on the target object."
        ),
        default_likely_cause=(
            "The target object is likely None, an unexpected type, or missing "
            "the referenced method/attribute due to a typo or API mismatch."
        ),
        default_suggested_fix=(
            "Verify the runtime type of the object before accessing the "
            "attribute, check for None values, and confirm the attribute name."
        ),
    ),
    "IndexError": DiagnosticEntry(
        explanation=(
            "An IndexError occurs when a sequence (such as a list, tuple, or "
            "string) is indexed at a position outside its valid range."
        ),
        default_likely_cause=(
            "The sequence is likely empty or shorter than assumed, or an index "
            "calculation has an off-by-one error."
        ),
        default_suggested_fix=(
            "Check the length of the sequence before indexing, validate loop "
            "bounds, and guard against empty collections."
        ),
    ),
    "KeyError": DiagnosticEntry(
        explanation=(
            "A KeyError occurs when a mapping (such as a dictionary) is "
            "accessed using a key that is not present in it."
        ),
        default_likely_cause=(
            "The expected key is likely absent from the dictionary due to "
            "incomplete input data, a typo, or an upstream schema mismatch."
        ),
        default_suggested_fix=(
            "Use dict.get(key, default) or check key membership with 'in' "
            "before direct lookup, and inspect the keys present at runtime."
        ),
    ),
    "ZeroDivisionError": DiagnosticEntry(
        explanation=(
            "A ZeroDivisionError occurs when a division or modulo operation "
            "has a divisor equal to zero."
        ),
        default_likely_cause=(
            "A denominator variable or computed expression likely evaluated to "
            "0 or 0.0 at runtime."
        ),
        default_suggested_fix=(
            "Guard against a zero divisor before dividing (e.g., check if "
            "divisor == 0) and handle empty counts or default values explicitly."
        ),
    ),
    "FileNotFoundError": DiagnosticEntry(
        explanation=(
            "A FileNotFoundError occurs when an operation attempts to open or "
            "access a file or directory path that does not exist."
        ),
        default_likely_cause=(
            "The target path likely does not exist, has a typo, or uses a "
            "relative path resolved from an unexpected working directory."
        ),
        default_suggested_fix=(
            "Verify the path exists, check the current working directory, and "
            "resolve paths explicitly using pathlib.Path rather than assumptions."
        ),
    ),
    "ModuleNotFoundError": DiagnosticEntry(
        explanation=(
            "A ModuleNotFoundError is a subclass of ImportError raised when "
            "Python cannot locate the module specified in an import statement."
        ),
        default_likely_cause=(
            "The package is likely not installed in the active environment, the "
            "wrong virtual environment is active, or the module name is misspelled."
        ),
        default_suggested_fix=(
            "Verify the active Python interpreter/virtualenv, check import "
            "spelling and PYTHONPATH, and install the missing package if needed."
        ),
    ),
    "ImportError": DiagnosticEntry(
        explanation=(
            "An ImportError occurs when an import statement fails to load a "
            "module or cannot locate a specific symbol within a module."
        ),
        default_likely_cause=(
            "The requested symbol likely does not exist in that module version, "
            "a circular import is occurring, or a local file shadows the module."
        ),
        default_suggested_fix=(
            "Confirm the symbol name and package version, check for circular "
            "imports, and ensure no local script shares the module's name."
        ),
    ),
    "SyntaxError": DiagnosticEntry(
        explanation=(
            "A SyntaxError occurs when the Python parser encounters code that "
            "violates Python grammar rules before execution begins."
        ),
        default_likely_cause=(
            "The failing line or the line immediately above it likely contains "
            "a missing colon, unclosed bracket/quote, or invalid token."
        ),
        default_suggested_fix=(
            "Inspect the indicated line and preceding lines for missing "
            "delimiters, colons, quotes, or invalid assignment syntax."
        ),
    ),
}

_MESSAGE_RULES: dict[str, tuple[MessageRule, ...]] = {
    "TypeError": (
        MessageRule(
            pattern=re.compile(r"'NoneType' object is not subscriptable"),
            likely_cause=(
                "Attempting to use subscription (indexing or key lookup) on a "
                "None value, likely because a function returned None or a "
                "variable was not populated."
            ),
            suggested_fix=(
                "Check whether the variable is None before accessing an item, "
                "and trace why the upstream expression evaluated to None."
            ),
        ),
        MessageRule(
            pattern=re.compile(r"'([^']+)' object is not subscriptable"),
            likely_cause=(
                "Attempting to index or slice a '{0}' object, which does not "
                "support subscription."
            ),
            suggested_fix=(
                "Verify that the variable holds a subscriptable container "
                "(such as a list, dict, or str) rather than a '{0}'."
            ),
        ),
        MessageRule(
            pattern=re.compile(r"'NoneType' object is not callable"),
            likely_cause=(
                "Attempting to call a value that is None as a function, often "
                "because a factory/getter returned None or an assignment overwrote "
                "a callable."
            ),
            suggested_fix=(
                "Ensure the target expression resolves to a callable function or "
                "class before invoking it with parentheses."
            ),
        ),
        MessageRule(
            pattern=re.compile(r"'([^']+)' object is not callable"),
            likely_cause=(
                "Attempting to call a '{0}' object with parentheses, possibly "
                "due to shadowing a function name or omitting an operator."
            ),
            suggested_fix=(
                "Check whether a variable name shadows a function or whether a "
                "method/attribute name or operator is missing."
            ),
        ),
        MessageRule(
            pattern=re.compile(r"unsupported operand type\(s\) for ([^:]+):"),
            likely_cause=(
                "Applying operator '{0}' to incompatible operand types "
                "(for example, combining strings with numbers or None)."
            ),
            suggested_fix=(
                "Inspect both sides of operator '{0}' and convert values to "
                "compatible types or guard against None."
            ),
        ),
        MessageRule(
            pattern=re.compile(r'can only concatenate str \(not "([^"]+)"\) to str'),
            likely_cause=(
                "Attempting to concatenate a '{0}' value directly to a string "
                "using '+'."
            ),
            suggested_fix=(
                "Convert the '{0}' value with str(...) or use an f-string "
                "instead of '+' concatenation."
            ),
        ),
        MessageRule(
            pattern=re.compile(
                r"(?:takes \d+ positional argument|missing \d+ required positional argument|"
                r"got an unexpected keyword argument)"
            ),
            likely_cause=(
                "Calling a function or method with a mismatched number or names "
                "of arguments compared to its definition."
            ),
            suggested_fix=(
                "Compare the call site arguments against the function signature, "
                "including default parameters and keyword names."
            ),
        ),
        MessageRule(
            pattern=re.compile(r"unhashable type: '([^']+)'"),
            likely_cause=(
                "Using a mutable '{0}' object as a dictionary key or set "
                "element, which requires a hashable type."
            ),
            suggested_fix=(
                "Convert the value to an immutable hashable type (such as tuple "
                "instead of list) before using it as a key or set item."
            ),
        ),
        MessageRule(
            pattern=re.compile(r"'([^']+)' object is not iterable"),
            likely_cause=(
                "Attempting to loop over, unpack, or pass a non-iterable '{0}' "
                "object where an iterable was expected."
            ),
            suggested_fix=(
                "Ensure the expression returns a collection or iterable rather "
                "than '{0}' before iterating or unpacking."
            ),
        ),
    ),
    "ValueError": (
        MessageRule(
            pattern=re.compile(
                r"invalid literal for int\(\)|could not convert string to float"
            ),
            likely_cause=(
                "Attempting to parse a string into a number when the string is "
                "empty, non-numeric, or formatted unexpectedly."
            ),
            suggested_fix=(
                "Strip and validate the input string before conversion, or catch "
                "ValueError to handle malformed numeric inputs gracefully."
            ),
        ),
        MessageRule(
            pattern=re.compile(r"(?:not enough|too many) values to unpack"),
            likely_cause=(
                "Unpacking an iterable whose length does not match the number of "
                "target variables."
            ),
            suggested_fix=(
                "Verify the length/structure of the iterable before unpacking, "
                "or use starred unpacking where variable lengths are expected."
            ),
        ),
        MessageRule(
            pattern=re.compile(r"time data .* does not match format"),
            likely_cause=(
                "Parsing a date/time string whose format does not match the "
                "specified strptime format pattern."
            ),
            suggested_fix=(
                "Compare the sample timestamp string against the format directives "
                "and handle optional fractional seconds or timezone offsets."
            ),
        ),
        MessageRule(
            pattern=re.compile(r"substring not found|is not in list"),
            likely_cause=(
                "Calling .index() or .remove() for an item or substring that is "
                "not present in the target."
            ),
            suggested_fix=(
                "Check membership with 'in' first, or use .find() when searching "
                "strings for optional substrings."
            ),
        ),
    ),
    "NameError": (
        MessageRule(
            pattern=re.compile(r"name '([^']+)' is not defined"),
            likely_cause=(
                "Referencing '{0}' when it has not been defined in the active "
                "scope, likely due to a typo, missing import, or conditional "
                "initialization."
            ),
            suggested_fix=(
                "Check spelling of '{0}', ensure it is imported or defined before "
                "this line, and initialize it on all execution branches."
            ),
        ),
    ),
    "AttributeError": (
        MessageRule(
            pattern=re.compile(r"'NoneType' object has no attribute '([^']+)'"),
            likely_cause=(
                "Accessing attribute or method '{0}' on a None value, likely "
                "because a lookup or function call returned None."
            ),
            suggested_fix=(
                "Check for None before accessing '.{0}', and inspect why the "
                "expression produced None."
            ),
        ),
        MessageRule(
            pattern=re.compile(r"module '([^']+)' has no attribute '([^']+)'"),
            likely_cause=(
                "Referencing '{1}' on module '{0}' when it is not exported, "
                "possibly due to a circular import, outdated version, or a local "
                "file shadowing '{0}'."
            ),
            suggested_fix=(
                "Confirm '{1}' exists in module '{0}', check for local filename "
                "collisions, and inspect import order for circular imports."
            ),
        ),
        MessageRule(
            pattern=re.compile(r"'([^']+)' object has no attribute '([^']+)'"),
            likely_cause=(
                "Accessing '.{1}' on an object of type '{0}', which does not "
                "define that attribute or method."
            ),
            suggested_fix=(
                "Verify the object is of the intended type (not '{0}') and "
                "check the spelling of '.{1}'."
            ),
        ),
    ),
    "IndexError": (
        MessageRule(
            pattern=re.compile(r"pop from empty list"),
            likely_cause=(
                "Calling .pop() on a list that currently has zero elements."
            ),
            suggested_fix=(
                "Check that the list is non-empty (e.g., 'if items:') before "
                "calling .pop()."
            ),
        ),
        MessageRule(
            pattern=re.compile(r"(list|tuple|string) index out of range"),
            likely_cause=(
                "Indexing into a {0} at a position equal to or beyond its "
                "length, or accessing index 0 on an empty {0}."
            ),
            suggested_fix=(
                "Check 'len(...)' before indexing, validate index bounds, and "
                "review off-by-one loop conditions."
            ),
        ),
    ),
    "KeyError": (
        MessageRule(
            pattern=re.compile(r"^(.+)$"),
            likely_cause=(
                "Looking up key {0} in a dictionary or mapping where that key "
                "is not present."
            ),
            suggested_fix=(
                "Use '.get()' with a fallback or check 'if key in mapping' "
                "before accessing {0}, and verify upstream data keys."
            ),
        ),
    ),
    "ZeroDivisionError": (
        MessageRule(
            pattern=re.compile(r"(?:division|modulo) by zero"),
            likely_cause=(
                "Evaluating a division or modulo expression whose right-hand "
                "divisor is 0 or 0.0."
            ),
            suggested_fix=(
                "Validate that the divisor is non-zero before performing the "
                "division or modulo operation."
            ),
        ),
    ),
    "FileNotFoundError": (
        MessageRule(
            pattern=re.compile(r"No such file or directory:\s*'([^']+)'"),
            likely_cause=(
                "The filesystem path '{0}' does not exist relative to the "
                "process working directory or contains a typo."
            ),
            suggested_fix=(
                "Verify that '{0}' exists, check the current working directory, "
                "and construct absolute paths via pathlib.Path when appropriate."
            ),
        ),
    ),
    "ModuleNotFoundError": (
        MessageRule(
            pattern=re.compile(r"No module named '([^']+)'"),
            likely_cause=(
                "Module '{0}' could not be found in sys.path; it may not be "
                "installed in the active environment or its name is misspelled."
            ),
            suggested_fix=(
                "Confirm the active virtual environment, verify the module name "
                "'{0}', and install the dependency if required."
            ),
        ),
    ),
    "ImportError": (
        MessageRule(
            pattern=re.compile(
                r"cannot import name '([^']+)' from partially initialized module '([^']+)'"
            ),
            likely_cause=(
                "A circular import prevented '{0}' from being defined before "
                "module '{1}' was imported."
            ),
            suggested_fix=(
                "Break the circular dependency by extracting shared code into a "
                "third module or deferring one import inside a function."
            ),
        ),
        MessageRule(
            pattern=re.compile(r"cannot import name '([^']+)' from '([^']+)'"),
            likely_cause=(
                "Symbol '{0}' is not defined or exported in '{1}', possibly due "
                "to a typo, version difference, or shadowed module."
            ),
            suggested_fix=(
                "Verify '{0}' exists in '{1}' and check the module path and "
                "installed package version."
            ),
        ),
    ),
    "SyntaxError": (
        MessageRule(
            pattern=re.compile(r"expected ':'"),
            likely_cause=(
                "A compound statement header (such as if, for, while, def, or "
                "class) is likely missing its trailing colon ':'."
            ),
            suggested_fix=(
                "Add the missing ':' at the end of the statement header."
            ),
        ),
        MessageRule(
            pattern=re.compile(
                r"unterminated string literal|EOL while scanning string literal"
            ),
            likely_cause=(
                "A string literal is missing its closing quotation mark or spans "
                "a newline without triple quotes."
            ),
            suggested_fix=(
                "Add the matching closing quote or use triple quotes for a "
                "multiline string."
            ),
        ),
        MessageRule(
            pattern=re.compile(r"was never closed|unexpected EOF while parsing"),
            likely_cause=(
                "An opening parenthesis '(', bracket '[', or brace '{{' was not "
                "closed before the end of the statement or file."
            ),
            suggested_fix=(
                "Check the failing line and preceding lines for unclosed "
                "brackets, parentheses, or braces."
            ),
        ),
        MessageRule(
            pattern=re.compile(r"cannot assign to"),
            likely_cause=(
                "Using assignment '=' on a literal or invalid target, or "
                "accidentally using '=' instead of comparison '=='."
            ),
            suggested_fix=(
                "Replace '=' with '==' if comparing values, or assign to a valid "
                "variable name."
            ),
        ),
        MessageRule(
            pattern=re.compile(r"invalid syntax"),
            likely_cause=(
                "Invalid Python syntax at or immediately before the reported "
                "location (such as a missing colon, mismatched delimiter, or '=' "
                "used in place of '==')."
            ),
            suggested_fix=(
                "Check both the flagged line and the previous line for missing "
                "colons, unclosed delimiters, or misplaced keywords."
            ),
        ),
    ),
}


def _format_rule_text(template: str, groups: tuple[str, ...]) -> str:
    if not groups:
        return template
    try:
        return template.format(*groups)
    except (IndexError, KeyError):
        return template


def diagnose(parsed: ParsedTraceback, category: str) -> AnalysisResult:
    """Produce a structured diagnostic ``AnalysisResult`` from parsed traceback data."""
    notes: list[str] = []
    if parsed.is_chained:
        notes.append(
            "Chained traceback detected; diagnosis focuses on the final exception."
        )

    # Case 1: No exception could be extracted from input.
    if parsed.exception_type is None:
        notes.append(
            "No recognizable Python exception line or traceback structure was found."
        )
        return AnalysisResult(
            exception_type=None,
            exception_category=UNKNOWN_CATEGORY,
            exception_message=parsed.exception_message,
            filename=parsed.filename,
            line_number=parsed.line_number,
            source_line=parsed.source_line,
            explanation=(
                "Insufficient evidence to classify the error because the input "
                "does not contain an identifiable Python exception."
            ),
            likely_cause=(
                "Undetermined: the input may be empty, truncated, malformed, or "
                "not a standard Python traceback."
            ),
            suggested_fix=(
                "Provide the complete Python traceback including the final "
                "exception line (for example, 'TypeError: ...')."
            ),
            confidence="low",
            analysis_status="insufficient_evidence",
            final_exception_line=parsed.final_exception_line,
            function_name=parsed.function_name,
            is_chained=parsed.is_chained,
            evidence_notes=tuple(notes),
        )

    has_location = parsed.filename is not None and parsed.line_number is not None
    if not has_location:
        notes.append(
            "Filename or line number is missing from the traceback; location "
            "context is limited."
        )

    # Case 2: Exception type is outside the supported knowledge base.
    if category == UNKNOWN_CATEGORY or category not in _BASE_DIAGNOSTICS:
        notes.append(
            f"Exception type '{parsed.exception_type}' is not in the built-in "
            "deterministic rule set."
        )
        if not parsed.exception_message:
            notes.append("No exception message was provided.")
        return AnalysisResult(
            exception_type=parsed.exception_type,
            exception_category=UNKNOWN_CATEGORY,
            exception_message=parsed.exception_message,
            filename=parsed.filename,
            line_number=parsed.line_number,
            source_line=parsed.source_line,
            explanation=(
                f"'{parsed.exception_type}' is not covered by the built-in "
                "diagnostic rules, so only general guidance can be offered."
            ),
            likely_cause=(
                "Uncertain from static rules alone; inspect the exception message "
                "and the failing frame context for domain- or library-specific details."
            ),
            suggested_fix=(
                "Review the exception message, inspect variable state at the "
                "failing line, and consult the documentation for the module or "
                f"library raising '{parsed.exception_type}'."
            ),
            confidence="low",
            analysis_status="partial",
            final_exception_line=parsed.final_exception_line,
            function_name=parsed.function_name,
            is_chained=parsed.is_chained,
            evidence_notes=tuple(notes),
        )

    # Case 3: Supported exception category.
    base_entry = _BASE_DIAGNOSTICS[category]
    message = parsed.exception_message or ""

    if not message.strip():
        notes.append(
            "No exception message was provided; specific root cause cannot be narrowed down."
        )
        return AnalysisResult(
            exception_type=parsed.exception_type,
            exception_category=category,
            exception_message=parsed.exception_message,
            filename=parsed.filename,
            line_number=parsed.line_number,
            source_line=parsed.source_line,
            explanation=base_entry.explanation,
            likely_cause=(
                f"Insufficient message evidence to narrow down this {category}. "
                f"{base_entry.default_likely_cause}"
            ),
            suggested_fix=base_entry.default_suggested_fix,
            confidence="low",
            analysis_status="insufficient_evidence",
            final_exception_line=parsed.final_exception_line,
            function_name=parsed.function_name,
            is_chained=parsed.is_chained,
            evidence_notes=tuple(notes),
        )

    for rule in _MESSAGE_RULES.get(category, ()):
        match = rule.pattern.search(message)
        if match:
            groups = tuple(group for group in match.groups())
            likely_cause = _format_rule_text(rule.likely_cause, groups)
            suggested_fix = _format_rule_text(rule.suggested_fix, groups)
            confidence = "high" if has_location else "medium"
            status = "complete" if has_location else "partial"
            return AnalysisResult(
                exception_type=parsed.exception_type,
                exception_category=category,
                exception_message=parsed.exception_message,
                filename=parsed.filename,
                line_number=parsed.line_number,
                source_line=parsed.source_line,
                explanation=base_entry.explanation,
                likely_cause=likely_cause,
                suggested_fix=suggested_fix,
                confidence=confidence,
                analysis_status=status,
                final_exception_line=parsed.final_exception_line,
                function_name=parsed.function_name,
                is_chained=parsed.is_chained,
                evidence_notes=tuple(notes),
            )

    notes.append(
        "The exception message did not match a specific sub-pattern; general "
        "category guidance is shown."
    )
    return AnalysisResult(
        exception_type=parsed.exception_type,
        exception_category=category,
        exception_message=parsed.exception_message,
        filename=parsed.filename,
        line_number=parsed.line_number,
        source_line=parsed.source_line,
        explanation=base_entry.explanation,
        likely_cause=base_entry.default_likely_cause,
        suggested_fix=base_entry.default_suggested_fix,
        confidence="medium" if has_location else "low",
        analysis_status="partial",
        final_exception_line=parsed.final_exception_line,
        function_name=parsed.function_name,
        is_chained=parsed.is_chained,
        evidence_notes=tuple(notes),
    )
