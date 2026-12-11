# Day 4: Python Error Analyser

A deterministic, rule-based Python traceback diagnostic tool that parses Python stack traces, classifies exceptions, identifies likely causes from a curated rule base, and suggests actionable fixes.

> **Note:** This version uses deterministic, rule-based diagnosis built on Python's standard library rather than an LLM or external API.

## Project Overview

Debugging Python tracebacks often requires scanning nested stack frames and recalling subtle runtime failure modes. **Python Error Analyser** turns raw multiline tracebacks into structured, readable diagnostic reports (both terminal text and JSON) without executing any supplied code.

## Problem Statement

Developers—especially when triaging logs, CI failures, or unfamiliar libraries—spend unnecessary time translating cryptic exception messages into concrete next steps. A lightweight, offline, deterministic engine provides immediate first-pass triage with honest confidence indicators and zero external runtime dependencies.

## Features

- **Safe Traceback Parsing**: Extracts exception type, message, source filename, line number, function name, source line, and chained-exception status without executing user code.
- **Chained Traceback Support**: Focuses on the final exception as the primary error when `During handling of the above exception...` or `The above exception was the direct cause...` markers are present.
- **Exception Classification**: Categorizes 11 common Python exceptions and maps unrecognized types to `UnknownError`.
- **Rule-Based Diagnostic Knowledge Base**: Matches specific exception message patterns to practical explanations, likely causes, and suggested fixes, while clearly communicating uncertainty when evidence is incomplete.
- **Typed Data Models**: Immutable `ParsedTraceback` and `AnalysisResult` dataclasses with clean `.to_dict()` serialization.
- **Dual Reporting Formats**: Human-readable terminal reports and structured JSON output.
- **Flexible CLI**: Supports file input (`file` or `--file`), piped `stdin`, and interactive multiline input (`--interactive`).

## Architecture

The project separates parsing, classification, diagnosis, formatting, and CLI orchestration into focused single-responsibility modules:

1. `models.py` — Typed `ParsedTraceback` and `AnalysisResult` dataclasses.
2. `parser.py` — Regex- and structure-based extraction of frames, source lines, caret filtering, chained-traceback splitting, and final exception lines.
3. `classifier.py` — Maps parsed exception names to supported categories or `UnknownError`.
4. `diagnostics.py` — Deterministic rule engine matching categories and message patterns to explanations, likely causes, suggested fixes, confidence levels, and `analysis_status`.
5. `reporter.py` — Renders `AnalysisResult` into terminal text or formatted JSON.
6. `cli.py` & `main.py` — Argument parsing, file/stdin/interactive reading, and explicit error handling.

## Folder Structure

```text
day-04-python-error-analyzer/
├── src/
│   └── error_analyzer/
│       ├── __init__.py
│       ├── models.py
│       ├── parser.py
│       ├── classifier.py
│       ├── diagnostics.py
│       ├── reporter.py
│       └── cli.py
├── tests/
│   ├── test_parser.py
│   ├── test_classifier.py
│   ├── test_diagnostics.py
│   └── test_reporter.py
├── examples/
│   └── sample_tracebacks.txt
├── main.py
├── requirements.txt
└── README.md
```

## Supported Exceptions

- `TypeError`
- `ValueError`
- `NameError`
- `AttributeError`
- `IndexError`
- `KeyError`
- `ZeroDivisionError`
- `FileNotFoundError`
- `ModuleNotFoundError`
- `ImportError`
- `SyntaxError`

Unrecognized or custom exception types are classified as `UnknownError`.

## Installation and Execution

The application runs strictly on the Python standard library (Python 3.10+ recommended). `pytest` is only required for running the test suite.

```bash
cd day-04-python-error-analyzer
pip install -r requirements.txt
```

## CLI Usage Examples

Analyze a traceback from a file:

```bash
python main.py examples/sample_tracebacks.txt
```

Using the `--file` flag and JSON output:

```bash
python main.py --file examples/sample_tracebacks.txt --json
```

Read a traceback from standard input:

```bash
type examples\sample_tracebacks.txt | python main.py
```

Enter a traceback interactively (press Enter twice on blank lines or EOF when done):

```bash
python main.py --interactive
```

## Sample Input and Output

**Sample input (`examples/sample_tracebacks.txt`):**

```text
Traceback (most recent call last):
  File "app.py", line 10, in <module>
    print(user["name"])
TypeError: 'NoneType' object is not subscriptable
```

**Terminal output:**

```text
Python Error Analysis Report
============================
Status          : complete
Exception       : TypeError
Category        : TypeError
Message         : 'NoneType' object is not subscriptable
File            : app.py
Line            : 10
Function        : <module>
Source Line     : print(user["name"])
Confidence      : high

Explanation:
  A TypeError occurs when an operation, operator, or function is applied to an object of an incompatible or unexpected type.

Likely Cause:
  Attempting to use subscription (indexing or key lookup) on a None value, likely because a function returned None or a variable was not populated.

Suggested Fix:
  Check whether the variable is None before accessing an item, and trace why the preceding assignment or function returned None.
```

**JSON output (`--json`):**

```json
{
  "exception_type": "TypeError",
  "exception_category": "TypeError",
  "exception_message": "'NoneType' object is not subscriptable",
  "filename": "app.py",
  "line_number": 10,
  "source_line": "print(user[\"name\"])",
  "explanation": "A TypeError occurs when an operation, operator, or function is applied to an object of an incompatible or unexpected type.",
  "likely_cause": "Attempting to use subscription (indexing or key lookup) on a None value, likely because a function returned None or a variable was not populated.",
  "suggested_fix": "Check whether the variable is None before accessing an item, and trace why the preceding assignment or function returned None.",
  "confidence": "high",
  "analysis_status": "complete",
  "final_exception_line": "TypeError: 'NoneType' object is not subscriptable",
  "function_name": "<module>",
  "is_chained": false,
  "evidence_notes": []
}
```

## Testing Instructions

Run the full pytest suite from `day-04-python-error-analyzer`:

```bash
pytest -v
```

## Limitations

- Uses deterministic pattern matching over traceback text only; it does not inspect project source files, variable values, or runtime state.
- Only the 11 core exception types have specialized diagnostic rules; other built-in or third-party exceptions receive generic `UnknownError` guidance.
- Deeply customized or heavily reformatted log wrappers around tracebacks may reduce extraction accuracy.
- Because static tracebacks lack runtime context, identified causes represent likely hypotheses rather than guaranteed root causes.

## Future AI Enhancement Possibilities

- **AST & Source Context Inspection**: Safely read surrounding lines of the referenced source file (when available locally) to enrich static diagnosis.
- **Hybrid LLM Escalation**: Route `UnknownError` or `partial` / `insufficient_evidence` cases to an optional LLM adapter while keeping deterministic rules as a fast, verifiable baseline.
- **Patch Suggestion Generation**: Generate minimal diff candidates when local source context is available.
- **IDE / CI Integration**: Emit SARIF or GitHub Actions annotations alongside terminal and JSON reports.
