# Python Code Inspector

A lightweight static code analysis CLI tool built with Python's standard `ast` module. It safely parses Python source files without executing them and produces structured JSON reports summarizing imports, functions, classes, line counts, and syntax errors.

---

## Problem Statement

When reviewing unfamiliar Python files, onboarding onto a codebase, or building automated developer/AI tooling, you often need a quick, machine-readable overview of what a module defines and depends on—without importing or executing potentially unsafe code.

**Python Code Inspector** solves this by parsing source files into an Abstract Syntax Tree (AST) and exporting a consistent JSON report for both valid and malformed Python files.

---

## Features

- **Safe static parsing** using Python's built-in `ast` module (no code execution).
- **Line counting** across Windows and Unix line endings (empty files accurately report `0` lines).
- **Import detection** for `import ...`, `from ... import ...`, and relative imports (`from . import ...`), deduplicated in order of appearance.
- **Function & async function detection** (`def` and `async def`), including nested functions.
- **Class & method grouping**, keeping class methods nested under their parent class rather than mixing them into top-level functions.
- **Graceful error handling** for missing files, directory paths, non-UTF-8 files, and Python `SyntaxError`s (emitting a structured JSON error report with line and column offset).
- **Zero runtime dependencies** outside the Python standard library (`pytest` is used only for testing).

---

## Architecture

The application follows a 3-stage pipeline separating CLI I/O, AST analysis, and JSON serialization:

```text
[CLI Input] ──▶ src/main.py ──▶ src/analyzer.py ──▶ src/report.py ──▶ output/<name>_report.json
                (argparse &      (Path validation,    (JSON formatting
                 exit codes)      AST NodeVisitor)     & file writing)
```

### Project Structure

```text
day-01-python-code-inspector/
├── output/                  # Generated JSON analysis reports
├── sample/
│   └── example.py           # Sample Python file for testing the CLI
├── src/
│   ├── __init__.py
│   ├── analyzer.py          # Core AST parsing via CodeVisitor(ast.NodeVisitor)
│   ├── main.py              # CLI entry point (argparse + error handling)
│   └── report.py            # JSON formatting and file output helpers
├── tests/
│   └── test_analyzer.py     # Pytest suite (positive, negative, and edge cases)
├── README.md
└── requirements.txt
```

### Module Responsibilities

| Module | Responsibility |
| --- | --- |
| `src/analyzer.py` | Defines `CodeVisitor(ast.NodeVisitor)`, `analyze_source()`, and `analyze_file()`. Validates paths, reads UTF-8 source text, counts lines, traverses the AST, and captures `SyntaxError` details. |
| `src/report.py` | Defines `format_report()`, `format_summary()`, `build_output_path()`, and `save_report()`. Formats both human-readable terminal summaries and indented JSON files safely. |
| `src/main.py` | Parses CLI arguments (`file_path`, optional `-o`/`--output`), coordinates analysis and JSON report saving, prints a clean text summary, and returns exit code `0` on success or `1` on errors. |

---

## Setup & Usage

### Prerequisites

- Python 3.10+ (verified on Python 3.14.7)
- `pytest>=7.0.0` (for running tests)

### Installation

```powershell
# Optional: create and activate a virtual environment
py -m venv .venv
.venv\Scripts\Activate.ps1

# Install test dependencies
py -m pip install -r requirements.txt
```

### Running the Inspector

Analyze the included sample file (saves to `output/example_report.json` by default):

```powershell
py src/main.py sample/example.py
```

Or run as a module and specify a custom output file:

```powershell
py -m src.main sample/example.py -o output/custom_report.json
```

**Exit codes:**
- `0` — File analyzed successfully (`"status": "success"`).
- `1` — Invalid/unreadable file path, report write failure, or syntax error detected in the inspected file (`"status": "error"`).

---

## Sample Output

Running `py src/main.py sample/example.py` prints a human-readable summary in the terminal:

```text
=== Python Code Inspector ===
File      : sample\example.py
Status    : success
Lines     : 22
Imports   : os, pathlib
Functions : greet, calculate_sum
Classes   :
  - DataProcessor (methods: __init__, process)

Report saved to: output\example_report.json
```

And writes the structured JSON report to `output/example_report.json`:

```json
{
  "file": "sample\\example.py",
  "status": "success",
  "line_count": 22,
  "imports": [
    "os",
    "pathlib"
  ],
  "functions": [
    "greet",
    "calculate_sum"
  ],
  "classes": [
    {
      "name": "DataProcessor",
      "methods": [
        "__init__",
        "process"
      ]
    }
  ],
  "syntax_error": null
}
```

When a file contains a syntax error, the report preserves a consistent schema and records the error location:

```json
{
  "file": "broken.py",
  "status": "error",
  "line_count": 2,
  "imports": [],
  "functions": [],
  "classes": [],
  "syntax_error": {
    "message": "invalid syntax",
    "line": 1,
    "offset": 11
  }
}
```

---

## Testing

The test suite in `tests/test_analyzer.py` includes **16 tests** covering:
- **Positive cases:** valid modules (`import`, `from ... import ...`, `def`, `async def`, `class` methods), `sample/example.py`, JSON report creation, and CLI execution.
- **Negative cases:** syntax errors, missing files, directory paths, non-UTF-8 files, and CLI error exit codes.
- **Edge cases:** empty files, comments-only files, relative and duplicate imports, nested functions, and output filename generation.

Run the tests with:

```powershell
py -m pytest -v
```

---

## Limitations

- **Single-file scope:** Analyzes one Python file at a time; it does not recursively scan folders or resolve cross-file call graphs.
- **Class body traversal:** `CodeVisitor.visit_ClassDef` inspects `node.body` directly for methods and skips `generic_visit` so methods aren't double-counted as standalone functions. As a result, nested classes or imports written inside a class body are not collected.
- **Static syntax only:** Dynamic imports (such as `importlib.import_module()` or `__import__()`) are not detected, and type/runtime errors are not checked.
- **Encoding assumption:** Source files are expected to be UTF-8 encoded; binary or non-UTF-8 files raise `UnicodeDecodeError`, which the CLI reports gracefully.
