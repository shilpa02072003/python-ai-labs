# Day 2: Python Code Quality Analyzer

A modular static code-quality CLI tool built with Python's built-in `ast` module and `pathlib`. It inspects Python source files without executing them and outputs a structured JSON report.

## Project Structure

```text
day-02-python-code-quality-analyzer/
├── src/
│   ├── __init__.py
│   ├── rules.py       # Pure AST quality rules (Q001–Q006) & Issue dataclass
│   ├── report.py      # Deterministic JSON report builder & file writer
│   └── analyzer.py    # File I/O, SyntaxError handling, rule orchestration & CLI
├── sample/
│   ├── good_code.py   # Clean example expected to produce 0 issues
│   └── poor_code.py   # Flawed example triggering Q001–Q006
├── tests/
│   └── test_analyzer.py
├── output/            # Generated JSON reports
├── requirements.txt
└── README.md
```

## Implemented Rules

| Rule ID | Severity | Description |
| --- | --- | --- |
| `Q001` | `warning` | Detects unused imports (`import` / `from ... import ...`). |
| `Q002` | `warning` | Detects unused function parameters. |
| `Q003` | `info` | Detects missing or blank function docstrings. |
| `Q004` | `warning` | Detects functions with more than 3 parameters. |
| `Q005` | `warning` | Detects functions longer than 20 lines. |
| `Q006` | `error` | Detects duplicate function or class names within the same lexical scope. |

## Usage

Run the analyzer on a Python file (prints a readable summary and saves JSON to `output/`):

```bash
python -m src.analyzer sample/poor_code.py
```

Print raw JSON to stdout or specify a custom output path:

```bash
python -m src.analyzer sample/poor_code.py --format json --output output/poor_code_report.json
```

Run the unit test suite:

```bash
pytest
```

## Sample JSON Report

```json
{
  "filename": "sample/poor_code.py",
  "total_issues": 8,
  "issues": [
    {
      "rule_id": "Q001",
      "severity": "warning",
      "line": 3,
      "message": "Unused import 'json'.",
      "suggestion": "Remove unused import 'json' or use 'json'."
    }
  ]
}
```

## Known Limitations & False-Positive Possibilities

Because this analyzer relies purely on single-file syntactic AST inspection (never importing or executing code), the following limitations apply:

1. **String-based / forward-reference type annotations (`Q001`):**
   An import used exclusively inside a quoted annotation (e.g., `x: "MyModel"`) appears as an `ast.Constant` string rather than an `ast.Name` load, which can trigger a false-positive `Q001`.
2. **Re-exports and `__all__` (`Q001`):**
   A package `__init__.py` may import symbols solely to re-export them (or list them as strings in `__all__`). Without cross-file or `__all__` string evaluation, `Q001` may flag those imports as unused.
3. **Side-effect imports and wildcard imports (`Q001`):**
   Imports executed purely for registration side effects (e.g., `import plugins.handlers`) look unused in AST. Conversely, `from mod import *` is intentionally skipped because bound names cannot be statically enumerated without resolving external modules.
4. **Dynamic name lookups (`Q001`, `Q002`):**
   Access via `locals()`, `globals()`, `eval()`, or `exec()` is opaque to static AST checks and can cause false positives.
5. **Callback / framework signatures & `*args` / `**kwargs` (`Q002`, `Q004`):**
   - `Q002` skips `_`-prefixed parameters, `self`/`cls` on methods, and stub bodies (`pass`, `...`, `raise NotImplementedError`), but a framework callback requiring a specific parameter name without `_` may still be flagged.
   - `Q004` counts all explicit parameters in a signature (including `self`/`cls`, `*args`, and `**kwargs`). Methods with `self` plus 3 user parameters total 4 parameters and will trigger `Q004`.
6. **Conditional definitions (`Q006`):**
   Platform- or version-branched definitions inside `if sys.platform == ...: def foo(): ... else: def foo(): ...` share the same parent lexical scope in Python's AST (because `if`/`else` blocks do not create a new scope), so `Q006` will report the second branch as a duplicate name.
7. **Comments and blank lines (`Q005`):**
   `Q005` measures `end_lineno - lineno + 1`, so long docstrings, multi-line type signatures, or inline comments inside a function body count toward the 20-line limit.
