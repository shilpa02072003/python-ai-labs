from __future__ import annotations

import ast
from pathlib import Path
from typing import Any


class CodeVisitor(ast.NodeVisitor):
    """AST visitor that collects imports, top-level functions, and classes."""

    def __init__(self) -> None:
        self.imports: list[str] = []
        self.functions: list[str] = []
        self.classes: list[dict[str, Any]] = []

    def _add_import(self, module_name: str) -> None:
        if module_name and module_name not in self.imports:
            self.imports.append(module_name)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._add_import(alias.name)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level > 0:
            prefix = "." * node.level
            module_name = f"{prefix}{node.module}" if node.module else prefix
        else:
            module_name = node.module or ""

        self._add_import(module_name)
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.functions.append(node.name)
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.functions.append(node.name)
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        methods = [
            item.name
            for item in node.body
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        self.classes.append({"name": node.name, "methods": methods})
        # Intentionally skip self.generic_visit(node) so class methods
        # are not also added to self.functions.


def analyze_source(source: str, file_label: str = "<string>") -> dict[str, Any]:
    """Analyze a Python source string and return a structured report dictionary."""
    line_count = len(source.splitlines())

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return {
            "file": file_label,
            "status": "error",
            "line_count": line_count,
            "imports": [],
            "functions": [],
            "classes": [],
            "syntax_error": {
                "message": exc.msg,
                "line": exc.lineno,
                "offset": exc.offset,
            },
        }

    visitor = CodeVisitor()
    visitor.visit(tree)

    return {
        "file": file_label,
        "status": "success",
        "line_count": line_count,
        "imports": visitor.imports,
        "functions": visitor.functions,
        "classes": visitor.classes,
        "syntax_error": None,
    }


def analyze_file(file_path: str | Path) -> dict[str, Any]:
    """Read a Python file from disk and analyze its source code."""
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if not path.is_file():
        raise IsADirectoryError(f"Expected a file, got directory or non-file: {path}")

    source = path.read_text(encoding="utf-8")
    return analyze_source(source, file_label=str(path))
