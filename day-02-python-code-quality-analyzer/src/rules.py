"""AST-based static code quality rules (Q001–Q006).

Each rule inspects a parsed ``ast.Module`` without executing any analyzed code
and returns a list of immutable ``Issue`` instances.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from typing import Callable, Literal

Severity = Literal["info", "warning", "error"]

MAX_PARAMETERS = 3
MAX_FUNCTION_LINES = 20

FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


@dataclass(frozen=True)
class Issue:
    """Represents a single code-quality finding produced by a rule."""

    rule_id: str
    severity: Severity
    line: int
    message: str
    suggestion: str

    def to_dict(self) -> dict[str, str | int]:
        """Serialize this issue into a JSON-compatible dictionary."""
        return asdict(self)


RuleFunc = Callable[[ast.Module], list[Issue]]


def check_unused_imports(tree: ast.Module) -> list[Issue]:
    """Q001: Detect imported names that are never loaded in the module."""
    used_names = _collect_loaded_names(tree)
    issues: list[Issue] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound_name = alias.asname if alias.asname else alias.name.split(".")[0]
                if bound_name not in used_names:
                    issues.append(
                        Issue(
                            rule_id="Q001",
                            severity="warning",
                            line=node.lineno,
                            message=f"Unused import '{bound_name}'.",
                            suggestion=f"Remove unused import '{alias.name}' or use '{bound_name}'.",
                        )
                    )
        elif isinstance(node, ast.ImportFrom):
            # __future__ imports alter compiler behavior rather than runtime bindings.
            if node.module == "__future__":
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                bound_name = alias.asname if alias.asname else alias.name
                if bound_name not in used_names:
                    module_label = node.module or ""
                    issues.append(
                        Issue(
                            rule_id="Q001",
                            severity="warning",
                            line=node.lineno,
                            message=f"Unused import '{bound_name}' from '{module_label}'.",
                            suggestion=f"Remove unused import '{alias.name}' from '{module_label}'.",
                        )
                    )

    return issues


def _collect_loaded_names(tree: ast.Module) -> set[str]:
    """Return all identifier names referenced in a load context."""
    loaded: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            loaded.add(node.id)
    return loaded


def check_unused_parameters(tree: ast.Module) -> list[Issue]:
    """Q002: Detect function parameters that are never read in the function body."""
    issues: list[Issue] = []
    visitor = _UnusedParameterVisitor(issues)
    visitor.visit(tree)
    return issues


class _UnusedParameterVisitor(ast.NodeVisitor):
    """Visits functions while tracking whether they belong directly to a class."""

    def __init__(self, issues: list[Issue]) -> None:
        self._issues = issues
        self._in_class_body = False

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        previous = self._in_class_body
        self._in_class_body = True
        for stmt in node.body:
            self.visit(stmt)
        self._in_class_body = previous

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._check_function(node, is_method=self._in_class_body)
        # Nested functions are standalone functions, not methods of the outer class.
        previous = self._in_class_body
        self._in_class_body = False
        for stmt in node.body:
            self.visit(stmt)
        self._in_class_body = previous

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._check_function(node, is_method=self._in_class_body)
        previous = self._in_class_body
        self._in_class_body = False
        for stmt in node.body:
            self.visit(stmt)
        self._in_class_body = previous

    def _check_function(self, node: FunctionNode, *, is_method: bool) -> None:
        if _is_stub_body(node.body):
            return

        param_names = _extract_parameter_names(node.args)
        used_names = _collect_body_loaded_names(node.body)

        for index, (param_name, param_line) in enumerate(param_names):
            if param_name.startswith("_"):
                continue
            if is_method and index == 0 and param_name in {"self", "cls"}:
                continue
            if param_name not in used_names:
                self._issues.append(
                    Issue(
                        rule_id="Q002",
                        severity="warning",
                        line=param_line,
                        message=f"Unused parameter '{param_name}' in function '{node.name}'.",
                        suggestion=(
                            f"Use '{param_name}' in '{node.name}', prefix it with '_', "
                            "or remove it from the signature."
                        ),
                    )
                )


def _extract_parameter_names(args: ast.arguments) -> list[tuple[str, int]]:
    """Return ordered (name, line) pairs for all parameters of a function."""
    all_args: list[ast.arg] = [
        *args.posonlyargs,
        *args.args,
        *args.kwonlyargs,
    ]
    if args.vararg is not None:
        all_args.append(args.vararg)
    if args.kwarg is not None:
        all_args.append(args.kwarg)
    return [(arg.arg, arg.lineno) for arg in all_args]


def _collect_body_loaded_names(body: list[ast.stmt]) -> set[str]:
    """Collect names loaded inside a function body, respecting nested parameter shadowing."""

    class _BodyNameCollector(ast.NodeVisitor):
        def __init__(self) -> None:
            self.names: set[str] = set()
            self._shadowed: list[set[str]] = []

        def _is_shadowed(self, name: str) -> bool:
            return any(name in scope for scope in self._shadowed)

        def visit_Name(self, node: ast.Name) -> None:
            if isinstance(node.ctx, ast.Load) and not self._is_shadowed(node.id):
                self.names.add(node.id)

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            nested_params = {name for name, _ in _extract_parameter_names(node.args)}
            self._shadowed.append(nested_params)
            for stmt in node.body:
                self.visit(stmt)
            self._shadowed.pop()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            nested_params = {name for name, _ in _extract_parameter_names(node.args)}
            self._shadowed.append(nested_params)
            for stmt in node.body:
                self.visit(stmt)
            self._shadowed.pop()

    collector = _BodyNameCollector()
    for stmt in body:
        collector.visit(stmt)
    return collector.names


def _is_stub_body(body: list[ast.stmt]) -> bool:
    """Return True for placeholder bodies (pass, ..., or raise NotImplementedError)."""
    stmts = list(body)
    if (
        stmts
        and isinstance(stmts[0], ast.Expr)
        and isinstance(stmts[0].value, ast.Constant)
        and isinstance(stmts[0].value.value, str)
    ):
        stmts = stmts[1:]

    if not stmts:
        return True
    if len(stmts) != 1:
        return False

    only = stmts[0]
    if isinstance(only, ast.Pass):
        return True
    if isinstance(only, ast.Expr) and isinstance(only.value, ast.Constant) and only.value.value is ...:
        return True
    if isinstance(only, ast.Raise) and isinstance(only.exc, ast.Call):
        func = only.exc.func
        if isinstance(func, ast.Name) and func.id == "NotImplementedError":
            return True
    if isinstance(only, ast.Raise) and isinstance(only.exc, ast.Name) and only.exc.id == "NotImplementedError":
        return True
    return False


def check_missing_docstrings(tree: ast.Module) -> list[Issue]:
    """Q003: Detect functions or methods that lack a non-empty docstring."""
    issues: list[Issue] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            docstring = ast.get_docstring(node)
            if not docstring or not docstring.strip():
                issues.append(
                    Issue(
                        rule_id="Q003",
                        severity="info",
                        line=node.lineno,
                        message=f"Function '{node.name}' is missing a docstring.",
                        suggestion=f"Add a concise docstring explaining what '{node.name}' does.",
                    )
                )
    return issues


def check_too_many_parameters(tree: ast.Module) -> list[Issue]:
    """Q004: Detect functions with more than MAX_PARAMETERS (3) parameters."""
    issues: list[Issue] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            params = _extract_parameter_names(node.args)
            param_count = len(params)
            if param_count > MAX_PARAMETERS:
                issues.append(
                    Issue(
                        rule_id="Q004",
                        severity="warning",
                        line=node.lineno,
                        message=(
                            f"Function '{node.name}' has {param_count} parameters "
                            f"(max {MAX_PARAMETERS})."
                        ),
                        suggestion=(
                            f"Group related parameters of '{node.name}' into a dataclass, "
                            "TypedDict, or configuration object."
                        ),
                    )
                )
    return issues


def check_function_length(tree: ast.Module) -> list[Issue]:
    """Q005: Detect functions longer than MAX_FUNCTION_LINES (20) lines."""
    issues: list[Issue] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.end_lineno is None:
                continue
            line_count = node.end_lineno - node.lineno + 1
            if line_count > MAX_FUNCTION_LINES:
                issues.append(
                    Issue(
                        rule_id="Q005",
                        severity="warning",
                        line=node.lineno,
                        message=(
                            f"Function '{node.name}' is {line_count} lines long "
                            f"(max {MAX_FUNCTION_LINES})."
                        ),
                        suggestion=(
                            f"Refactor '{node.name}' by extracting smaller, single-purpose "
                            "helper functions."
                        ),
                    )
                )
    return issues


def check_duplicate_names(tree: ast.Module) -> list[Issue]:
    """Q006: Detect duplicate function or class definitions in the same scope."""
    issues: list[Issue] = []
    visitor = _DuplicateNameVisitor(issues)
    visitor.visit(tree)
    return issues


class _DuplicateNameVisitor(ast.NodeVisitor):
    """Tracks symbol definitions per lexical scope to catch accidental redefinitions."""

    def __init__(self, issues: list[Issue]) -> None:
        self._issues = issues
        self._scopes: list[dict[str, tuple[str, int]]] = [{}]

    def _record_definition(self, name: str, kind: str, line: int) -> None:
        current_scope = self._scopes[-1]
        if name in current_scope:
            first_kind, first_line = current_scope[name]
            self._issues.append(
                Issue(
                    rule_id="Q006",
                    severity="error",
                    line=line,
                    message=(
                        f"Duplicate {kind} name '{name}' in the same scope "
                        f"(first defined as {first_kind} on line {first_line})."
                    ),
                    suggestion=f"Rename or merge the duplicate definition of '{name}'.",
                )
            )
        else:
            current_scope[name] = (kind, line)

    def _visit_scoped_body(self, body: list[ast.stmt]) -> None:
        self._scopes.append({})
        for stmt in body:
            self.visit(stmt)
        self._scopes.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._record_definition(node.name, "class", node.lineno)
        self._visit_scoped_body(node.body)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if not _is_allowed_redefinition(node):
            self._record_definition(node.name, "function", node.lineno)
        self._visit_scoped_body(node.body)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        if not _is_allowed_redefinition(node):
            self._record_definition(node.name, "function", node.lineno)
        self._visit_scoped_body(node.body)


def _is_allowed_redefinition(node: FunctionNode) -> bool:
    """Allow standard Python patterns that reuse a function name in one scope."""
    for decorator in node.decorator_list:
        if isinstance(decorator, ast.Name) and decorator.id == "overload":
            return True
        if isinstance(decorator, ast.Attribute):
            if decorator.attr == "overload":
                return True
            if decorator.attr in {"setter", "deleter"} and isinstance(decorator.value, ast.Name):
                if decorator.value.id == node.name:
                    return True
    return False


ALL_RULES: tuple[RuleFunc, ...] = (
    check_unused_imports,
    check_unused_parameters,
    check_missing_docstrings,
    check_too_many_parameters,
    check_function_length,
    check_duplicate_names,
)
