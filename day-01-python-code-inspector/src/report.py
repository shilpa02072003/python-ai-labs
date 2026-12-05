from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def format_report(analysis: dict[str, Any]) -> str:
    """Serialize an analysis dictionary into a pretty-printed JSON string."""
    return json.dumps(analysis, indent=2)


def format_summary(analysis: dict[str, Any]) -> str:
    """Format an analysis dictionary into a neat human-readable text summary."""
    lines = [
        "=== Python Code Inspector ===",
        f"File      : {analysis['file']}",
        f"Status    : {analysis['status']}",
        f"Lines     : {analysis['line_count']}",
    ]

    if analysis["status"] == "error" and analysis.get("syntax_error"):
        err = analysis["syntax_error"]
        lines.append(
            f"Error     : Line {err['line']}, Col {err['offset']} - {err['message']}"
        )
        return "\n".join(lines)

    imports = ", ".join(analysis["imports"]) or "None"
    functions = ", ".join(analysis["functions"]) or "None"
    lines.append(f"Imports   : {imports}")
    lines.append(f"Functions : {functions}")

    classes = analysis["classes"]
    if not classes:
        lines.append("Classes   : None")
    else:
        lines.append("Classes   :")
        for cls in classes:
            methods = ", ".join(cls["methods"]) or "None"
            lines.append(f"  - {cls['name']} (methods: {methods})")

    return "\n".join(lines)


def build_output_path(
    source_path: str | Path, output_dir: str | Path = "output"
) -> Path:
    """Build a default report file path inside output_dir for a source file."""
    source = Path(source_path)
    return Path(output_dir) / f"{source.stem}_report.json"


def save_report(analysis: dict[str, Any], output_path: str | Path) -> Path:
    """Write the JSON analysis report to disk, creating parent folders if needed."""
    target = Path(output_path)

    if target.exists() and target.is_dir():
        raise IsADirectoryError(
            f"Output path must be a file, got directory: {target}"
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(format_report(analysis) + "\n", encoding="utf-8")
    return target
