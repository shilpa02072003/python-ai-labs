from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analyzer import analyze_file, analyze_source
from src.main import main
from src.report import build_output_path, format_summary, save_report


# ---------------------------------------------------------------------------
# Positive tests
# ---------------------------------------------------------------------------


def test_analyze_source_valid_code() -> None:
    source = (
        "import os, sys as system\n"
        "from pathlib import Path\n\n"
        "def top_level():\n"
        "    return 1\n\n"
        "async def fetch_data():\n"
        "    return 2\n\n"
        "class Service:\n"
        "    def __init__(self):\n"
        "        pass\n"
        "    async def run(self):\n"
        "        pass\n"
    )

    result = analyze_source(source, file_label="demo.py")

    assert result["file"] == "demo.py"
    assert result["status"] == "success"
    assert result["line_count"] == 14
    assert result["imports"] == ["os", "sys", "pathlib"]
    assert result["functions"] == ["top_level", "fetch_data"]
    assert result["classes"] == [
        {"name": "Service", "methods": ["__init__", "run"]}
    ]
    assert result["syntax_error"] is None


def test_analyze_file_on_sample_example() -> None:
    sample_path = PROJECT_ROOT / "sample" / "example.py"
    result = analyze_file(sample_path)

    assert result["status"] == "success"
    assert result["line_count"] == 22
    assert result["imports"] == ["os", "pathlib"]
    assert result["functions"] == ["greet", "calculate_sum"]
    assert result["classes"] == [
        {"name": "DataProcessor", "methods": ["__init__", "process"]}
    ]
    assert result["syntax_error"] is None


def test_save_report_creates_valid_json(tmp_path: Path) -> None:
    sample_analysis = analyze_source("import math\n", file_label="calc.py")
    out_file = tmp_path / "nested" / "calc_report.json"

    saved_path = save_report(sample_analysis, out_file)

    assert saved_path == out_file
    assert saved_path.exists()
    loaded = json.loads(saved_path.read_text(encoding="utf-8"))
    assert loaded == sample_analysis


def test_cli_main_valid_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = tmp_path / "good.py"
    target.write_text("import json\ndef hello():\n    return 'hi'\n", encoding="utf-8")
    out_file = tmp_path / "reports" / "good_report.json"

    exit_code = main([str(target), "-o", str(out_file)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert out_file.exists()
    assert "=== Python Code Inspector ===" in captured.out
    assert "Imports   : json" in captured.out
    assert "Functions : hello" in captured.out
    assert "Report saved to:" in captured.out
    report_data = json.loads(out_file.read_text(encoding="utf-8"))
    assert report_data["status"] == "success"
    assert report_data["imports"] == ["json"]
    assert report_data["functions"] == ["hello"]


# ---------------------------------------------------------------------------
# Negative tests
# ---------------------------------------------------------------------------


def test_analyze_source_syntax_error() -> None:
    broken_source = "def broken(:\n    pass\n"
    result = analyze_source(broken_source, file_label="broken.py")

    assert result["file"] == "broken.py"
    assert result["status"] == "error"
    assert result["line_count"] == 2
    assert result["imports"] == []
    assert result["functions"] == []
    assert result["classes"] == []
    assert result["syntax_error"] is not None
    assert result["syntax_error"]["line"] == 1
    assert isinstance(result["syntax_error"]["message"], str)
    assert result["syntax_error"]["offset"] is not None


def test_analyze_file_missing_path(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.py"
    with pytest.raises(FileNotFoundError):
        analyze_file(missing)


def test_analyze_file_directory_path(tmp_path: Path) -> None:
    with pytest.raises(IsADirectoryError):
        analyze_file(tmp_path)


def test_analyze_file_invalid_utf8(tmp_path: Path) -> None:
    bad_file = tmp_path / "binary.py"
    bad_file.write_bytes(b"\xff\xfe\x00\x00")
    with pytest.raises(UnicodeDecodeError):
        analyze_file(bad_file)


def test_cli_main_missing_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    missing = tmp_path / "nope.py"
    exit_code = main([str(missing)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "Error:" in captured.err


def test_cli_main_syntax_error_still_writes_report(tmp_path: Path) -> None:
    broken = tmp_path / "bad.py"
    broken.write_text("class Broken\n    pass\n", encoding="utf-8")
    out_file = tmp_path / "bad_report.json"

    exit_code = main([str(broken), "--output", str(out_file)])

    assert exit_code == 1
    assert out_file.exists()
    report_data = json.loads(out_file.read_text(encoding="utf-8"))
    assert report_data["status"] == "error"
    assert report_data["syntax_error"]["line"] == 1


# ---------------------------------------------------------------------------
# Edge-case tests
# ---------------------------------------------------------------------------


def test_analyze_source_empty_file() -> None:
    result = analyze_source("", file_label="empty.py")

    assert result["status"] == "success"
    assert result["line_count"] == 0
    assert result["imports"] == []
    assert result["functions"] == []
    assert result["classes"] == []
    assert result["syntax_error"] is None


def test_analyze_source_comments_and_whitespace_only() -> None:
    source = "# header comment\n\n    # indented comment\n"
    result = analyze_source(source, file_label="comments.py")

    assert result["status"] == "success"
    assert result["line_count"] == 3
    assert result["imports"] == []
    assert result["functions"] == []
    assert result["classes"] == []


def test_analyze_source_relative_and_duplicate_imports() -> None:
    source = (
        "from . import utils\n"
        "from ..helpers import parse\n"
        "import os\n"
        "from os import path\n"
    )
    result = analyze_source(source, file_label="pkg/mod.py")

    assert result["status"] == "success"
    assert result["imports"] == [".", "..helpers", "os"]


def test_analyze_source_nested_function() -> None:
    source = (
        "def outer():\n"
        "    def inner():\n"
        "        return 42\n"
        "    return inner()\n"
    )
    result = analyze_source(source, file_label="nested.py")

    assert result["status"] == "success"
    assert result["functions"] == ["outer", "inner"]


def test_build_output_path_uses_source_stem() -> None:
    assert build_output_path("sample/example.py") == Path("output") / "example_report.json"


def test_format_summary_valid_and_empty_and_error() -> None:
    valid = analyze_source(
        "import os\ndef greet():\n    pass\nclass Box:\n    def open(self):\n        pass\n",
        file_label="box.py",
    )
    summary = format_summary(valid)
    assert "File      : box.py" in summary
    assert "Imports   : os" in summary
    assert "Functions : greet" in summary
    assert "  - Box (methods: open)" in summary

    empty = analyze_source("", file_label="empty.py")
    empty_summary = format_summary(empty)
    assert "Imports   : None" in empty_summary
    assert "Functions : None" in empty_summary
    assert "Classes   : None" in empty_summary

    broken = analyze_source("def bad(:\n    pass\n", file_label="broken.py")
    broken_summary = format_summary(broken)
    assert "Status    : error" in broken_summary
    assert "Error     : Line 1," in broken_summary
