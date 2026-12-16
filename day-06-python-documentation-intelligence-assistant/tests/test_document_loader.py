"""Tests for document discovery, loading, hashing, and path safety."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from doc_assistant.document_loader import DocumentLoader
from doc_assistant.exceptions import DocumentLoadError


def test_loads_supported_extensions_and_nested_paths_deterministically(tmp_path: Path) -> None:
    (tmp_path / "b_root.txt").write_text("Root text content", encoding="utf-8")
    nested = tmp_path / "guides" / "errors"
    nested.mkdir(parents=True)
    (nested / "a_exceptions.md").write_text("# Exceptions\nUse try/except.", encoding="utf-8")
    (tmp_path / "ignored.py").write_text("raise RuntimeError('should not run')", encoding="utf-8")
    (tmp_path / "doc_assistant.db").write_bytes(b"SQLite format 3\x00")
    storage_dir = tmp_path / "storage"
    storage_dir.mkdir()
    (storage_dir / "notes.md").write_text("Inside storage dir", encoding="utf-8")

    loader = DocumentLoader()
    docs = loader.load_directory(tmp_path)

    assert [doc.source_path for doc in docs] == [
        "b_root.txt",
        "guides/errors/a_exceptions.md",
    ]
    expected_hash = hashlib.sha256(b"Root text content").hexdigest()
    assert docs[0].content_hash == expected_hash
    assert docs[1].content == "# Exceptions\nUse try/except."


def test_ignores_empty_and_whitespace_only_files(tmp_path: Path) -> None:
    (tmp_path / "empty.md").write_text("", encoding="utf-8")
    (tmp_path / "spaces.txt").write_text("   \n\t  \n", encoding="utf-8")
    (tmp_path / "valid.md").write_text("Useful content.", encoding="utf-8")

    docs = DocumentLoader().load_directory(tmp_path)
    assert [doc.source_path for doc in docs] == ["valid.md"]


def test_invalid_utf8_encoding_raises_document_load_error(tmp_path: Path) -> None:
    (tmp_path / "broken.md").write_bytes(b"\xff\xfe\xfd\x80")

    with pytest.raises(DocumentLoadError, match="not valid UTF-8") as exc_info:
        DocumentLoader().load_directory(tmp_path)
    assert isinstance(exc_info.value.__cause__, UnicodeDecodeError)


def test_missing_or_non_directory_source_raises_error(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    with pytest.raises(DocumentLoadError, match="does not exist"):
        DocumentLoader().load_directory(missing)

    file_path = tmp_path / "single.md"
    file_path.write_text("hello", encoding="utf-8")
    with pytest.raises(DocumentLoadError, match="not a directory"):
        DocumentLoader().load_directory(file_path)


def test_rejects_paths_escaping_source_directory(tmp_path: Path) -> None:
    source_dir = tmp_path / "docs"
    source_dir.mkdir()
    outside_file = tmp_path / "secret.md"
    outside_file.write_text("outside secret", encoding="utf-8")

    with pytest.raises(DocumentLoadError, match="escapes configured source directory"):
        DocumentLoader._ensure_within_root(outside_file, source_dir.resolve())

    escape_link = source_dir / "escape.md"
    try:
        escape_link.symlink_to(outside_file)
    except OSError:
        # Windows without Developer Mode / symlink privilege skips OS symlink creation.
        return

    with pytest.raises(DocumentLoadError, match="escapes configured source directory"):
        DocumentLoader().load_directory(source_dir)


def test_does_not_execute_code_blocks_in_markdown(tmp_path: Path) -> None:
    marker = tmp_path / "executed.txt"
    doc_file = tmp_path / "code_example.md"
    doc_file.write_text(
        f"# Code Example\n```python\nfrom pathlib import Path\nPath({str(marker)!r}).write_text('pwned')\n```\n",
        encoding="utf-8",
    )

    docs = DocumentLoader().load_directory(tmp_path)
    assert len(docs) == 1
    assert not marker.exists()
