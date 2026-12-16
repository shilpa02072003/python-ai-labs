"""Safe, deterministic discovery and loading of local documentation files."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterable
from pathlib import Path

from doc_assistant.exceptions import DocumentLoadError
from doc_assistant.models import Document

DEFAULT_ALLOWED_EXTENSIONS: tuple[str, ...] = (".md", ".txt")
DEFAULT_EXCLUDED_DIRS: tuple[str, ...] = (
    ".git",
    "__pycache__",
    ".pytest_cache",
    "storage",
)
DEFAULT_EXCLUDED_SUFFIXES: tuple[str, ...] = (
    ".db",
    ".sqlite",
    ".sqlite3",
    ".db-wal",
    ".db-shm",
    ".db-journal",
)


class DocumentLoader:
    """Recursively discovers and reads UTF-8 Markdown and text documentation."""

    def __init__(
        self,
        allowed_extensions: Iterable[str] = DEFAULT_ALLOWED_EXTENSIONS,
        excluded_dirs: Iterable[str] = DEFAULT_EXCLUDED_DIRS,
        excluded_suffixes: Iterable[str] = DEFAULT_EXCLUDED_SUFFIXES,
    ) -> None:
        self._allowed_extensions = tuple(ext.lower() for ext in allowed_extensions)
        self._excluded_dirs = set(excluded_dirs)
        self._excluded_suffixes = tuple(sfx.lower() for sfx in excluded_suffixes)

    def load_directory(self, root_dir: Path | str) -> list[Document]:
        """Discover and load supported documentation files inside ``root_dir``.

        Files are returned sorted deterministically by relative POSIX path.
        Empty or whitespace-only files are skipped. Any path escaping
        ``root_dir`` or unreadable/non-UTF-8 file raises ``DocumentLoadError``.
        """
        root_input = Path(root_dir)
        if not root_input.exists():
            raise DocumentLoadError(f"Source directory does not exist: {root_dir}")
        if not root_input.is_dir():
            raise DocumentLoadError(f"Source path is not a directory: {root_dir}")

        try:
            root_path = root_input.resolve(strict=True)
        except OSError as exc:
            raise DocumentLoadError(
                f"Unable to resolve source directory: {root_dir}"
            ) from exc

        discovered_files = self._discover_files(root_path)
        documents: list[Document] = []
        seen_resolved: set[Path] = set()

        for rel_posix, resolved_file in discovered_files:
            if resolved_file in seen_resolved:
                continue
            seen_resolved.add(resolved_file)

            content = self._read_utf8(resolved_file, rel_posix)
            if not content.strip():
                continue

            content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
            documents.append(
                Document(
                    source_path=rel_posix,
                    content=content,
                    content_hash=content_hash,
                )
            )

        return documents

    def _discover_files(self, root_path: Path) -> list[tuple[str, Path]]:
        candidates: list[tuple[str, Path]] = []

        for current_root, dir_names, file_names in os.walk(root_path, followlinks=False):
            current_path = Path(current_root)

            # Prune excluded directories deterministically before descending.
            valid_dirs: list[str] = []
            for dname in sorted(dir_names):
                if dname in self._excluded_dirs:
                    continue
                dir_candidate = current_path / dname
                if dir_candidate.is_symlink():
                    self._ensure_within_root(dir_candidate, root_path)
                    continue
                valid_dirs.append(dname)
            dir_names[:] = valid_dirs

            for fname in sorted(file_names):
                file_candidate = current_path / fname
                lower_name = fname.lower()
                if lower_name.endswith(self._excluded_suffixes):
                    continue
                if file_candidate.suffix.lower() not in self._allowed_extensions:
                    continue

                resolved_file = self._ensure_within_root(file_candidate, root_path)
                if not resolved_file.is_file():
                    continue

                rel_posix = resolved_file.relative_to(root_path).as_posix()
                candidates.append((rel_posix, resolved_file))

        candidates.sort(key=lambda item: item[0])
        return candidates

    @staticmethod
    def _ensure_within_root(candidate: Path, root_path: Path) -> Path:
        try:
            resolved = candidate.resolve(strict=True)
        except OSError as exc:
            raise DocumentLoadError(
                f"Unable to access path inside source directory: {candidate}"
            ) from exc

        if not resolved.is_relative_to(root_path):
            raise DocumentLoadError(
                f"Path escapes configured source directory: {candidate}"
            )
        return resolved

    @staticmethod
    def _read_utf8(file_path: Path, rel_posix: str) -> str:
        try:
            return file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise DocumentLoadError(
                f"File '{rel_posix}' is not valid UTF-8 text."
            ) from exc
        except OSError as exc:
            raise DocumentLoadError(
                f"Failed to read documentation file '{rel_posix}'."
            ) from exc
