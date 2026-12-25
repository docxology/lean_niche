"""Relative-link validation for the documentation tree."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, List, Tuple
from urllib.parse import unquote

__all__ = ["check_docs_links", "check_markdown_links"]

_LINK_PATTERN = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_FENCE_PATTERN = re.compile(r"```.*?```|~~~.*?~~~", re.DOTALL)
_SKIPPED_PREFIXES = ("http://", "https://", "mailto:", "tel:", "#")


def check_markdown_links(
    markdown_files: Iterable[Path], root: Path | None = None
) -> List[Tuple[Path, str]]:
    """Return ``(file, target)`` pairs for relative links that do not resolve."""
    broken: List[Tuple[Path, str]] = []
    for markdown_file in markdown_files:
        text = markdown_file.read_text(encoding="utf-8", errors="ignore")
        text = _FENCE_PATTERN.sub("", text)
        for match in _LINK_PATTERN.finditer(text):
            target = match.group(1)
            if target.startswith(_SKIPPED_PREFIXES):
                continue
            path_part = unquote(target.split("#", 1)[0]).split("?", 1)[0]
            if not path_part:
                continue
            resolved = (markdown_file.parent / path_part).resolve()
            if not resolved.exists():
                broken.append((markdown_file, target))
    return broken


def check_docs_links(docs_root: Path) -> List[Tuple[Path, str]]:
    """Validate every relative Markdown link under ``docs_root``."""
    docs_root = Path(docs_root)
    markdown_files = sorted(docs_root.rglob("*.md"))
    return check_markdown_links(markdown_files, root=docs_root)
