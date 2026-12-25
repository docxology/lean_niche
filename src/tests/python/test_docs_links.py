"""Tests for relative documentation link validation."""

from pathlib import Path

from src.python.utils.docs_links import check_docs_links, check_markdown_links

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_repository_docs_have_no_broken_relative_links():
    broken = check_docs_links(REPO_ROOT / "docs")
    assert broken == []


def test_broken_relative_link_is_reported(tmp_path):
    (tmp_path / "index.md").write_text("See [missing](nested/missing.md)\n")
    broken = check_docs_links(tmp_path)
    assert len(broken) == 1
    assert broken[0][1] == "nested/missing.md"


def test_remote_anchor_and_code_links_are_ignored(tmp_path):
    (tmp_path / "target.md").write_text("ok\n")
    (tmp_path / "index.md").write_text(
        "[web](https://example.com)\n"
        "[anchor](#section)\n"
        "[local](target.md#L1)\n"
        "```\n[ignored](missing.md)\n```\n"
    )
    assert check_docs_links(tmp_path) == []
