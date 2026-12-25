#!/usr/bin/env python3
"""Check relative Markdown links under docs/."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.python.utils.docs_links import check_docs_links  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Check relative links in Markdown docs")
    parser.add_argument("--docs-root", default=str(REPO_ROOT / "docs"))
    args = parser.parse_args()

    broken = check_docs_links(Path(args.docs_root))
    for markdown_file, target in broken:
        print(f"Broken link: {markdown_file}: {target}")
    if broken:
        print(f"{len(broken)} broken relative link(s) found")
        return 1
    print("All relative documentation links resolve")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
