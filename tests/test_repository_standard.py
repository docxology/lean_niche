"""Repository-standard sanity tests for lean_niche."""

import ast
import json
import re
import tomllib
from datetime import date
from pathlib import Path

import yaml
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]


def test_required_docs_exist() -> None:
    for rel in (
        "docs/README.md",
        "docs/repository-standard.md",
        "docs/documentation-index.md",
        "docs/verification.md",
        "docs/manuscript/config.yaml",
        "docs/manuscript/references.bib",
        "docs/api/README.md",
    ):
        assert (ROOT / rel).is_file(), rel


def test_manuscript_sections_exist() -> None:
    text = (ROOT / "docs" / "manuscript" / "config.yaml").read_text(encoding="utf-8")
    assert "files:" in text


def test_development_metadata_and_release_history() -> None:
    def read(name: str) -> str:
        return (ROOT / name).read_text(encoding="utf-8")

    project = tomllib.loads(read("pyproject.toml"))["project"]
    version = project["version"]
    assert re.fullmatch(r"[0-9]{4}\.[0-9]{2}\.[0-9]{2}(?:\.[1-9][0-9]*)?", version)
    date.fromisoformat(version[:10].replace(".", "-"))
    packages = tomllib.loads(read("uv.lock"))["package"]
    (locked,) = [entry for entry in packages if entry["name"] == project["name"]]
    assert locked["version"] == str(Version(version))
    for name in ("src/python/__init__.py", "src/latex/__init__.py"):
        (assignment,) = [
            node for node in ast.parse(read(name)).body
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets)
        ]
        assert ast.literal_eval(assignment.value) == version

    citation = yaml.safe_load(read("CITATION.cff"))
    manuscript = yaml.safe_load(read("docs/manuscript/config.yaml"))
    code = json.loads(read("codemeta.json"))
    assert citation["version"] == code["version"] == manuscript["paper"]["version"] == version
    assert not {"doi", "date-released"}.intersection(citation)
    assert manuscript["publication"]["release_status"] == "unreleased"
    assert "doi" not in manuscript["publication"]
    old = next(ref for ref in citation["references"] if ref["version"] == "0.2.0")
    assert old["date-released"] == "2026-12-26"
    headings = re.findall(r"^## .+$", read("CHANGELOG.md"), re.MULTILINE)
    assert headings[:2] == ["## [Unreleased]", f"## [{version}] (planned)"]
    assert "## [0.2.0] - 2026-12-26" in headings
