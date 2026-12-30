# Versioning and releases

The current development version is `2026.12.30`. Use a real calendar date
in `YYYY.MM.DD` form and add `.N` for another snapshot on the same day,
starting at `.1`. Keep leading zeros in source metadata. The installed Python
distribution and `uv.lock` use the normalized PEP 440 spelling. For example,
`2027.01.02` installs as `2027.1.2`.

Keep `pyproject.toml`, both Python and LaTeX utility version literals,
`CITATION.cff`, `codemeta.json` and the manuscript configuration in sync.
Put the planned heading immediately below `Unreleased` in the changelog.
Regenerate the lock with uv and run the [verification checks](../verification.md).
Leave the release date and DOI off development records.

The Lean library and Lake package keep their independent version `0.1.0`.
The [0.2.0 release notes](../releases/v0.2.0.md) and citation reference
retain the December 26, 2026 repository standards update. Keep historical
tags, dates and identifiers intact.

Before a release, refresh derived documentation, rerun the tests, add notes
under `docs/releases/` and verify the release metadata. Obtain maintainer
authorization before tagging.
