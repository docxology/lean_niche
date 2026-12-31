# Maintain LeanNiche

Read the [repository guide](../AGENTS.md) before editing. Verify changes using
the [Lean and Python checks](deployment.md) and keep proof statements attached
to the source and compiler evidence for the revision checked. If a toolchain
or Python dependency changes, rerun the strict build, native controls, and
both Python test routes using the proposed pins.

Run `make docs` to generate source-file and line counts in
`outputs/documentation/code_metrics.md`. The count is an inventory of source
text. The maintained documentation index and examples are authored under
`docs/`.

See [Documentation tools](verification.md#documentation-tools) to verify the
optional Sphinx environment on Python 3.13 or newer.

## Hosted workflow history

The latest completed full Lean CI run at the December 3, 2026 review was
[November 19 on `2b7209da`](https://github.com/docxology/lean_niche/actions/runs/44608400106).
It used the pinned Lean toolchain and the workflow's Python 3.11 pip installation.
At the review, the eight repository-authored workflows were disabled. Check
live status with `gh workflow list --all --repo docxology/lean_niche`. GitHub
also listed three active platform workflows for Dependabot Updates, the
Dependency Graph, and CodeQL. Treat hosted Lean results as evidence for
the commit and environment shown on the run. Use the Python 3.13 lockfile
route in the [local setup guide](deployment.md) to verify a current checkout.

The [historical documentation](archive/README.md) and
[retained output tree](../outputs/README.md) record earlier work.
