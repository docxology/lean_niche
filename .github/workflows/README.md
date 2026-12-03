# LeanNiche workflow definitions

[`ci.yml`](ci.yml) defines the full Lean and Python CI job.
[`lean-verification.yml`](lean-verification.yml),
[`lean_action_ci.yml`](lean_action_ci.yml), and
[`lean-realness-check.yml`](lean-realness-check.yml) define focused checks.
The other definitions cover scheduled verification, health monitoring, and
reports.

See [hosted workflow history](../../docs/development.md#hosted-workflow-history)
for the latest reviewed run and how to check live status. Use the
[local verification guide](../../docs/deployment.md) to check a current
checkout against the pinned Lean toolchain and Python lockfile.
