# GitHub Actions Workflows

**Layout**: ci.yml, lean-dashboard.yml, lean-health-monitor.yml, lean-realness-check.yml, lean-verification-summary.yml, lean-verification.yml, lean_action_ci.yml, scheduled-lean-verification.yml
**Primary CI**: ci.yml for main build/test pipeline
**Lean verification**: Multiple specialized workflows for proof checking
**Monitoring**: Health and dashboard workflows
**Scheduling**: Automated verification runs

Use `gh workflow list --all --repo docxology/lean_niche` to see the state of
each workflow, including manually disabled definitions. The
[workflow history](../../docs/development.md#hosted-workflow-history) records
the earlier Lean CI run. Follow the [local setup guide](../../docs/deployment.md)
to check the current checkout.
