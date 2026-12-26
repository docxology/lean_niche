# Getting started

LeanNiche checks exact rational vector and statistics identities in Lean 4 and runs executable regression cases for floating-point computations, with Python utilities for running Lean, collecting proof evidence, numerical analysis, and visualization.

## Install and run local checks

```bash
pip install -e .
lake build
```

## Verification

```bash
python -m pytest -q
lake --wfail build && lake exe test_suite
```

Inspect [../verification.md](../verification.md) for what each check proves and
[../repository-standard.md](../repository-standard.md) for the repository
contract. See [../README.md](../README.md) for the documentation front door.
