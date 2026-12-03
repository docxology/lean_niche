/-! Entry point for the LeanNiche command-line guide. -/

def main : IO Unit := do
  IO.println "LeanNiche — Lean 4 research project"
  IO.println "  lake --wfail build       Build the public library and executables"
  IO.println "  lake exe test_suite      Run executable regression assertions"
  IO.println "See docs/exact-models.md for exact rational proofs and Float computations."
  IO.println "See src/lean/README.md for separately maintained proof drafts."
