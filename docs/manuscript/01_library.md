# Library and exact models

LeanNiche's Lake manifest has no external packages. Its Lean 4.35.0 toolchain
checks `LeanNiche`, the `lean_niche` executable, and the `test_suite`
executable. The public library follows the imports in `src/lean/LeanNiche.lean`.
Lean supplies the language and proof-checking framework [@lean4; @tpil].
[Build targets](https://github.com/docxology/lean_niche/blob/cb45a6957b787ea01e7a257805aeaf976573701d/lakefile.toml)
· [Public imports](https://github.com/docxology/lean_niche/blob/cb45a6957b787ea01e7a257805aeaf976573701d/src/lean/LeanNiche.lean)

`ExactLinearAlgebra` models a vector of dimension `n` as a function from
`Fin n` to `Rat`. Its five theorems cover addition with zero, commutativity and
associativity of addition, distribution of scalar multiplication over vector
addition, and composition of scalars. `ExactStatistics.sample_mean_singleton`
checks the mean of a sample with one rational value.
`ExactStatistics.confidence_interval_order` checks the order alternatives for
the given rational endpoints. Both modules print theorem dependencies with
`#print axioms`.
[Exact linear algebra](https://github.com/docxology/lean_niche/blob/cb45a6957b787ea01e7a257805aeaf976573701d/src/lean/LeanNiche/ExactLinearAlgebra.lean)
· [Exact statistics](https://github.com/docxology/lean_niche/blob/cb45a6957b787ea01e7a257805aeaf976573701d/src/lean/LeanNiche/ExactStatistics.lean)

The `test_suite` executable uses two of the exact theorems and checks specific
Float operations. The separate Float witness file evaluates rounding,
overflow, and NaN comparisons. In the rounding case, different groupings of
the same three operands yield `1.0` and `0.0`. An exact rational theorem
applies to the types and assumptions in its statement.
[Native regression source](https://github.com/docxology/lean_niche/blob/cb45a6957b787ea01e7a257805aeaf976573701d/src/tests/lean/TestSuite.lean)
· [Float witnesses](https://github.com/docxology/lean_niche/blob/cb45a6957b787ea01e7a257805aeaf976573701d/FloatCounterexamples.lean)
