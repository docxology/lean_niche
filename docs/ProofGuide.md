# Develop and check a proof

Start with the [pinned Lean build](deployment.md#lean-library-and-executables).
The [exact statistics module](../src/lean/LeanNiche/ExactStatistics.lean)
defines `Sample` over `Rat`, Lean's rational number type. A sample of size one
with sole value `x` has mean `x`. The theorem
`LeanNiche.ExactStatistics.sample_mean_singleton` states that identity for
arbitrary rational `x`.

Read and check the module from the checkout root:

```sh
lake env lean src/lean/LeanNiche/ExactStatistics.lean
```

The theorem statement says what the equality holds over. The `by` block is
its proof. The two `#print axioms` commands show the dependencies of the
singleton-mean and interval-order theorems. Compare them with the
[allowlist used for runtime evidence](exact-models.md#runtime-evidence).

The [Lean regression suite](../src/tests/lean/TestSuite.lean) shows how to
import `LeanNiche` and reuse `sample_mean_singleton` in another statement.
Its executable assertions also check finite Float division, means, and
vector addition for specific inputs. The
[Float counterexamples](../FloatCounterexamples.lean) show where rounding,
overflow, and NaN change the result. See the [exact-model guide](exact-models.md)
for the mathematical boundary.
