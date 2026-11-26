# DESIGN decisions

Each entry: the question, the options considered, the current choice, and what
would force a revisit. Mark unresolved ones as `OPEN`. When code depends on a
decision, reference the entry id in a comment.

---

## D1 — `DESIGN` How does an R `matrix` map to Python? `DECIDED`

R "matrix" covers several distinct things in lme4's input/output surface:

- a plain dense numeric `matrix` (e.g. a model matrix),
- an R sparse `Matrix` (`dgCMatrix`, etc.) from the `Matrix` package,
- a named `matrix` with dimnames (e.g. `VarCorr` output).

Options:

- **A. `numpy.ndarray`** — closest to dense R matrices; no names; requires us to
  carry dimnames separately if needed.
- **B. `pandas.DataFrame` / `polars.DataFrame`** — retains labels and types;
  heavier; ties the public API to a dataframe library.
- **C. our own small `Matrix` type** — full control, more code.

Considerations: R matrices are **column-major**; numpy is row-major by default
(see pitfall 2). Sparse R matrices have no zero-copy numpy equivalent without a
sparse library.

Current choice: **`numpy.ndarray`.** Decision (owner): numpy is the canonical
interchange form; `pandas`/`polars` users can convert to it themselves. Revisit
if/when this goes to production by checking how comparable Python libraries
(e.g. statsmodels) represent matrices at their public boundary.

## D2 — `DESIGN` How is an R `formula` represented? `DECIDED (provisional)`

The slice needs `Reaction ~ Days + (Days|Subject)`.

Options:

- **A. Python string** parsed by us (e.g. `"Reaction ~ Days + (Days|Subject)"`).
  Familiar to R users; we write/maintain a parser.
- **B. a builder DSL** (e.g. `y("Reaction") + fixed("Days") + random("Days", "Subject")`).
  Explicit, harder to mistype; verbose.
- **C. `lme4`-syntax string plus a separate helper** (e.g. `(1|g)` shortcuts).

Considerations: parsing formulas is a known source of the contrast/encoding
pitfalls (7). The minimal slice may hard-require a specific formula rather than
support the general syntax.

Current choice: **keep the R formula string and port R's validation/parsing
code**, rather than inventing a new DSL. Rationale (owner): R is the oracle, so
reusing its exact validation semantics is lower-risk than a bespoke system.
Open sub-question: whether a callable (lambda) form should also be accepted as a
Pythonic alternative — decide only if a concrete need appears, not now. For the
first slice the formula is effectively fixed; the parser is deferred.
Revisit before adding a second model shape.

## D3 — `DESIGN` How is an R named `list` (e.g. `VarCorr`) mapped? `DECIDED`

`VarCorr(m)` returns a nested named list with per-group variance/correlation
tables.

Options:

- **A. `dict`** — direct, no structure guarantees.
- **B. `dataclass`** / typed result object — self-documenting, stable names.
- **C. dataframe** — tabular display, awkward for nested structure.

Current choice: **typed dataclasses** (B). Decision (owner): an R named list maps
naturally to a dataclass; nested structures become lists of dataclasses.
Exact field names to be fixed by the first slice's result object.

## D4 — `DESIGN` Build/runtime dependencies for the numerics `DEFERRED (Eigen-only first)`

The R code depends on Eigen (dense) and R's bundled SuiteSparse/CHOLMOD (sparse
Cholesky). For a standalone package these are **not** currently on the system
(no system SuiteSparse, no scipy). PyPI/conda are reachable.

Options:

- **A. Vendor/link Eigen + SuiteSparse** at build time and port the C++ core,
  replacing `RcppEigen` includes with standalone headers.
- **B. Depend on `scipy`** for sparse linear algebra where possible, and avoid
  CHOLMOD-specific code.
- **C. Implement the needed sparse Cholesky ourselves** — rejected unless the
  above fail; large and risky.

Current choice: **defer; likely Eigen-only (B) for the first slice.**

Key finding from reading the source (details below): lme4 does **not** call
CHOLMOD for its math. It touches 5 CHOLMOD *types*, all reached through Eigen's
`CholmodDecomposition` wrapper. The only direct poke is `factorize_p` (a
rank-update factorization Eigen does not expose) in
`lme4CholmodDecomposition.h`. So CHOLMOD is an implementation detail of *how we
get a fast sparse Cholesky*, not a semantic requirement.

Plan: for the tiny `sleepstudy` slice, implement on **Eigen only** (its built-in
sparse Cholesky) and let the fixture test decide whether CHOLMOD's
ordering/pivoting actually matters at `1e-4`. If it passes, vendoring is
deferred. If it fails by a small margin accounted for by ordering, that *proves*
option A is needed, with numbers to justify the build complexity.

- Option A (vendor Eigen + SuiteSparse/CHOLMOD, static link): the only bit-for-bit
drop-in, but large build setup (~316 KB SuiteSparse source + Eigen) and long
compiles.
- Option B (Eigen only): lighter; risk is differing sparse-Cholesky ordering and
the missing `factorize_p` rank-update, which can shift the last digits and the
optimiser path.
- Option C (scipy): rejected as the core — scipy's sparse Cholesky *is* CHOLMOD
(via scikit-sparse), so it does not escape SuiteSparse or make the package
standalone. Temporary prototyping only.

No numerical code should hard-commit to CHOLMOD-specific calls until the slice
result is known.

## D5 — `DESIGN` Fixed vs general first slice `DECIDED`

Whether the first slice hard-codes `Reaction ~ Days + (Days|Subject)` on
`sleepstudy` ML, or immediately supports a general formula.

Current choice: **fixed first** (owner-confirmed). Widen only after the fixed
slice passes against the fixture. Revisit at the second model.