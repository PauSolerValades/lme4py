# DESIGN decisions

Each entry: the question, the options considered, the current choice, and what
would force a revisit. Mark unresolved ones as `OPEN`. When code depends on a
decision, reference the entry id in a comment.

---

## D1 — `DESIGN` How does an R `matrix` map to Python? `OPEN`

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

Current choice: **undecided.** Default leaning is `numpy.ndarray` for dense
numerics and to defer sparse support until a slice needs it. Revisit before
exposing any public API that takes/returns a matrix.

## D2 — `DESIGN` How is an R `formula` represented? `OPEN`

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

Current choice: **undecided.** For the first slice, the formula may be fixed in
the test and the parser deferred. Revisit before adding a second model shape.

## D3 — `DESIGN` How is an R named `list` (e.g. `VarCorr`) mapped? `OPEN`

`VarCorr(m)` returns a nested named list with per-group variance/correlation
tables.

Options:

- **A. `dict`** — direct, no structure guarantees.
- **B. `dataclass`** / typed result object — self-documenting, stable names.
- **C. dataframe** — tabular display, awkward for nested structure.

Current choice: **undecided.** A typed result object (B) is likely once the
first slice defines exactly which quantities we return.

## D4 — `DESIGN` Build/runtime dependencies for the numerics `OPEN`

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

Current choice: **undecided; blocking for any C++ work.** No numerical code
should be written until this is settled, because it determines the core data
structures.

## D5 — `DESIGN` Fixed vs general first slice `OPEN`

Whether the first slice hard-codes `Reaction ~ Days + (Days|Subject)` on
`sleepstudy` ML, or immediately supports a general formula.

Current choice: **fixed first.** Widen only after the fixed slice passes against
the fixture. Revisit at the second model.