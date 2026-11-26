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

## D4 — `DESIGN` Build/runtime dependencies for the numerics `DECIDED: Option A`

**Decision (owner): Option A — vendor Eigen + SuiteSparse/CHOLMOD and
static-link.** Rationale: copy R's approach exactly; a stand-in solver would pass
the fixture while not being the solver R uses, so the first genuinely
sparse/ill-conditioned model would diverge and we could not tell whether the
ABI, the shim, or the solver was at fault. Correctness over speed.

Accepted costs: front-loaded build complexity; reproducing R's CHOLMOD shim;
vendoring the *same* SuiteSparse version R's Matrix bundles (R patches it — see
`Matrix/scripts/SuiteSparse.patch`, `cholmod.h.patch`).

### Verified facts from the source (pin these; do not re-guess)

- lme4 touches CHOLMOD only through Eigen's `CholmodDecomposition`; the only
direct hook is `factorize_p` in `lme4CholmodDecomposition.h`.
- CHOLMOD types used: `cholmod_common`, `cholmod_dense`, `cholmod_factor`,
  `cholmod_sparse`, `cholmod_wrap`. Macro layer used: `R_MATRIX_CHOLMOD(...)`
  for `factorize_p`, `free_dense`, `solve`; plus `viewAsCholmod`. R renames
  `cholmod_*` to `R_MATRIX_CHOLMOD_*` to avoid symbol clashes (`cholmod.h.patch`).
- `cholmod_factorize_p(A, beta, fset, fsize, L, Common)` factorizes
  `beta*I + A` if A is symmetric (`stype != 0`), but **`beta*I + A*A'` if A is
  unsymmetric (`stype == 0`)**. lme4 calls it with `beta=1` from exactly one site
  (`predModule.cpp` `merPredD::updateL()`, `factorize_p(d_LamtUt, {}, 1.)`) on the
  *rectangular* `LamtUt`, so the factorized matrix is **`LamtUt LamtUt' + I`**.
  (Corrected 2nd pass: an earlier note here said `I + LamtUt`, square. That was
  wrong; verified with `tests/c/test_cholmod.c` case 2 and R below.)
- lme4 sets `final_ll = 1`; R's resulting factor is simplicial (`dCHMsimpl`).
  Without `final_ll=1` CHOLMOD returns LDL' and the diagonal holds D, not L.
- `ldL2` comes from `M_chm_factor_ldetL2` -> `M_cholmod_factor_ldetA`
  (`Matrix/src/cholmod-common.c`), which returns **`log(det(M))`**
  (= log det(L)^2), not half of it. Reimplemented without R in
  `src/compat/lme4_rmath_support.c`. `solve()` also reads `factor()->Perm`.
- Sizes for the sleepstudy slice (checked in R via `devFunOnly=TRUE`, `pp`):
  `Lambdat = 36x36` (18 blocks of 2x2 lower-tri, 54 nonzeros), `Zt = 36x180`,
  `LamtUt = 36x180`, `Ut = 36x180`, `L = 36x36` simplicial, `theta` length 3,
  `Lind` length 54 (= nnz(Lambdat), values cycle 1,2,3).
- `lmerResp::Laplace(ldL2, ldRX2, sqrL)` is the ML objective (`d_reml == 0`
  branch); `updateMu`/`updateWrss` give `d_wrss`; `sumLogPosWeights` gives
  `d_ldW`; `nPosWeights` gives `n`.

### Vendored build: where R leaked in, and how it was removed

`tools/vendor_suitesparse.sh` copies SuiteSparse 7.6.0 / CHOLMOD 5.2.0 from CRAN
`Matrix_1.7-5`. `make` builds `build/libsuitesparse.a` from R's exact CHOLMOD
source list. R's patched SuiteSparse includes R headers. Each one is replaced by a
minimal shim in `src/compat/`:

- `Rconfig.h`: only `FC_LEN_T` (for BLAS prototypes).
- `R_ext/Print.h`, `R_ext/Error.h`: `Rprintf`/`Rvprintf` go to stdio, and
  `Rf_error` prints and aborts. These are used only by the METIS glue.
- `R_ext/Random.h`: a fixed-seed RNG, used only by METIS's `gk_RandomPermute`.
  **Not R's RNG.** This is safe only while METIS ordering is unreachable (lme4
  never requests it). Revisit if CHOLMOD ever picks METIS for a larger model.
- `lme4_rmath_support.c`: `M_cholmod_factor_ldetA` reimplemented (not R code).

BLAS/LAPACK is linked only to satisfy the supernodal objects. lme4's simplicial
path never calls it. `make test-cholmod` passes on two hand-solved cases,
including lme4's rectangular `A A' + I` mode.

### Flat-C ABI (frozen)

Frozen in `src/lme4_capi.h` (`LME4_CAPI_VERSION 1`). Rules: no `SEXP`/`Rcpp`/C++
types at the boundary; dense arrays **column-major** (matches R; numpy
`order='F'`); caller owns inputs and output buffers; status returned, not
swallowed. Entry points: `lme4_fit_lmer_ml(const lme4_input*, lme4_result*)` and
`lme4_capi_version()`. Any signature change bumps the version. Verified to
compile cleanly as both C11 and C++17.

Rejected options (for the record): Option B (Eigen-only) — would not match R's
solver. Option C (scipy) — scipy's sparse Cholesky *is* CHOLMOD via
scikit-sparse, so it neither escapes SuiteSparse nor makes the package
standalone.

## D5 — `DESIGN` Fixed vs general first slice `DECIDED`

Whether the first slice hard-codes `Reaction ~ Days + (Days|Subject)` on
`sleepstudy` ML, or immediately supports a general formula.

Current choice: **fixed first** (owner-confirmed). Widen only after the fixed
slice passes against the fixture. Revisit at the second model.