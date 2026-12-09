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
**Update (Track F, F1):** a small parser for the supported subset, porting
reformulas' expansions (`expandDoubleVerts`, `findbars_x`, `expandGrpVar`,
`%i%`); everything else raises `NotImplementedError` naming the feature.
`parse_formula` returns `Formula(response, fixed, bars)`.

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
interface, the shim, or the solver was at fault. Correctness over speed.

### Pinned upstream versions (port from these, not from GitHub master)

| what | version | why |
|---|---|---|
| lme4 (oracle + source to port) | **2.1-0** (CRAN; 2.0-6 until Track M1, D38) | what the installed R oracle runs: built from source with R's Makeconf flags (gcc 15.2) against RcppEigen 0.3.4.0.2 |
| SuiteSparse / CHOLMOD | 7.6.0 / 5.2.0, from CRAN `Matrix_1.7-5` | bundled by the installed Matrix |
| Eigen | from CRAN `RcppEigen 0.3.4.0.2` (Eigen 3.4.0) | the conda lme4 2.0-6 build used `r-rcppeigen 0.3.4.0.2` (`info/recipe/meta.yaml`), and the 2.1-0 oracle is built against it (D38); vendored by `tools/vendor_eigen.sh`, changes listed in `vendor/eigen/VENDORED.md` |

GitHub master is lme4 2.1-1 and differs (e.g. `updateL`, `Laplace`). Facts below
were re-checked against 2.0-6.

### Verified facts from the source (pin these; do not re-guess)

- lme4 reaches CHOLMOD through Eigen's `CholmodDecomposition` plus a subclass
  (`lme4CholmodDecomposition.h`) whose `factorize_p` calls CHOLMOD directly.
  It also calls `M_chm_factor_ldetL2` and reads `factor()->Perm`.
- `R_MATRIX_CHOLMOD(x)` expands to `M_cholmod_x` (`Matrix/include/Matrix/cholmod.h`),
  an R stub that calls the Matrix package's CHOLMOD via `R_GetCCallable`. For us
  it is a plain `cholmod_x` call. (`Eigen_cholmod_wrap` in that header is R
  SEXP conversion, not CHOLMOD — not ported.)
- `cholmod_factorize_p(A, beta, ...)` factors `beta*I + A` if A is symmetric
  (`stype != 0`) but **`beta*I + A*A'` if unsymmetric (`stype == 0`)**. lme4
  2.0-6 `merPredD::updateL()` copies the rectangular `LamtUt` into a
  `SparseMatrix` and calls `factorize_p(m, {}, 1.)`, i.e. factors
  **`LamtUt LamtUt' + I`**. The symbolic analysis is done on the explicit product:
  `analyzePattern(LamtUt * LamtUt')` (symmetric). Mirror both exactly: the
  ordering is computed from the product, not from `LamtUt`.
- CHOLMOD settings: Eigen's `CholmodDecomposition::init()` sets
  `final_asis=1, supernodal=CHOLMOD_AUTO`; lme4 then sets `final_ll=1` and never
  calls `setMode`. CHOLMOD defaults keep `nmethods=0` (AMD first, METIS if AMD
  fill is poor). So **supernodal (BLAS) and METIS are both reachable** on larger
  models. sleepstudy in R: factor `type = 2 1 0` = AMD ordering, LL', simplicial.
- `ldL2` = `M_chm_factor_ldetL2` -> `M_cholmod_factor_ldetA`
  (`Matrix/src/cholmod-common.c`) = **`log(det(LamtUt LamtUt' + I))`**, not half
  of it. Adapted without R in `src/compat/lme4_rmath_support.c`.
- `lmerResp::Laplace(ldL2, ldRX2, sqrL)` is the objective; ML branch (2.0-6):
  `ldL2 - ldW + n*(1 + log(2*pi*(wrss + sqrL)) - log(n))` with `n = length(y)`
  (master uses the count of positive weights; same when all weights are 1).
- Sizes for sleepstudy (R, `devFunOnly=TRUE`, `pp`): `Lambdat 36x36` (18 lower-tri
  2x2 blocks, 54 nonzeros), `Zt 36x180`, `LamtUt 36x180`, `Ut 36x180`,
  `L 36x36`, `theta` length 3, `Lind` length 54 (cycles 1,2,3), lower bounds
  `(0, -Inf, 0)`.

### Vendored build: where R leaked in, and how it was removed

`tools/vendor_suitesparse.sh` copies SuiteSparse from CRAN `Matrix_1.7-5` (already
R-patched) plus its licenses (`inst/doc/SuiteSparse`). `make` builds
`build/libsuitesparse.a` from R's exact CHOLMOD source list. R headers included by
the patched sources are replaced by minimal shims in `src/compat/`:

- `Rconfig.h`: only `FC_LEN_T`.
- `R_ext/Print.h`, `R_ext/Error.h` (METIS glue): `Rprintf`/`Rvprintf` -> stdio,
  `Rf_error` -> print + abort.
- `R_ext/Random.h` (METIS `gk_RandomPermute`): fixed-seed RNG, **not R's** — and
  **never called** (corrected by Track R): `gk_RandomPermute` has no call sites;
  METIS's randomness is GKlib's own MT19937-64, re-seeded with 4321 on every
  `METIS_NodeND` call, identical in R's Matrix and in our build. Models where
  CHOLMOD picks METIS match R bitwise (`tests/test_large.py`; C test
  `make test-metis-rng`). The earlier claim that R's METIS reads R's RNG was wrong.
- `lme4_rmath_support.c`: `M_cholmod_factor_ldetA`, adapted from Matrix.

BLAS/LAPACK: linked from the same conda OpenBLAS that R's Matrix uses.
`make test-cholmod` passes on two hand-solved cases, including the
`A A' + I` mode. `make test-eigen` checks vendored Eigen's CHOLMOD wrapper (lme4's
settings) and dense LLT, compiled with lme4's flags `-DNDEBUG -DEIGEN_DONT_VECTORIZE`
(required: vectorization changes summation order).
`make test-lme4-cholmod` checks the ported `src/core/lme4CholmodDecomposition.h`
(upstream file minus R includes and SEXP wrap) in merPredD's exact sequence:
`analyzePattern(A A')`, `factorize_p(A, {}, 1)`, `ldetL2`, and the
`P, L, Lt, Pt` solve steps vs `CHOLMOD_A` and numpy, on a rectangular case with a
non-trivial AMD permutation.
Finding: an entry stored as an explicit zero at analysis time and later made
nonzero gives correct results even if it was pruned before analysis (two cases,
incl. one where it is the only link). So explicit zeros are not a correctness
risk; they still change the pattern, hence the AMD ordering and rounding. To
match R bit-for-bit, our arrays must keep R's stored entries (check: our `Perm`
== R's `L@perm` on real data).
Which entries R stores (Track B, Finding 3): `Zt` drops exact zeros (`drop0`;
sleepstudy 342 not 360, `Days == 0`); `LamtUt <- Lambdat %*% Ut` keeps the
*symbolic* pattern, including entries that cancel to exactly 0 (required:
`updateLamtUt` throws "logic error" if a structural entry is missing). RcppEigen's 5 changes to
upstream Eigen 3.4.0 are non-numerical; the one that matters for porting:
include "cholmod.h" (extern "C") before `<Eigen/CholmodSupport>`.

Rejected options: B (Eigen-only) — not R's solver. C (scipy) — its sparse
Cholesky is CHOLMOD via scikit-sparse anyway, and not standalone.

## D5 — `DESIGN` Fixed vs general first slice `DECIDED`

Whether the first slice hard-codes `Reaction ~ Days + (Days|Subject)` on
`sleepstudy` ML, or immediately supports a general formula.

Current choice: **fixed first** (owner-confirmed). Widen only after the fixed
slice passes against the fixture. Revisit at the second model.

## D6 — `DESIGN` C interface: mirror R's `.Call` layer `DECIDED`

Decision (owner): the C interface mirrors lme4's own C++/R boundary exactly. The
earlier "frozen" single `lme4_fit_lmer_ml()` was a mistake (it moved the
optimiser into C, had no bounds, and a `reml` flag on an ML-only function).

How R does it (lme4 2.0-6):
- R allocates every array; C++ objects (`merPredD`, `lmerResp`) hold *views*
  (`Eigen::Map`) into that memory and **mutate it in place**. Only the Cholesky
  factors (`L`, `RX`) are owned by C++.
- `devfun(par) = .Call(lmer_Deviance, pp$ptr(), resp$ptr(), mkTheta(par))`.
  The C++ side only evaluates the deviance at a given theta.
- The optimiser runs in R: default `nloptwrap` = NLopt `NLOPT_LN_BOBYQA`,
  `xtol_abs=1e-8, ftol_abs=1e-8, maxeval=1e5` (`R/utilities.R`), with lower bounds
  from the model (sleepstudy: `0, -Inf, 0`).
- R assembles the fitted model (sigma, logLik, ...) from getters on `pp`/`resp`.

So: C exposes opaque handles + the same entry points as `external.cpp`'s CALLDEF
table (`merPredDCreate`, `lmer_Create`, `lmer_Deviance`, getters); Python owns
the numpy buffers (must outlive the handles), runs NLopt BOBYQA (PyPI `nlopt`
is the same library) and ports R's glue. Header: `src/lme4_capi.h`.

### Status (Track A, merged)

Ported `merPredD`, `lmResp`, `lmerResp` (`src/core/`, each file starts with its
change log vs upstream) and `lmer_dev` + the C API (`src/capi/`);
`make core` -> `build/liblme4core.a`. `make test-sleepstudy-deviance`: deviance,
`ldL2`, the mutated `LamtUt` buffer and fixef match R **bit-identically (0 ulps)**
at theta0 and at the optimum. Joined with the Python glue (D9) on a fresh clone:
CSV -> Python arrays -> C core -> same 0 ulps. `ldRX2` checked against R by
Track D (0 ulps at REML and ML optima, via `devcomp$cmp`); `b` by Track E
(`ranef`). The `LME4_ERR_RUNTIME` path has never run.

Decisions (Track A notes A2–A4; accepted):
- **C-boundary validation (added; R has none).** R builds every array in its own
  code; a C caller can pass anything, and with `-DNDEBUG` Eigen does not check
  sizes. The C API checks dims, CSC well-formedness and `Lind` range before
  constructing (`LME4_ERR_ARGUMENT` + message). Valid R inputs are never
  rejected; core code unchanged.
- **Console/warnings.** `Rcpp::Rcout` -> `std::cout`, `Rf_warning` -> `std::cerr`,
  `Rcpp::stop` -> `std::runtime_error`. No warning channel in the C API yet
  (add `lme4_last_warning()` + version bump when the glue needs one).
- **Exceptions -> status.** `std::invalid_argument` -> `LME4_ERR_ARGUMENT`, other
  `std::exception` -> `LME4_ERR_RUNTIME`, anything else -> `LME4_ERR_INTERNAL`;
  message in thread-local `lme4_last_error()`.

**v3 (done):** + `merPredDsetTheta`, `merPredDupdateXwts`,
`merPredDupdateDecomp`, `lm_updateMu`, so Python replays R's `initializePtr`
verbatim. `make shared` -> `build/liblme4core.so` (exports only `lme4_*`;
SuiteSparse stays internal). `lme4python/_capi.py` (ctypes) mirrors R's
reference classes (`merPredDPtr`, `lmerRespPtr`, `lmer_Deviance`) and passes the
dataclass buffers without copying (wrong dtype/layout raises).
`tests/test_capi_sleepstudy.py`: CSV -> Python glue -> R's exact
`mkLmerDevfun` C sequence -> **every** construction buffer equals R's `init_*`
bit for bit (closes D9's pattern-only cases); deviance/ldL2 at t0/hat and fixef
0 ulps. Control: skipping R's one `devfun(theta0)` makes 6 buffers differ.

Open: R starts CHOLMOD through Matrix (`M_cholmod_start`), which may install an
error handler; ours is plain `cholmod_start`. Cannot trigger for `LamtUt
LamtUt' + I` (positive definite); check Matrix 1.7-5 `cholmod-common.c` before a
model where CHOLMOD can fail.

## D7 — License `DECIDED`

**GPL-2.0-or-later**, same as lme4 and Matrix ("GPL (>= 2)"). "or later" is
required, not optional: CHOLMOD's headers and METIS are Apache-2.0, which is
compatible with GPL-3 but not GPL-2-only. Vendored per-file licenses: see
`tools/vendor_suitesparse.sh` header and `vendor/suitesparse/LICENSES/`.

## D8 — Fixture format for arrays `DECIDED`

Decision (owner): **binary**, read as float64. One raw little-endian file per
array (`.f8` float64, `.i4` int32) plus a text `manifest.txt` with names, dtypes
and shapes; sparse matrices as R's dgCMatrix slots. Exact round-trip by
construction, fast to read from C++ (`fread`) and Python (`np.fromfile`), no
dependencies. Spec: `tests/fixtures/README.md`.
Strings and text facts (optimizer messages, option lists) go in a text file next
to the manifest (`optinfo.txt`: `key<TAB>value`, doubles `%.17g`) — Track C, C6.
First use: R's real sleepstudy `LamtUt` through the ported CHOLMOD path gives
R's `ldL2` with **0 ulps** difference and R's permutation exactly, at theta0 and
at the optimum (`make test-sleepstudy-cholmod`; a 1e-9 input perturbation makes
it fail, 18006 ulps).

## D9 — `DESIGN` Python model-construction glue (Track B) `DECIDED`

`lme4python/modular.py` ports lme4 2.0-6 `lFormula`, reformulas 0.4.4
`mkReTrms` pieces, lme4's `upReTrms` (Lambdat/Lind/theta/lower) and the R side
of `merPredD$new` / `mkRespMod` (`mkLmerConstruction` = `mkLmerDevfun` stopped
before the C core). Every lFormula array matches R exactly; construction
buffers match exactly or, where the C++ writes them, by pattern (table in
`docs/tracks/TRACK_B_NOTES.md`, Finding 1).

- **B1 data input:** `Mapping[str, array-like]` (column -> 1-D array); a pandas
  DataFrame satisfies it, no pandas dependency. Factor levels are not carried
  (see B2).
- **B2 grouping-factor level order — `DECIDED` (owner): code-point order now
  (document it as R's `LC_COLLATE=C` order); later, accept explicit levels
  (e.g. a pandas Categorical's order) so users can match any R locale.** R sorts character levels
  with the *locale* collation (en_US: `_x 10 9 a A b B`); we use code-point
  order (`np.unique`) = R under `LC_COLLATE=C`. Same for digit-only labels
  (sleepstudy). A mismatch reorders random effects (`Zt` rows, CHOLMOD ordering,
  `ranef` order); the fit is equal only up to rounding. Options: keep C order and
  document it; mimic en_US collation; accept explicit levels (e.g. pandas
  Categorical).
- **B3 sparse type:** `CSC(x, i, p, shape)` = R's dgCMatrix slots.
- **B4 names:** R's function and field names kept, for traceability.
- **B5 REML:** `mkLmerConstruction` passes `REML = p` (R's `REMLpass`: a count,
  the C++ uses `n - REML`), Track D.
- **B6 no random effects:** `ValueError`, as R's `stop()`; other unsupported
  shapes raise `NotImplementedError` naming the missing feature.
- **Buffers are copied, unlike R.** R hands `lFormula()`'s `Lambdat`/`theta` to
  the C++ without copying, so the core silently rewrites `lf$reTrms` (shown in
  R). Python copies every buffer; it must keep `MerPredD`/`LmerResp` alive as
  long as the C handles (D6).
- Shortcut: the rank check for `X = [1, x]` replaces LINPACK `dqrdc2` (tol 1e-7)
  by `|x - mean(x)| < 1e-7 |x|`; borderline cases may differ from R.


## D10 — `DESIGN` Optimiser, Python↔C binding, public `lmer` `DECIDED`

- **NLopt (owner):** R's `nloptr` 2.2.1 does not bundle NLopt; it links the
  system `libnlopt.so.1` = **NLopt 2.11.0** (conda `nlopt 2.11.0`). We mirror
  that: PyPI **`nlopt==2.11.0`** as a dynamic runtime dependency, called from
  Python like R calls it from R code. Owner's preference is static shipping, but
  R itself links NLopt dynamically, so we do too. Evidence target: R's fit took
  `feval = 53` deviance evaluations; ours must take the same number and land on
  R's theta bit-for-bit. If not, vendor NLopt 2.11.0 (like CHOLMOD), with evidence.
- **Binding (owner):** `ctypes` (stdlib) over a shared `build/liblme4core.so`
  (SuiteSparse linked in statically, BLAS dynamic as in R). A fundamental
  difference from R (R uses `.Call`); no R behaviour to mimic. The pip build
  backend is decided when packaging.
- **REML (owner):** `lmer(formula, data, REML=True)` keeps R's signature and
  default. Ported by Track D (see status below).
- **Result (owner, D3):** dataclass `LmerMod` with R's names as attributes:
  `fixef` (name -> value), `theta`, `sigma`, `logLik`, `deviance`, plus optimiser
  info (`feval`, convergence status). R accessor functions (`ranef`, `VarCorr`,
  ...) added when needed.

### D10 status (Track C, merged)

`lme4python/driver.py` ports lme4 2.0-6's `lmer()` ML path: `mkLmerDevfun`
(devfun closure, its one `devfun(theta0)`), `optimizeLmer` (+ `restart_edge`),
`optwrap`, `nloptwrap`/nloptr 2.2.1 (the same 15 NLopt calls, in order, with
nloptr's defaults), `deriv12`, `checkConv`, `mkMerMod`. Evidence
(`tests/test_lmer_sleepstudy.py`, R fixture `sleepstudy_ml_opt/` from a traced
genuine `lmer()`): **the same 76 devfun calls as R** (init 1, nloptr probes 2,
BOBYQA 53, derivatives 19, reset 1), every theta and deviance bitwise; feval,
status, message, gradient and Hessian bitwise; fit at 0 ulps. A singular case
(57 calls) covers `restart_edge`. **PyPI NLopt 2.11.0 follows R's path exactly:
vendoring NLopt is not needed** (re-check if a model diverges). Control: one
optimizer option off by one ulp changes call #32.

Decisions (Track C notes C1–C8; accepted):
- **C1** `LmerMod`: `fixef` (dict), `theta`, `sigma`, `logLik` (float), `deviance`,
  `REML`, `optinfo` nested as R keeps it (`m.optinfo.feval`, `.conv.opt`,
  `.message`, `.derivs.gradient/Hessian`, `.conv.lme4.messages/code`,
  `.warnings`, `.val`). R `list()` -> empty, R `NULL` -> `None`.
- **C2** `lmerControl()` -> dataclass `LmerControl`, R defaults; R's dotted names
  use `_` (`boundary.tol` -> `boundary_tol`); `optCtrl` keeps R's name. Only
  `optimizer="nloptwrap"`; other optimizers, `verbose>0`, `start` raise
  `NotImplementedError`.
- **C3 (owner: deviate from R)** unknown `optCtrl` names are still ignored, as
  nloptr does, but with a `UserWarning` naming them (a silent typo is a trap).
- **C4 (owner: Pythonic, still visible like R)** `message()` -> logger
  `"lme4python"` at INFO, with its own handler writing to the *current*
  `sys.stderr` (visible by default like R; follows later redirections);
  silence with `logging.getLogger("lme4python").setLevel(logging.WARNING)`.
  `warning()` -> `warnings.warn`; `stop()` -> `RuntimeError` / `ValueError` /
  `NotImplementedError`. Tests: `tests/test_usability.py`.
- **C5** devfun-call trace: `driver.TRACE` (None = off), test instrumentation.
- **C6** text facts file for fixtures (D8).
- **C7** shortcut: NLopt status < 0 — Python's nlopt raises and loses x; we
  return BOBYQA's best evaluated point (R returns NLopt's x). Never run.
- **C8** `initializePtr` eagerly in `mkLmerDevfun` (R: lazily at the first
  `ptr()`, i.e. inside that same first devfun call); same bits.

Not run against R yet: `check_boundary` (phase 7), an actual restart
(`bgrad < 0`), `use_last_params`, Hessian/relTol warnings, check level "stop",
nloptr's MAXTIME retry loop, status < 0.

### D10 status: REML (Track D, merged)

`lmer(formula, data)` (R's default REML) equals R's genuine REML `lmer()`: the
same 66 devfun calls (sleepstudy; 59 in the singular case, with restart) bitwise,
fit bitwise (fixef, theta, sigma via `n - p`, REML criterion, logLik, `ldRX2`,
whole `devcomp`). Control: passing `REML = 0` or `1` to the core breaks call #0.
Decisions (Track D notes TD1–TD4; accepted):
- **TD1** `m.deviance` is a property doing what R's `deviance.merMod` does: on a
  REML fit it warns and returns the REML criterion. `logLik`/`deviance` with
  `REML=` are not methods (`m.logLik` stays a float, C1): use `devCrit(m, REML)`
  and `-devCrit(m, REML)/2`.
- **TD2** `m.devcomp = Devcomp(cmp: dict, dims: dict)`, R's names and order;
  R `NA` -> `math.nan`.
- **TD3** `REMLcrit` and `devCrit` exported (R exports only `REMLcrit`; `devCrit`
  is the only way to get `deviance(m, REML=FALSE)` without methods).
- **TD4** shortcut: prior weights are all 1, so `ldW = 0` (revisit with weights).

## D11 — `DESIGN` Accessors (Track E) `DECIDED`

`lme4python/accessors.py`: `ranef` (`condVar=False`), `VarCorr`, `fitted`,
`residuals` (`"response"`, `"working"`), bitwise equal to R for the sleepstudy ML
fit and the singular case (`tests/test_accessors.py`), and checked once by hand
on the REML sleepstudy fit (400 values, 0 differences; todo: make it a fixture).
- **E1** `ranef(m) -> dict[str, RanefFrame]` (key: grouping factor);
  `RanefFrame(columns: dict[term -> ndarray], row_names: list[str])` = an R
  data.frame's columns + row.names; `pandas.DataFrame(f.columns, index=f.row_names)`
  rebuilds R's frame.
- **E2** `fitted`/`residuals` return a plain `ndarray`; R's names are `"1".."n"`
  until `na.action` is ported (then they must be carried).
- **E3** `ReTrms.flist`: grouping-factor levels (R `reTrms$flist`), set in `mkReTrms`.
- **E4** `LmerMod` snapshots the state accessors read (`cnms`, `flist`, `b`, `y`,
  `mu`) at fit time; R reads `pp`/`resp` live (same bits for normal use).
- **E6** `VarCorr(m) -> VarCorrMerMod(groups: dict[str, VcMat], sc, useSc)`,
  `VcMat(cov, stddev: dict, correlation, names)`. Only `Covariance.us`.
- **BLAS fused multiply-add (E5, important):** R's `tcrossprod` (in `VarCorr`)
  goes to OpenBLAS `dsyrk`, which computes `fma(t3, t3, t2*t2)`, not
  `t2*t2 + t3*t3` (16% of random 2x2 cases differ by 1 ulp). Ported as R computes
  it (`_tcrossprod`; exact FMA emulation on Python < 3.13), evidence: 2000 random
  cases from R (`tcrossprod/` fixture). Chain order unverified for nc >= 3.
  See AGENTS.md "What bit-for-bit means".

### D9 update: general model construction (Track F, merged)

Supported shapes, each bitwise equal to R (lFormula arrays, devfun-call trace, fit;
`tests/test_shapes.py`, fixtures `shapes/<case>/`): `(1|g)`, intercept-only fixed
part, crossed `(1|a) + (1|b)`, nested `(1|a/b)`, `(x||g)`, factor fixed effects
with treatment contrasts. All 6 also checked once by hand under REML (default):
fixef, theta, sigma, REMLcrit, 0 bitwise differences.
- **F2** `ReTrms.cnms`: `list[(group, columns)]` in R's term order (names repeat
  for `||`, which a dict cannot hold); plus `flist: dict[str, Factor]` (repeated
  factors once, as R), `nl`, `term_names`.
- **F3** factor levels: explicit levels (D9 B2 "later") still not implemented;
  cake's `replicate` is passed as the integer it labels (same R levels).
- **F4** column types: numpy float = R double, int = R integer, str/object = R
  character/factor (code-point levels), bool raises (R codes logicals like factors).
- **F5** `LFormula.y` keeps R's type (int vs double selects R's `mean()` path).
- **F6** rank: port of LINPACK `dqrdc2` (shortcut: numpy norm/dot instead of
  reference BLAS; a column within rounding of tol=1e-7 may decide differently).
  Rank-deficient X still raises (R drops columns).
- **F7** numeric grouping labels: `format(v, ".15g")` (R `as.character`).
- R's `mean`/`var`/`sum` accumulate in **long double** (pitfall 28): ported for the
  `(1|f)` start values (with numpy's, 3 of 4 cases start elsewhere than R).
- Merge decision: accessors (D11) are verified for one random-effects term only;
  with several terms `ranef`/`VarCorr` raise `NotImplementedError` until R's
  output order/naming is checked.

### D10 update: branches verified (Track G, merged)

Every branch D10 listed as "not run" now has a genuine-R fixture
(`tests/fixtures/branches/<case>/`, 13 cases) and matches bitwise (trace, fit,
warnings/messages/errors in order): check_boundary (moved and kept), a real
restart_edge restart, use_last_params, Hessian codes -2/2/3/-4/-3, relTol,
"stop" level, NLopt status -4 (roundoff, incl. NLopt's x != last point),
calc_derivs on a singular fit. Two bugs fixed (tests failed before, shown):
`check.conv.grad/hess = "message"` must stop("unknown check level") as R does;
an objective error must propagate out of nloptr (was swallowed as FORCED_STOP).
- **C7 validated:** for BOBYQA our "first best point" equals NLopt's x (two R
  fits + NLopt source analysis, Track G notes); other NLopt algorithms unchecked.
- **MAXTIME retry loop: unreachable** with NLopt 2.11.0 (its condition excludes
  the only way NLopt returns MAXTIME_REACHED); ported as is.
- `lmerControl(check_conv_grad="stop")`: a string is R's default list with that
  action (`chk.cconv`), fixed after Track G found it (`tests/test_usability.py`).
- Known residual differences, only at tolerance thresholds: R's `eigen(symmetric=TRUE)`
  uses LAPACK `dsyevr`, numpy `dsyevd`; R's `solve(chol(H), g)` vs numpy's. And
  R's `sQuote()` gives curly quotes in a UTF-8 locale, ours are straight.
- Not run: Hessian code -6 / gradient NAs (needs a NaN deviance near the optimum),
  status < 0 for non-BOBYQA algorithms.

## D12 — `DESIGN` Inference & summary (Track H, WP-INF) `DECIDED`

`lme4python/inference.py` + `lme4python/rformat.py` (R's round/format/print
primitives). Everything bitwise (values) or byte-exact (text) vs genuine R on 7
single-term fits (`tests/test_inference.py`, fixtures `tests/fixtures/inference/`):
vcov, summary (object + text), print, coef, nobs, ngrps, df_residual, logLik
(+df), AIC, BIC, extractAIC (ML), llikAIC, isSingular/isREML/isLMM/isGLMM/isNLMM,
getME (common names), formula, model_matrix, model_frame, weights, family,
na_action, methTitle, formatVC, cov2sdcor/sdcor2cov. rformat checked on random
R input (round 3010, format 1500, zapsmall, quantile, abbreviate).
- **H1** `vcov(m)` -> ndarray (`list(m.fixef)` order); R's attached correlation is
  `summary(m).vcov_correlation`.
- **H2** `logLik(m)` -> `LogLik(float)` with `df`, `nobs`, `nall`; prints as R.
- **H3** getME: dense -> ndarray, sparse -> CSC, named vector -> dict; L, Ztlist,
  mmList, ST, Tlist, devfun, devarg raise (L: CHMfactor representation open).
- **H4** R character matrix -> `CharMatrix(values, rownames, colnames)`.
- **H5** printing returns strings: `print_merMod(m)`, `print_summary(s)`, `str(summary(m))`.
- **H6** text = R's except: no `   Data: <name>` line (name unknowable in Python;
  R omits it without `data`), no `Control:` line.
- **H7** `LmerMod` keeps R's live `pp`/`resp` (C handles), `lf`, `frame` (columns
  as given), `call` (formula, REML).
- **H8** `model_matrix` without R's assign/contrasts attributes.
- **H9** C API v4: `merPredDRX`, `merPredDunsc`.
Several random-effects terms: summary/print/coef/theta names raise (WP-RE).

## D13 — `DESIGN` Random-effects breadth (Track J) `DECIDED`

Multi-term `ranef`/`VarCorr` (crossed, nested, `||`, repeated factors),
`(0 + x | g)`, `(x1 + x2 | g)`, numeric transforms, factors and `dummy()` in
random terms, and lme4 2.x covariance structures `diag()`, `cs()`, `ar1()`
(with `hom =`): bitwise equal to R on 22 model cases + the 6 shapes
(lFormula, devfun trace, fit, accessors; `tests/test_random_terms.py`,
fixtures `random/`), and 5 REML fits by hand.
- **J1** `VarCorr(m).as_data_frame(order="cov.last"|"lower.tri")` -> dict of
  columns grp/var1/var2 (lists, NA -> None), vcov/sdcor (ndarrays).
- **J2** `ranef(m, drop=True)`: one-column frames -> `dict[level -> float]`;
  `whichel=[names]`.
- **J3** `modular.Covariance(kind, nc, hom, par)` (R method names);
  `ReTrms.par`, `ReTrms.reCovs`; `LmerMod.reCovs` (= `attr(m, "reCovs")`);
  `VcMat.type` (vcmat class suffix). `mkMkPar`/`mkMkTheta` as R (identity iff
  all us). VarCorr uses `getLambda(setTheta(theta))` (a round trip for cs/ar1).
- **J4** extra special arguments: ignored with a UserWarning (R: silently).
- **J5** `||` inside a special: NotImplementedError (R drops the special).
- **J6** transforms: `I log exp sqrt abs log10 log2 log1p expm1`, arithmetic;
  per-element libm (Python `math`); names = R's deparse. Stateful transforms
  not ported.
- **J7** `dummy(f[, levels])`: R's matrix-variable column names.
- Merge decision (D9) closed: accessors handle any number of terms.

## D14 — `DESIGN` Fixed-effects formulas (Track I, WP-FIX) `DECIDED`

`lme4python/rformula.py` ports what lme4 2.0-6 `mkFormula` does for the fixed
part: R grammar subset + `deparse`, `terms.formula` (model.c termsform),
model-frame evaluation (R arithmetic, libm, R's long-double sums),
`model.matrix` (model.c modelmatrix), contrasts (`contr.treatment/sum/helmert/
SAS/poly`, matrices), `poly`, `scale`, `offset()`, `.`, reformulas `nobars`/
`subbars`/`noSpecials`. `lme4python/linpack.py` ports LINPACK dqrdc2/dqrsl and
calls R's BLAS (OpenBLAS, via the core library's dependencies): needed for
bitwise `poly`/`contr.poly`; replaces F6. 39 R cases bitwise (X, trace, ML and
REML fits; `tests/test_fixed_formula.py`).
- **I2** explicit/ordered levels: duck-typed Categorical (`categories`, `codes`,
  `ordered`, or `.cat`), no pandas dependency; fixed part only.
- **I4** `contrasts=` on `lmer`/`lFormula`: dict variable -> `"contr.*"` or matrix.
- **I5/I6** `Formula.response`/`fixed` are text; `LFormula.offset` -> `mkRespMod`.
- p = 0 escalated (lme4 leaves `ldRX2` uninitialized; ESCALATION_I).

## D15 — `DESIGN` Data handling (Track K, WP-DATA) `DECIDED`

`lmer(formula, data, ..., subset=, weights=, na_action=, offset=)` and
`lmerControl` check options, bitwise equal to R on 38 genuine R calls
(`tests/test_data_handling.py`, fixtures `data/`): model frame rows (subset,
na.omit/na.exclude/na.fail, R's order: variables evaluated on all rows, then
subset, then NA rows dropped, then unused levels dropped), prior weights (core
lmResp; devCrit's ldW = R's sum(log(weights())), NA under na.exclude), offset
argument + offset() terms, rank-deficient X dropped as chkRank.drop.cols (REML p
after the drop), explicit grouping-factor levels (Categorical, D14 I2), checks
check.nlev.*, nobs.vs.*, rankZ, rankX, scaleX (incl. rescale), formula.LHS.
- **K1** `subset`: bool array or R expression string; `weights`/`offset`: array or
  R expression string; `na_action`: "na.omit" (default) / "na.exclude" / "na.fail".
  Integer subsets escalated (ESCALATION_K 1).
- **K2** `m.row_names` (R row names "1".."N" of the data rows), `m.na_action` =
  `na_action(m)` = `NaAction(kind, omit, names)`; fitted/residuals/weights pad nan
  for na.exclude; still ndarrays (E2; names escalated, ESCALATION_K 2).
- **K3** NA input: float NaN, None in object columns, Categorical code -1.
- **K4** check options are `LmerControl` fields (R names, `.` -> `_`).
- **K5** check "stop" -> ValueError, "warning" -> warnings.warn, message -> logger.
- **K6** shortcut: rank(Z) by SVD with R's tolerance (R: sparse QR, CSparse).
- **K7** rescaled X: fit/fixef as R; vcov/model_matrix/summary raise (R unscales).
Supersedes D9's "rank-deficient X raises" and D10 TD4 (ldW = 0).

## D16 — `DESIGN` predict / simulate / R's RNG (Track L, WP-PRED) `DECIDED`

`lme4python/prediction.py` ports lme4 2.0-6 predict.R (`predict.merMod`,
`mkNewReTrms`, `levelfun`, `.simulateFun` for LMMs, `isRE`) and utilities.R
(`mkDataTemplate`, `mkParsTemplate`); `lme4python/rrng.py` ports R 4.5.3's
default RNG (`set.seed` scrambling, Mersenne-Twister, `unif_rand` fixup,
Inversion `norm_rand` with 2^27 refinement, `qnorm` AS 241 r <= 27). Bitwise vs R:
29 predict and 21 simulate calls on 7 fits (crossed, nested, 3 terms, cs/diag,
fixed factors, newdata with unseen levels), 9 error messages, the RNG on 40 seeds,
de novo simulation (`tests/test_predict.py`, fixtures `predict/`).
R's arithmetic order is kept: `X %*% beta` = BLAS dgemv; `b %*% Zt`,
`t(Lambdat %*% Zt) %*% u` = CHOLMOD sdmult/ssmult order; new levels ordered as
R's xlev (fit's levels, then unseen ones by appearance).
- **L1** `re_form`: None = NULL (all), `math.nan` / `"~0"` = NA (none), formula string.
- **L2** `predict` -> ndarray (names dropped, as E2).
- **L3** RNG state global like `.Random.seed` (`rrng.set_seed`, `get_random_seed`,
  `set_random_seed`); only R's default kinds.
- **L4** `simulate` -> `SimFrame(columns, row_names, seed)`.
- **L5** a str column that was a factor keeps the fit's levels in newdata (R's
  `character` columns would take newdata's levels).
- **L6** `mkDataTemplate` grouping columns: int labels (gl() level order).
- **L7** `simulate("<formula>", newdata=, newparams=)` = R's simulate.formula.
- **L8** module `prediction.py` (pitfall 22).
Not ported: setParams for fits (`newparams`), `se.fit`, NA in newdata, predvars
(`poly`/`scale` with newdata), fits with `contrasts=` with newdata (guarded).

## D17 — `DESIGN` Model comparison (Track M, WP-CMP) `DECIDED`

`lme4python/compare.py`: `anova` (several models: LRT table with REML refits;
one model: sequential F table), `drop1`, `update` / `update_formula`, `refit`,
`refitML`, `AnovaTable` + `print_anova` (print.anova/printCoefmat/format.pval).
`lme4python/minqa.py`: minqa 1.2.8 bobyqa (Powell's Fortran) — refitML's optimizer,
also `optwrap(optimizer="bobyqa")`. `lme4python/pchisq.py`: nmath pgamma for
anova/drop1 p-values. All bitwise vs genuine R (tests/test_compare*.py, fixtures
compare/): every devfun call of 10 traced refits, 9 bobyqa problems, 4307 pchisq
values, 15 anova/drop1 tables and texts; multi-term summary/print/coef (D12 left
them out) on 14 fits.
- **M1** R named vector with repeated names (getME Tp of `||`): list of pairs.
- **M2** anova row names: `model_names=`, default R's fallback MODEL1.. (no warning).
- **M3** significance legend with UTF-8 curly quotes (R's UTF-8 output).
- **M4** `AnovaTable(columns, row_names, heading)`, NA -> nan.
- **M5** `m.call` = formula, REML, data (identity for anova), control/contrasts if given.
- **M6** refit replaces the frame column only for a bare response name.
- **M7** drop1 scope: term labels or a formula; sumFun/trace not implemented.
- **M8** `fixed_part(assign_out=)` gives R's assign + term labels.
minqa's RESCUE is not ported (minqa passes an uninitialised X; NotImplementedError).

## D18 — `DESIGN` Diagnostics (Track N, WP-DIAG) `DECIDED`

`ranef(m)` with conditional variances (R's default condVar=TRUE), residual types,
`hatvalues`, `cooks_distance`, `rstudent`, `rePCA` (+ summary importance): bitwise
equal to R on 11 cases (single/multi-term, crossed, nested, ||, cs/diag, weights +
na.exclude, ML/REML; `tests/test_diagnostics.py`, fixtures `diagnostics/`).
- **N1** `RanefFrame.postVar` (array nc x nc x nlevels, or dict for a factor with
  several terms, R's names); `drop=True` -> `RanefVector` (dict + `.postVar`).
- **N2** one term per factor: ported C++ `merPredD::condVar` (C API v5); several:
  R's Matrix path (cholmod_spsolve + ssmult order), not the C++ (1 ulp apart).
- **N3** C API v5 `merPredDL` -> `_capi.CHMfactor` (R's dCHMsimpl slots).
- **N4** `diagnostics.chm_solve`: CHOLMOD simplicial LL' solve ported, incl. its
  1/2/3-column chains and the 4-RHS kernel without 3-chains; supernodal refused.
- **N5** `rePCA` -> dict of `Prcomp(sdev, rotation, center, scale)`, `.summary()`.
- **N6** Python names: `cooks_distance`; `residuals(type, scaled)`, match.arg.
- **N7** LAPACK (dgetrf/dgecon/dgetrs/dgesdd) from the OpenBLAS R's Matrix uses;
  `rankMatrix` via numpy SVD (shortcut).

## D19 — `DESIGN` Optimizers (Track P, WP-OPT) `DECIDED`

`lmerControl(optimizer=)` accepts `"nloptwrap"` (default), `"bobyqa"` (minqa
port, D17), `"Nelder_Mead"` (lme4's C++ `src/core/optimizer.{h,cpp}`, verbatim,
C API v5 `lme4_NelderMead_*` = CALLDEF `NelderMead_*`; R wrapper
`lme4python/optimizer.py`) and `None` (R NULL: no optimization). `start=` and
`verbose=` as R; `allFit`/`summary_allFit`/`print_allFit` (`lme4python/allfit.py`).
All bitwise vs genuine R (`tests/test_optimizers*.py`, fixtures `optimizers/`):
29 traced fits, 3 allFit runs, 2 `optwrap(adj=TRUE)` calls, console text.
- **P1** NM in C (CALLDEF mirror; `Golden`, `NelderMead_evals` not exposed).
- **P2** NM verbose lines: C++ `std::cout` -> fd 1 (not `sys.stdout`); other
  optimizers' output -> `sys.stdout`; messages -> logger (C4).
- **P4** `start`: number/sequence = numeric vector, dict = named list; kept in `m.call`.
- **P5** `Nelder_Mead` returns R's list (`NM_result`); exact control names (shortcut).
- **P6** `AllFit(fits, fit, optCtrl, time)`, `SummaryAllFit`; unavailable
  optimizers dropped as R drops uninstalled ones (nlminbwrap not ported:
  PORT closure 23 routines / 1,517 Fortran statements; optimx out of scope).
- **P7** `optimizer="none"` -> R's deprecation error.
Finding: NM's FtolAbs/FtolRel/XtolRel are inert in lme4 2.0-6.

## D20 — `DESIGN` Follow-ups (Track Q) `DECIDED`

`influence(m)` (leave-one-group-out refits via update(), lme4 2.0-6
influence.merMod) with `dfbeta`/`dfbetas`/`cooks_distance` of it; `lmer(start=)`
(R's getStart, nAGQ = 0); `predict(m, newdata)` reading columns through
`rformula.data_column` (Categoricals, NA as predict's default na.pass); print/summary
`Weights:`/` Offset:`/` Subset:` lines and `fit warnings:`. All bitwise / byte-exact
vs genuine R (tests/test_followups.py, fixtures followups/: 7 influence cases, 25
predict calls, 8 texts, start=).
- **Q1** `InfluenceMerMod`: fixed_effects, fixed_effects_sub, var_cov_comps,
  var_cov_comps_sub, vcov, vcov_sub (n x p x p), groups, deleted, converged,
  function_evals; `hat` only for do_coef=False.
- **Q2** `start`: array (par) or dict with "par"/"theta"; kept in m.call.
- **Q3** print lines of arguments given as arrays are omitted (no R expression; as H6).
- **Q4** influence: parallel="no" only; several `groups` columns not implemented.
- **Q5** predict: na.pass only; NA in interaction/nested grouping factors not implemented.
- optinfo$warnings never holds our C3 warning (R has none there).

## D21 — `DESIGN` Large models, CHOLMOD paths (Track R, WP-HARD) `DECIDED`

InstEval `y ~ service + (1|s) + (1|d) + (1|dept:service)` (ML; AMD, supernodal),
a 2000x2000 random crossing `y ~ 1 + (1|a) + (1|b)` (ML; METIS, supernodal) and
InstEval `y ~ service + (1|s) + (service|d)` (REML; METIS, supernodal): lFormula
arrays, every devfun call, fit and R's final CHOLMOD factor (type, perm, every
slot incl. L@x) bitwise equal to genuine R (`tests/test_large.py`, fixtures
`large/`, data `tests/data/*.csv.gz`).
- **R1** OpenBLAS's thread count changes R's own bits on supernodal models (L@x;
  theta at 1 vs 128 threads); R and we agree at 1, 4, 128. Fixtures and tests pin
  1 thread (generator requires OPENBLAS_NUM_THREADS=1; test sets it at run time).
  The package does not set threads (R does not).
- **R2** large arrays as md5 of R's bytes; data as gzip CSV (mtime 0, reproducible).
- **R3** pytest marker `slow` (registered, not skipped: default suite ~38 s).
- METIS does not use R's RNG (GKlib MT seeded 4321 per call; `gk_RandomPermute`,
  the only shim user, has no call site): `make test-metis-rng`; ESCALATION_R.
- C API `LME4_ERR_RUNTIME` run vs genuine R errors ("Downdated VtV is not positive
  definite" from lmer with a duplicated X column kept; "logic error in
  updateLamtUt" from merPredDCreate): `tests/test_large_errors.py`.
- Performance (1 thread): InstEval R 3.7 s, ours 5.9 s (78% in the C devfun, which
  factorizes L twice per call as upstream); 128 threads ~2x slower for both.

## D22 — `DESIGN` nlminbwrap / PORT nlminb (Track S, WP-OPT) `DECIDED`

`lmerControl(optimizer="nlminbwrap")` and `lme4python.nlminb.nlminb` (R 4.5.3
stats::nlminb for bounded problems without derivatives: nlminb.R, port.c, PORT
DRMNFB + 22 routines) in Python (`lme4python/nlminb.py`). Bitwise vs genuine R
(`tests/test_nlminb*.py`, fixtures `nlminb/`): 27 nlminb calls (every call's x, f
and R's whole iv/v state), 12 traced lmer fits; plus 3,000 random problems vs R's
compiled stats.so (debug check).
- **S1** Python, not C (IEEE floats in source order = gfortran -O2 nocona, no FMA;
  no C API/Makefile change). ddot/dnrm2 via OpenBLAS (`linpack`).
- **S2** R's binary wins over the Fortran's meaning: DL7TVM with aliased X/Y
  stores X(I)=0 before reading Y(I) (zeros in R).
- **S3** DD7DGB's uninitialised NRED (R: a heap pointer = positive subnormal,
  different per process) emulated as 5e-310; fixtures write NA there.
- **S4** no finite bound (DRMNF) or gradient/hessian: NotImplementedError.
- **S5** `nlminb` returns a dict with R's names; control names R's, pmatch'ed.
- **S6** `nlminbwrap` exported (lme4 exports it).

## D23x — `DESIGN` Confidence intervals (Track O, WP-CI) `DECIDED`

`lme4python/confint.py` (confint, Wald, confint.thpr), `profiling.py` (profile.merMod,
devfun2, getVC/setVC/semichol, getProfPar/convParToProfPar, varianceProf, logProf),
`bootmer.py` (bootMer + error factory, boot 1.3-32 boot.ci perc/norm/basic,
confint.bootMer), `splines.py` (R's splines: interpSpline, backSpline, predict),
`qgamma.py` (nmath qchisq), `rlapack.py` (R's solve/chol/eigen via OpenBLAS LAPACK).
Bitwise vs genuine R on 6 fits (sleepstudy ML/REML, Dyestuff, Penicillin crossed,
Dyestuff2 singular, diag()): Wald, the whole profile table and splines, profile CIs,
varianceProf/logProf, 40 bootstrap replicates + seed + message tables, boot CIs
(tests/test_confint.py, fixtures confint/).
- **O1** `ConfInt(values, rownames, colnames)` (R matrix with dimnames).
- **O2** parm/which: names, "theta_", "beta_"; integers raise (as E2).
- **O3** `Profile(columns, par, forward, backward, lower, upper)`; `.par` as strings.
- **O4** `BootMer(t0, t, R, names, seed, mle, statistic, bootFail, boot_fail_msgs,
  boot_all_msgs)`; FUN returns dict or 1-d array.
- **O5** confint messages via the lme4python logger (C4). **O6** modules
  profiling.py/bootmer.py (pitfall 22).
- **O7** not implemented: varcov scales, signames=FALSE, cs/ar1 in profile/boot,
  prior weights in fixed-effect profiles (needs lm_setWeights), parallel, verbose,
  semiparametric bootstrap. **O8** NotImplementedError inside bootMer propagates.

## D24 — `DESIGN` Combination matrix (Track T) `DECIDED`

`tests/test_matrix.py` + `tools/gen_fixture_matrix.R`: 19 fit configurations
(weights, offset, subset, na.exclude/na.omit with NAs, NA in subset, REML/ML,
bobyqa/Nelder_Mead/nlminbwrap, diag/cs/ar1, factor fixed effects, crossed, nested) x
19 post-fit cells (summary/print text, vcov, confint Wald/profile/boot, update, anova,
refitML, refit, predict (+newdata, re.form = NA), simulate, ranef(condVar), influence,
allFit + summary + print) = 322 cells, all equal to genuine R (values bitwise, text
byte-exact minus H6 lines, R's error messages, R's warnings and messages in order).
80 failed before; fixes are ports (Track T notes).
- **T1** one fixture directory per configuration (`tests/fixtures/matrix/<config>/`).
- **T2** cell = values + text + error + conditions (warnings, logger messages).
- **T3** `simulate(na_action=)` strings ("na.exclude", "na.omit", "na.pass",
  "na.fail"), None = R's missing; `SimFrame.na_action` (attr "na.action").
- **T4** `refit(m, simulate(m))` honours the SimFrame's na_action (R's idiom; fails
  on na.exclude fits in R too); a dict is a list without attributes.
- **T5** NA comparisons only at the top of `subset=` (all-NA rows `NA`, `NA.1`, ...).
- **T6** profile cells skipped unless `-m slow`.
- **T7** `simulate(newdata=)` of an na.exclude fit: NotImplementedError.
Finding: R's fixed-effect profile of a weighted fit uses unit X weights
(`setWeights` leaves sqrtXwt); ported.

## D25 — `DESIGN` Leftovers sweep (Track U) `DECIDED`

`predict(se_fit=True)`, `vcov(full=True)`, `terms`, model.matrix attributes, the
remaining `getME` names, a per-context trace hook; bitwise / byte-exact vs genuine
R on 14 fits (`tests/test_leftovers*.py`, fixtures `leftovers/`): 48 se.fit calls
(incl. R's 4 errors and its partial-re.form quirks), vcov_full, terms x 3, model.matrix
assign/contrasts, getME L/ST/Tlist/Ztlist/mmList/devfun/devarg/ALL.
- **U1** `predict(se_fit=True)` -> `PredictSE(fit, se_fit)`.
- **U2** `model_matrix(m)` -> `ModelMatrix` (ndarray subclass: `colnames`, `assign`,
  `contrasts`; derived arrays carry None); `type="random"`/`"randomListRaw"`. Supersedes H8.
- **U3** `terms(m, fixed_only=None, random_only=False)` -> `rformula.Terms` (no predvars).
- **U4** `vcov(full=True)` -> ndarray; `vcov_full(m)` -> (ndarray, R's names).
- **U5** getME: L -> CHMfactor, ST/Tlist -> dict, Ztlist -> dict of CSC, mmList -> dict
  of ModelMatrix, devfun -> callable on the fit's live C objects (as R's pp$ptr()),
  devarg -> dict, glmer.nb.theta -> nan, ALL -> dict. Supersedes H3's list.
- **U6** `driver.TRACE`/`_phase`: ContextVars behind module properties (D10 C5).
- se.fit order: vcov_full via dgesv, cholmod_spsolve, dgemm, sdmult, aat; quad.tdiag
  via ssmult (sdmult once Cmat is padded) and Matrix rowSums; dense arrays (shortcut).
- CHOLMOD error handler: D6 "Open" analysed, ESCALATION_U (R warns, we are silent).

## D25 — Owner decisions on escalations E2, E3, E5 `DECIDED`

- **E2** `subset=` integer arrays are Python 0-based indices with numpy semantics
  (deviation from R's 1-based, chosen by the owner); index k behaves as R's row k + 1.
- **E3** `fitted()`/`residuals()` stay plain `ndarray`; R's names live on the model.
- **E5** the C core installs a CHOLMOD error handler (R's text) and the C API gets a
  warning channel; CHOLMOD failures become exceptions, not crashes (Track V).

## D26 — Owner decisions E1, E4 + build fix `DECIDED`

- **E1** lme4 bug (also on master 2.1-1): `merPredD::d_ldRX2` is read uninitialized
  when p = 0. Our core gives the three scalar members default initializers (= 0.);
  p = 0 models are supported. Upstream issue: `docs/upstream/lme4-issue-ldRX2-uninitialized.md`.
- **E4** `src/compat/R_ext/Random.h` is a tripwire: R's RNG is not available in C, its
  only user (`gk_RandomPermute`) is never called; if it ever is, abort with a message.
- **Build fix** (found at E1/E4): recipe-less *pattern* rules do not add prerequisites
  in GNU make, so header edits never rebuilt the core, and shim edits never rebuilt
  SuiteSparse. Now explicit: `$(CORE_OBJ): $(CORE_HDR)`, `$(OBJ): <compat headers>`.
  Fresh-clone validations always built from scratch, so reported results stand.

## D27 — `DESIGN` CHOLMOD error handler + C API warning channel (Track V, E5) `DECIDED`

As R (Matrix 1.7-5 `M_cholmod_start`, stubs.c): the `lme4CholmodDecomposition`
constructor installs a CHOLMOD error handler. status > 0 -> warning
`CHOLMOD warning '<msg>' at file '<file>', line <n>`; status < 0 -> the C API call
fails with LME4_ERR_RUNTIME and `CHOLMOD error '<msg>' at file '<file>', line <n>`
(thrown after CHOLMOD returns: checks after analyze, factorize_p, solve; first error
wins). `__FILE__` as R's build: `-fmacro-prefix-map=vendor/suitesparse/CHOLMOD/=`
(instructions of all vendor objects unchanged). C API v7: `lme4_last_warning_count()`,
`lme4_last_warning(i)` = the last call's warnings (thread-local, reset per call);
`_capi._check` emits them with `warnings.warn` before raising (C4).
- **V1** count + indexed getter (not a joined string). **V2** warnings before the
  exception; Python's default filter dedups per location (R: "There were N warnings").
- **V3** first CHOLMOD error wins; no C++ exception through C frames.
- **V5** NULL from cholmod_solve without a handler call -> "cholmod_solve failed" (R: crash).
- **V6** genuine-OOM test vs R is opt-in (`-m slow`).
Evidence: warnings byte-equal to R's per devfun call (test_leftovers); a genuine
CHOLMOD out-of-memory in R and Python gives the same text (fixture cholmod_handler/oom,
test_cholmod_handler.py); C test: 34 + 10 forced CHOLMOD allocation failures -> R's
text, no crash (old core: segfault). Makefile: header deps fixed (`$(CORE_OBJ): $(CORE_HDR)`).

## D28 — `DESIGN` Track W `DECIDED`

### D12 — Build system: Zig 0.17.1 replaces the Makefile (2025-11-28)

Options: (a) keep GNU make; (b) a Zig `build.zig`. Choice: **(b)**, installed as
a dev-only tool via anyzig (`.minimum_zig_version = "0.17.1"`); the shipped
package has no Zig runtime dependency. Artifacts keep the Makefile's names
(`libsuitesparse.a`, `liblme4core.a`, `liblme4core.so`) and flags; the default
target is baseline x86-64 to match R's gcc build (FMA control in TRACK_W_NOTES).
The `.so` installs to `zig-out/lib/`; `lme4python/_capi.py` looks there first,
then `build/`, with `LME4PYTHON_LIB` still winning. BLAS/LAPACK are a build
option `-Dblas-dir=` (dev default: this machine's conda) to be replaced by
packaging.
Build-system note (orchestrator, at the Track W merge): the Makefile is gone. Older
DESIGN entries that cite `make`, `make core`, `make shared`, `make test` or
`make test-*` refer to `zig build` / `zig build test` / `zig build test-*` now.

## D29 — `DESIGN` Packaging: wheel + sdist (Track X) `DECIDED (BLAS: E6 = A openblas+tolerance)`

hatchling backend + `hatch_build.py`: `python -m ziglang build` (ziglang==0.17.1)
`-Dtarget=x86_64-linux-gnu.2.28 -Dcpu=baseline -Dblas=scipy-openblas -Drpath=$ORIGIN`;
`liblme4core.so` + scipy-openblas32 0.3.33.0.0 (`libscipy_openblas.so`, libgfortran,
libquadmath, their LICENSE.txt) vendored into `lme4python/_lib/`; tag
`py3-none-manylinux_2_28_x86_64` (auditwheel: consistent with manylinux_2_27). Runtime
deps numpy, nlopt==2.11.0; Python >= 3.10 (measured: nlopt 2.11.0 wheels are cp310+).
CHOLMOD's BLAS names are mapped by macros (`dgemm_` -> `scipy_dgemm_`, build option
`-Dblas=scipy-openblas`); Python's ctypes BLAS calls fall back to `scipy_<name>`.
The dev build (conda OpenBLAS) is unchanged and stays the bitwise reference. Installed
wheels are bitwise vs R except the BLAS `ddot` paths; for the 24 measured cases only,
`tests/blas_tolerance.py` compares with rtol+atol when `_capi.blas_kind() ==
"scipy-openblas"` (E6 option A): poly/contr.poly X and the fits built on them, and the
`nlminb` final optimum (`par`/objective, no trace) instead of bits. All other tests and
the whole dev build stay exact. sdist: sources + vendor, no tests. Test installed copies
with `tools/test_installed.sh`.

## D30 — Track Y1: glmer C++ core and its nmath subset `DECIDED`

lme4 2.0-6's glmer C++ core is ported verbatim (R-API removal only):
`glmFamily.{h,cpp}` (C++ families/links; R-callback paths throw "family/link
not supported"), `glmResp` restored in `respModule.{h,cpp}`, and the
`external.cpp` entries `pwrssUpdate`/`glmerLaplace`/`glmerAGQ` plus the
`glm_*`/`glmFamily_*` methods, as C API v8 (arrays owned by the caller, column
major, 32-bit ints, return codes + `lme4_last_error()`). The nmath functions
the families need are a standalone C port in `src/compat/lme4_nmath.c` under
`Rf_*` names — no `libRmath`, no R at runtime. Families/links are selected by
`family`/`link` strings, not R's `family` object; anything else fails cleanly.
Fixtures (`tests/fixtures/glmer_core`, generator
`tools/gen_fixture_glmer_core.R`) record the pp/resp state before R's
`.Call(glmerLaplace, ...)` and the post-PIRLS state, so tests can rebuild the
objects and call the same entry. Both binomial-logit (nAGQ 0/1) and
poisson-log (nAGQ 0/1) are bitwise. Port nmath functions verbatim from the R
4.5.3 sources: a mathematically equivalent but differently-rounded form
(e.g. `plogis`) shows up as a 1-ulp PIRLS drift.

## D31 — Track Y2: glmer() Python glue `DECIDED`

`glmer()` is ported as R's glue: `family` is resolved from a name, an R-style
`c(family, link)`, a mapping or an object with `.family` (quasi families and
unknown names/links raise R's messages); families/links become the C core's
`family`/`link` strings (D30). `mkGlmerDevfun` runs the `nAGQ=0` fast stage
(bobyqa) then `updateGlmerDevfun` rebuilds it with the fixed effects in the
parameter vector (Nelder_Mead), exactly as R. GH quadrature for `nAGQ>1` is
R's `GHrule` table. The result extends `LmerMod` with `GLMM`, `family` and
`beta`; `beta` is stored because `pp$beta(1)` is not the fitted fixed effects
for `nAGQ>0`, and `deviance` for a GLMM is
`sum(residuals(type="deviance")^2)` rather than the C core's `resDev()`.
Evidence: `tests/fixtures/glmer_opt`, `tests/fixtures/glmer_ghrule`,
`tests/test_glmer.py` (23 tests, devfun trace and fit quantities bitwise).

## D32 — `DESIGN` Track Y3 `DECIDED`

### D32 — Track Y3: glmer post-fit; predict/simulate use the R stats family link

`summary.merMod`/`print.merMod` for a GLMM use the z-based
`printCoefmat` (no `t`, no residual SE), `useScale = FALSE`, a Family line and
Hessian-based `vcov` (`calc.vcov.hess` = finite-difference Hessian of the
deviance, `solve` after dropping the first `ntheta` rows/cols, symmetric
`h + t(h)`). `predict(type="response")` and `.simulateFun`'s `musim` use
`object@resp$family$linkinv`, the R **stats** family link, which for
binomial-logit is `exp(x)/(1+exp(x))` — not `plogis`/lme4's C++ `logitinv`
(1 ulp apart). lme4python keeps a separate `glmer.linkinv` implementing the R
stats link for the Y3 scope and falls back to the C++ link otherwise; PIRLS
itself still uses the C++ link. The `Data:`/`Weights:`/` Offset:` lines in
R's printed call cannot be reproduced (Python does not carry the data object
name or the deparsed array expressions; DESIGN H6/Q3), so they are dropped in
the text comparison. Evidence: `tests/fixtures/glmer_post` (generator
`tools/gen_fixture_glmer_post.R`), `tests/test_glmer_post.py` (47 tests;
bitwise, Gamma included (core wrss, C API v9).

## D33 — `DESIGN` Track Y4: glmer.nb `DECIDED`

`glmer_nb(formula, data, interval=None, tol=5e-5, verbose=False, nb_control=None,
initCtrl=None, **glmer_kwargs)` ports lme4 2.0-6 R/nbinom.R (glmer.nb, optTheta,
refitNB, setNBdisp, getNBdisp, est_theta) with MASS 7.3-65 theta.ml /
negative.binomial, R 4.5.3 optimize() (Brent_fmin + final f(val)), nmath
digamma/trigamma (dpsifn m=1) and rnbinom_mu, in lme4python/glmernb.py. The NB
family is a `GlmerFamily` with an optional `theta` (R keeps `.Theta` in the
family environment; the C core takes it at construction); `negative_binomial()`
builds MASS's name `Negative Binomial(<format(round(theta, 4))>)`. R's quirks
are kept: `initCtrl$theta` re-enters glmer.nb (its own poisson fit and
theta.ml) instead of skipping them; `c(control, nb.control)` means `control`
wins; factory() re-issues only the last refit's warnings. A partial `initCtrl`
takes the defaults for missing keys (R would fail). GLMM refit is
`glmernb.refit_glmm` (no newresp). Where R calls exp/log on vectors, use libm
(`math.exp`/`math.log`), not numpy (pitfall 115). Evidence:
tests/fixtures/glmer_nb (tools/gen_fixture_glmer_nb.R), tests/test_glmer_nb.py
(29 tests; devfun traces, theta iterations, fit, summary/print text, accessors,
simulate, verbose text: 0 ulps / byte-exact on grouseticks and MASS::epil).

## D34 — Plots: plot-data functions + thin optional renderers `DECIDED` (owner, 2026-11-29)

Question: lme4 draws with lattice (12 methods). Do we ship plotting, and how?
Facts (2026-11-29): scipy 1.18.1 and statsmodels 0.15.0 do **not** depend on
matplotlib (only `doc`/`dev` extras); scipy computes and returns data, its few
plotting functions import matplotlib inside the function, take `ax=None` and
return the Axes (`stats.probplot` returns the data and draws only if given a
`plot` object); statsmodels keeps plots in `statsmodels.graphics`, and its
`MixedLM` has no plot methods. A matplotlib artist stores its data exactly
(`get_xydata()` bitwise), pixels are not portable (fonts/versions).
Options: (a) no plots; (b) data functions only; (c) (b) + thin renderers;
(d) a full lattice-like graphics package.
Choice: **(c), scipy-style.** For each lme4 plot, a pure-numpy `*_data`
function returning exactly the numbers R's trellis object holds / its panel
draws, graded **bitwise** vs R. Tier-1 renderers only (`plot(model)`,
`qqmath(model)`, `dotplot(ranef)`, `qqmath(ranef)`, `xyplot(profile)`): import
matplotlib inside the function, **matplotlib is not a declared dependency (not
even an extra)**, clear ImportError message if missing. Single-panel: `ax=None`;
multi-panel: `axes=None` (a sequence, one per R panel); only when not given,
create them with `matplotlib.pyplot.subplots` (as scipy/statsmodels do), else
never touch pyplot. Return the Axes (a list for multi-panel).
Renderers are tested by data (artists hold the `*_data` output, labels = R's
strings), never by pixels. Lattice look is not imitated.

## D35 — `DESIGN` Track Z1: GLMM inference (profile, bootMer, confint, refit newresp) `DECIDED`

`profile`, `confint(method = "profile" | "boot")`, `bootMer` and `refit(m, newresp)`
for glmer / glmer.nb fits port lme4 2.0-6's GLMM branches: devfun2 over
`getME(m, "devfun")` (= a fresh `mkGlmerDevfun` at the fitted theta; nAGQ 0 gives R's
`theta size mismatch` error), fixed effects profiled in the main loop, the fit's stage-2
optimizer; refit's `newresp` path incl. the two-column binomial branch; bootFun without
sigma for no-scale families. Bitwise vs R (tests/test_glmm_inference.py, fixtures
glmm_inference/, tools/gen_fixture_glmm_inference.R): cbpp nAGQ 0/1/2, weighted
proportions, grouseticks poisson, epil glmer.nb. Fixed on the way: `rpois` Step Q
uniform, `var()`'s long double deviations, glmer's `call$control` (only when given).
- **Z1-1** R's GLMM devfun2 writes into the fit's own `Lambdat` (after `confint(m)`,
  R's `ranef(m)` is 0); Python copies (D9) — ESCALATION_Z1, owner to confirm.
- **Z1-2** binomial matrix simulations: `prediction.sim_list(sf)` = R's `ss[[k]]`.
- **Z1-3** not ported: factor `newresp`, `newweights`, two-column `newresp` with prior
  weights (needs C API `lm_setWeights`).

## D36 — `DESIGN` Track Z3 `DECIDED`

### D35 — `DESIGN` Plot data structure + renderers (Track Z3) `DECIDED`

`lme4python/plots.py`: `plot_merMod_data`, `qqmath_merMod_data`,
`dotplot_ranef_data`, `qqmath_ranef_data`, `plot_ranef_data`, `xyplot_profile_data`,
`densityplot_profile_data`, `dotplot_coef_data`, `plot_coef_data`, `plot_allFit_data`;
renderers (D34) `plot_merMod`, `qqmath_merMod`, `dotplot_ranef`, `qqmath_ranef`,
`xyplot_profile`. Bitwise / byte-equal vs the drawing calls R makes when printing the
trellis objects (traced lattice primitives; fixtures `plots/`, tests
`tests/test_plots*.py`) on sleepstudy, Penicillin, cbpp.
- **Z1** plot = `{"xlab", "ylab", "main", "panels": [{"strip", "x", "y", "draw"}]}`
  (+ `ylevels`, profile `xlim`/`name`); `draw` = R's primitives in order: grid,
  points, lines, segments, text, abline (a, b), hline, vline. R lists of plots → dict.
- **Z2** expression labels = R's deparse; recycled scalars = full arrays; NA = NaN.
- **Z3** renderers: single panel `ax`, multi `axes` (flat, one per R panel); plot_merMod
  takes the one matching its panel count. matplotlib never imported at module level.
- **Z4** lattice's draw-time range = `lo + (hi - lo)` (grid units), not `x.limits`.
- **Z5** limits of the port: numeric `id`, default form (+ `| var`), profile `which`
  None/"theta_"/"beta_", no failed-spline fallback, no splom (`splom.thpr`,
  3-term `plot(ranef)`), no lmList plots; `plot(coef)` with one varying column raises
  R's error; plot.allFit labels in code-point order (D9 B2).

## D37 — `DESIGN` Track Z2: user-facing helpers `DECIDED`

Ported (bitwise vs genuine R on sleepstudy, cbpp, grouseticks, Penicillin, Pastes;
`tests/test_helpers_*.py`, fixtures `helpers/`, generator `tools/gen_fixture_helpers.R`):
vcconv (`vcconv.py`), formula tools + isNested/factorize (`formula_tools.py`),
getData/fortify_merMod/rstandard/mkVarCorr/getL/getReCovs/anyStructured/glFormula/GQdk
(`helpers.py`), lmList with lm/glm fits and its methods (`lmlist.py`, stats subset in
`lmfit.py`: Cdqrls = LINPACK dqrls/dqrsl, lm.fit, lm.wfit, summary.lm, confint.lm,
glm.fit, summary.glm), nmath pt/dt/qt + TOMS 708 (`pt.py`).
- **Z2-1** vcconv: a vector with R's `clen` attribute is `ClenVector` (ndarray +
  `.clen`); R's element names ("11", "12", ...) dropped; R's list of matrices (names
  "1", "2", ...) a Python list; a length that is not a triangle number raises
  ValueError (R recycles with a warning).
- **Z2-2** formula tools take a formula string or a term string and return R's
  `deparse1()` of the result (`findbars`: list of str, None = NULL); lme4's one-time
  "moved to the reformulas package" warning is not issued (no such Python package);
  `reOnly` has no `doublevert_split` (R errors on it), `bracket=False` not implemented.
- **Z2-3** `getData(m)` is the object passed as data (`m.call["data"]`);
  `fortify_merMod` returns a dict: the data's columns plus `.fitted`, `.resid`,
  `.scresid`, R's "replacement has n rows" error.
- **Z2-4** `mkVarCorr` returns `VarCorrMerMod` with `useSc = relReCovs` (R: a plain list
  with attribute `sc`); `cnms` as F2's list of pairs or a dict.
- **Z2-5** `lmList(formula, data, family, subset, weights, offset, pool, warn)` ->
  `LmList4(fits, call, pool, groups, origOrder, groupsForm, warningMsg, family)`; fits
  are `lmfit.LmFit` (None = failed group). `coef`, `ranef` -> `RanefFrame`; `fixef`,
  `sigma` are properties (as LmerMod); `summary` -> `SummaryLmList` (R's 3-d arrays
  groups x 4 x coef, cov groups x coef x coef); `confint` -> `LmListConfint(values,
  dimnames)`; `str()` prints R's text without `data =` (H6; the call line's line breaks
  then differ from R's only in spaces). The generic `coef`/`summary`/`confint`/`ranef`
  dispatch on `LmList4`. R's NA is carried as R's NA_real_ bits (`lmfit.NA_REAL`), apart
  from NaN.
- **Z2-6** `rstandard` (R: method for glmer only) raises TypeError with R's message
  for lmer fits; `hatvalues` warns for GLMMs and `rstudent` uses rstudent.glmerMod.
- **Z2-7** `getL` warns R's deprecation text as a UserWarning (C4), returns getME "L".
- **Z2-8** `glFormula` returns `GlFormula` (LFormula + `family`); a gaussian-identity
  family returns `lFormula(...)` (REML TRUE), as R.
- **Z2-9** `GQN(d, k)` / `GQdk(d, k, GQN=None)`: lme4's GQN table shipped as package
  data (owner E8): `lme4python/data/GQN.f8.z` + `GQN.index` from
  `tools/gen_gqn_table.R`, because it cannot be regenerated bitwise (tabulated 1-D
  rules; SparseGrid's Smolyak sums give other weight bits). R's vector entries are
  1-D arrays. `GQN=` still accepts a callable.
- **Z2-10** (owner E9, extends E6 A) lmList tests on scipy-openblas wheels compare with
  per-quantity measured tolerances (`tests/test_helpers_lmlist.py`); dev builds bitwise.

## D38 — `DESIGN` Track M1: upstream lme4 2.0-6 -> 2.1-0 `DECIDED`

The oracle and the port follow **lme4 2.1-0** (CRAN, 2026-10-23). The oracle is lme4 2.1-0
built from the CRAN source in the main conda R library with R's Makeconf flags (gcc 15.2,
`-O2 -march=nocona -mtune=haswell`, lme4's `-DNDEBUG -DEIGEN_DONT_VECTORIZE`), against
RcppEigen 0.3.4.0.2 (= D4's Eigen), all other dependencies unchanged. Control: 2.0-6 built
the same way reproduces every 2.0-6 fixture byte (but the uninitialized p = 0 `ldRX2`, E1),
so the compiler change (conda-forge used gcc 14.3) moves nothing; every fixture move is
2.0-6 -> 2.1-0. 2.0-6 stays available as `R_LIBS=/home/psoler/.local/R-lme4-2.0-6`.
`tools/regen_fixtures.sh` runs every generator; re-running gives identical bytes.

Ported (all bitwise vs genuine R 2.1-0, debug/safe/fast builds; TRACK_M1_NOTES):
- C++ (`src/core`, `src/capi`, C API v10): `glmResp` dispersion `phi` (working weights
  `sqrt(w / (phi V))`, deviance `/ phi` in the PIRLS step), `profilePhi` (PIRLS, the moment
  loop on phi for Gamma/gaussian/inverse.gaussian, then **updateXwts + updateDecomp at the
  accepted mean** before Laplace/AGQ: every GLMM estimate moved), `Laplace() - 2` for
  free-dispersion families, AGQ's fit term from `Laplace()`, `glm_phi`;
  `glmerLaplace`/`glmerAGQ` take `dispProfile, maxPhiIter, qEff` (CALLDEF 9/10 args).
- R glue: `glmerControl(disp_method = "moment" | "old/buggy", maxPhiIter = 100,
  disp_dof_correction = TRUE)` (R's validation and messages), `computeQEff`, sigma = the
  profiled phi, devcomp `dims` + `dispProfile, maxPhiIter, qEff` (NA for lmer), refit's
  settings from `dims`, `updateStart` (par, not mkPar(theta)), `optwrap`'s `last_par` and
  restart_edge's `par0`, `vcov` drops `getParLength` (not `length(theta)`) rows,
  `.rhoFallback` (cs/ar1 zero variance -> rho NA + warning), refit's newresp rows,
  `profSplines` (monotone Hermite fallback), profile's `shiftpar` at a bound,
  `confint.thpr` bounds by name.
- **M1-1** dims NA (integer NA in R) is `math.nan` (TD2); GLMM `qEff` an int or nan.
- **M1-2** `LmerControl` gains `disp_method`, `maxPhiIter`, `disp_dof_correction` (R has
  them in glmerControl only; `lmerControl(disp_method=)` is accepted, R: unused argument).
- **M1-3** `computeQEff` rank: numpy SVD with R's tolerance (shortcut, as checkZrank; R:
  Matrix's sparse QR). R's out-of-memory fallback warning not ported.
- **M1-4** not applicable without R environments: the weights/offset scoping changes,
  `bootMer(call.env=)`, the `...names()` fix; the Tweedie `$dispersion` warning (base C++
  family, unreachable here: unknown families are refused).
- **M1-5** also fixed: `glmerControl()`'s `check.conv.nparmax` is 20 (was 10, an existing
  deviation from 2.0-6 too).

## D39 — nlmer: model evaluation by callback; selfStart models + Python callables `DECIDED` (owner, 2026-11-30)

lme4's `nlsResp::updateMu` evaluates the user's model **by calling back into R**
(`d_nlmod.eval(d_nlenv)`; value + `"gradient"` attribute) inside the C++
`nlmerLaplace` loop.
1. **Callback (A).** The C API gets a model-evaluation callback (C function
   pointer + user data); the C core calls it where R evaluates `d_nlmod`; the
   Python side supplies it via ctypes. Rejected: (B) moving `nlmerLaplace`'s loop
   to Python (breaks D6, the C API mirrors R's `.Call` layer).
2. **Models (A).** Port R's 10 `stats` selfStart models (`SSasymp`, `SSasympOff`,
   `SSasympOrig`, `SSbiexp`, `SSfol`, `SSfpl`, `SSgompertz`, `SSlogis`, `SSmicmen`,
   `SSweibull`) operation for operation (bitwise), and accept a **Python callable**
   returning `(value, gradient)` for custom models. Not ported: R's `deriv()`
   (symbolic differentiation, ~1000 lines of C) — revisit only on demand.
3. **R's unimplemented nlmer features** (lme4 2.1-0: `nAGQ > 1`, `predict(newdata=)`,
   `simulate`, `profile`/profile `confint`, `bootMer`) raise an error carrying R's
   message. R's "formula through a variable" failure is an R evaluation artefact and
   is not reproduced (formulas are strings here).

## D40 — `DESIGN` Track N1: nlmer `DECIDED`

`nlmer(formula, data, control, start, verbose, nAGQ, subset, weights, na_action, offset,
contrasts, devFunOnly, models)` ports lme4 2.1-0 `nlmer`, `nlformula`, `mkRespMod`'s nlmer
branch, `chck1`, `mkdevfun`'s nlsResp branch, `nlmerControl` and mkMerMod's nlsResp case
(`lme4python/nlmm.py`); the C++ `nlsResp` + external.cpp `nlmerLaplace`/`prssUpdate`/
`nstepFac` are ported with R's model evaluation replaced by a callback (C API v11:
`nls_Create(..., model, env, npar)`, `nls_Laplace`, `nls_updateMu`, `nls_wrss`,
`nlmerLaplace`). R 4.5.3's ten selfStart models are ported operation for operation
(`lme4python/nlmodels.py`). Bitwise vs genuine R (tests/test_nlmer.py, fixtures nlmer/):
the ten models on a grid, 19 fits (every devfun call, fit, devcomp, optinfo, warnings;
Orange, Theoph = lme4's own nlmer tests, Loblolly, Puromycin, CO2, Indometh, DNase,
ChickWeight, a deriv() model, NA + subset), construction state, 11 R errors, verbose text.
- **N1-1** model = the formula's call `f(...)`: an R selfStart model, or `models={"f": fn}`
  with `fn(params, data) -> (value, gradient)` (params: name -> ndarray in `start` order;
  data: the model frame's columns; gradient (n, s) in params order).
- **N1-2** selfStart arguments matched by exact name then position (no partial matching);
  gradient only for name arguments, columns named by them (R's `.actualArgs`).
- **N1-3** R's argument order; `start` dict of numbers = named vector, `{"nlpars": ...}` = list.
- **N1-4** stopifnot/stop -> ValueError (R's text), core runtime_error -> RuntimeError,
  nAGQ > 1 -> NotImplementedError (R's text) after R's first stage.
- **N1-5** callback errors: the callback stores the exception and returns 1; the core throws,
  the C API returns LME4_ERR_RUNTIME, the binding re-raises the stored exception.
- **N1-6** result: LmerMod (dims NLMM = 1), `beta`, `u` (= m@u), `b` = pp.b(0), `resp` an
  `NlsResp`. **N1-7** module `nlmm` (pitfall 22). **N1-8** shortcuts: rankMatrix by numpy
  SVD; model frame via rformula.fixed_part.
- `rho$u0` is the predictor's own u0 (R aliases it): every devfun call warm-starts PRSS.
- merPredDCreate's validation accepts N = n s (nlmer's stacked X).

## D41 — `DESIGN` Track N2: nlmer post-fit `DECIDED`

After an nlmer fit, everything lme4 2.1-0 supports equals R bitwise (tests/test_nlmer_post.py,
fixtures nlmer_post/ + plots/nlmer_orange, generator tools/gen_fixture_nlmer_post.R):
summary object + text (`nlmerMod`, isLmer FALSE), print, vcov (Hessian, R's fallback
warning, use.hessian = FALSE), Wald confint, ranef + condVar, coef, VarCorr (+ print),
fitted, residuals, predict (no newdata; newdata with re.form = NA = R's n x p matrix of beta
rows), logLik/AIC/BIC/deviance/nobs/ngrps/df.residual, predicates, all 48 getME names,
anova between nlmer fits, update, plot data, Z2 helpers. What 2.1-0 cannot do raises R's
error message verbatim (predict(newdata), simulate, profile, confint profile/boot, bootMer,
refit, partial residuals, REMLcrit, hatvalues, cooks.distance, influence, getME mmList/
p_i/q_i/m_i/ALL, calling getME "devfun", anova(m)), after the warnings R gives first.
- **N2-1** R's "cannot do" errors -> NotImplementedError, R's stop/stopifnot checks ->
  ValueError, "no applicable method" -> TypeError; messages verbatim, artefacts included
  (`nlmm.NLMM_ERRORS`).
- **N2-2/3** predict(newdata, re.form = NA) = tile(beta) (R's X is the intercept column);
  predict(newdata) with random effects: "object '<first term's first parameter>' not found".
- **N2-4** getME(m, "devfun") returns a callable raising R's "object 'dpars' not found".
- **N2-5** ranef reads the live pp$b(1) for nlmer (m.b stays b(0) = getME "b");
  `m._u_slot` = R's object@u = u(0).
- **N2-6** summary calls vcov twice as R (two warnings; `$vcov` uses the default
  use.hessian). vcov gives R's fallback warning; "differ by >1e-04".
- **N2-7** update(<nlmer>) refits with nlmer(**call); a new formula: NotImplementedError.
- **N2-8** H6: no `Data:`/`Control:` lines. **N2-9** devCrit: REML=TRUE on a non-LMM is
  R's error; getME devarg has R's names (theta + fixef for non-LMMs) and R's length error.

## D42 — `DESIGN` Track P1 `DECIDED`

### D42 — `DESIGN` Track P1: splom, lmList plots, re-audit vs 2.1-0 `DECIDED`

`plots.splom_profile_data` (splom.thpr incl. `cont()`'s periodic-spline contours),
3+-term `plot(ranef)`/`plot(coef)` (lattice splom), `plot_lmList4_data` (nlme's plot.lmList),
`plot_lmList4_confint_data`: bitwise vs R 2.1-0 draw-time calls (tests/test_plots_splom.py,
tests/test_plots_lmlist.py; fixtures plots/splom_*, lmlist_*). Re-audit of earlier
deviations (tests/test_p1_*.py, fixtures plots/audit_*, p1/): R's stats-family link
inverses with their clamps (`glmer.linkinv`, supersedes D32's C++ fallback), na.exclude id
labels with R's NA entries, lattice panel errors, shingle/factor conditioning, the profile
fallbacks (NULL spline, failed backward spline), glmer restart_edge text, glmerControl
fields. GQN stays shipped data (E8): lme4's weights match no SparseGrid 0.8.x variant
(tools/gqn_regen_attempt.R). Closure links (cloglog, sqrt, 1/mu^2): ESCALATION_P1.
- **P1-1** splom = D35 plot dict + `varnames`; `panels` = cells in R's order with `i`, `j`
  (0-based), `kind` (lower/upper/diag/blank), own `xlim`/`ylim`; data only (D34).
- **P1-2** `plot_lmList4_data`, `plot_lmList4_confint_data(ci, order)` (order 1-based as R).
- **P1-3** R's NA label = None. **P1-4** panel error = draw entry `("error", {"message"})`.
- **P1-5** `glmer.linkinv` = R's make.link per link. **P1-6** numeric conditioning = shingle
  (`{ v }`), factor levels with unused dropped. **P1-7** glmerControl takes lmerControl's
  fields. **P1-8** densityplot with an unreliable parameter: R's warning then R's error.
- Supersedes D35 Z5's "no failed-spline fallback, no splom, no lmList plots".

## D42 — E10 = A: family/link callbacks in the C API `DECIDED` (owner, 2026-12-02)

R evaluates the non-native links (`cloglog`, `sqrt`, `1/mu^2`) and non-standard
families through **R closures** (`glmFamily.cpp` `glmLink::*` / `glmDist::*` call
`Rf_eval`). The C API gets the same mechanism as D39's nlmer callback: function
pointers + `void *env` for the five model operations (`linkfun`, `linkinv`,
`mu.eta`, `variance`, `dev.resids`, plus `aic` if R's path needs it), supplied by
Python from ports of R 4.5.3's `stats::make.link()`/`family()` closures (P1 already
ported the inverse links bitwise). Callback contract as for `lme4_nlmod_fn`: writes
into caller buffers, returns 0, must not unwind; a nonzero return is
`LME4_ERR_RUNTIME`. C API v12. The templated end state (native `Link`/`Dist` types,
callbacks only for user families) is `docs/C_API_ABI.md` §5.

## D43 — `DESIGN` Track Q1: family/link callbacks (E10 = A) `DECIDED`

lme4's C++ calls the family list's R closures for every operation it has no C++ class for
(`glmFamily.cpp` base `glmLink`/`glmDist`: cloglog's linkfun, the sqrt and 1/mu^2 links). C API
v12 passes them as callbacks: `lme4_family_fns {linkfun, linkinv, mu_eta, variance (lme4_link_fn),
dev_resids (lme4_dist_fn), env}` on `lme4_glm_Create`/`lme4_glmFamily_Create` (NULL = none); the
C++ classes keep their methods, the base methods call the callbacks. Python supplies ports of R
4.5.3's `make.link()`/`family()` closures (`glmer.LINK_CLOSURES`, `DIST_CLOSURES`; libm per
element where R calls log/exp/pow, R_pow's rules, R's NaN signs). Bitwise vs genuine R 2.1-0
(tests/test_q1_links.py; fixtures q1/: 8 fits incl. nAGQ 0/1/2, offset + weights, one PIRLS
step-halving case per link; every devfun call, fit, summary/print, warnings, verbose = 3 text;
grids of the five closures).
- **Q1-1** one struct of five typed callbacks + env (R's list), on both `*_Create` (`glmResp`
  builds its own `glmFamily`; `glmResp`'s constructor passes the closures through, as R's list).
- **Q1-2** a name with no C++ class needs callbacks; no aic/dispersion callback (reachable only
  for non-C++ families, which glmer does not accept).
- **Q1-3** a callback failure is `lme4::RError` (a `std::exception`), not a `runtime_error`: R's
  closure error longjmps past `profilePhi`'s `catch (std::runtime_error&)`; Python re-raises the
  closure's own exception (N1-5), also if the C call returned 0.
- **Q1-4** `glmResp$ptr()`'s `glm_updateMu(eta - offset)` is ported; `pwrssUpdate`'s verbose
  prints are restored.
- **Q1-5** an unknown link raises R's "‘foo’ link not recognised"; other make.link links outside a
  family's okLinks stay refused (D31).
- **Q1-6 (E11)** lme4's error classes are kept: upstream `invalid_argument` / `runtime_error`
  sites unchanged; `Rcpp::stop` -> `lme4::RcppStopped`, R-level errors (CHOLMOD handler, family
  closures, nlmer model, NULL solve) -> `lme4::RError` (src/core/errors.h; `std::exception`,
  not `runtime_error`), so only R's retryable class is retried by profilePhi. C boundary:
  invalid_argument -> -1 (ValueError), everything else -> -2 (RuntimeError), pinned by a test.
