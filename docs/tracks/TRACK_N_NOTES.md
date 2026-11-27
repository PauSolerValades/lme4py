# Track N notes — WP-DIAG (diagnostics)

> Integrated into DESIGN, pitfalls and ROADMAP after merge;
> DESIGN entries are authoritative.

Tests: `make -j8 && make shared && make test && /tmp/lme4venv/bin/python -m pytest -q tests/test_diagnostics.py`
Repro: `PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_diagnostics.R`

## Results (all bitwise, 0 ulps, vs genuine R; `tests/test_diagnostics.py`, 82 tests)

11 R cases (`tests/fixtures/diagnostics/<case>`): sleepstudy ML (`ss_ml`) and REML
(`ss_reml`), crossed (Penicillin, REML), nested (Pastes `(1|batch/cask)`, REML), `||`
(`doublebar`), covariance structures (`cs(Days|Subject)`; `diag(Days|Subject) + (1|Phase)`,
REML, singular), a factor with a 2-column and a 1-column term in both orders
(`multi_term`, `multi_term_shift`), p = 4 fixed effects (`cake`, REML), prior weights +
`na.exclude` (`weights_na`). For every case the Python fit equals R's first
(fixef/theta/sigma), then:

| item | what | evidence |
|---|---|---|
| 1 | `ranef(m)` / `ranef(m, condVar=True)`: `postVar` per factor (array; named dict of arrays for a factor with several terms), `drop=True` vectors' postVar, `whichel`, `condVar=False` | `test_ranef_condVar` (11 cases) |
| 1 | C++ `merPredD::condVar` ported back (verbatim body) + C API v5 `lme4_merPredDcondVar`; `lme4_merPredDL` (the factor, R's `getME(m, "L")`) | single-term cases use it; `make test` |
| 1 | Python port of CHOLMOD's simplicial LL' solve (`diagnostics.chm_solve`, systems A, L, Lt, P, Pt) = Matrix's `solve(L, Lambdat, "A")` | `test_chm_solve_A` (11 cases) |
| 2 | `residuals(m, type, scaled)`: response, working, pearson, deviance; `partial` stops with R's message; R's `match.arg` partial matching | `test_residual_types` |
| 2 | `hatvalues(m)`, `cooks_distance(m)`, `rstudent(m)` (NA padding for na.exclude), `rankMatrix(X)` | `test_hatvalues`, `test_cooks_rstudent` |
| 3 | `rePCA(m)` (sdev, rotation, center/scale) and `summary()`'s importance matrix | `test_rePCA` |

Controls (each check can fail): solving each column alone, or using 3-column chains in
the 4-right-hand-side kernel, changes `solve(L, Lambdat, "A")` vs R
(`test_chm_solve_kernel_control`); before the 4-RHS kernel fix `multi_term`'s postVar
was 1 ulp off; `crossprod(RZX, CL)` by numpy's BLAS changes hatvalues on 3 cases
(`test_hatvalues_control`); pearson != response with weights
(`test_residual_types_control`); per-term instead of per-factor PCA and unrounded
proportions fail rePCA (`test_rePCA_control`); a supernodal factor is refused
(`test_chm_solve_refuses_supernodal`). Generator re-run: identical bytes (md5 of
all fixture files equal over two runs).

Full suite: `pytest -q` 981 passed; `make test` PASS; pyflakes: no undefined names
(4 pre-existing unused-variable warnings in other modules); every module imports.

## Findings

1. **R has two condVar paths with different arithmetic.** One term per factor:
   `.Call(merPredDcondVar)` (C++: Eigen dense solve + GEMM). Several terms on a factor
   (`||`, `(x|g) + (0+z|g)`): R code `condVar()` = `crossprod(Lamt, solve(L, Lamt,
   "A"))` with Matrix (cholmod_spsolve + cholmod_ssmult), then `arrange.condVar`.
   Reusing the C++ for the second path is 1 ulp off on `multi_term` (2 x 2 blocks:
   GEMM order != ssmult's sequential sum). Ported R's sparse path.
2. **CHOLMOD's solve depends on how many right-hand sides share a kernel call.**
   cholmod_solve / cholmod_spsolve take columns 4 at a time; the 4-column L' kernel
   (`t_cholmod_ltsolve_template.c` LSOLVE(4)) has chains of 1 and 2 columns only,
   the 1-3 column kernels also chains of 3. So in R itself `solve(L, B)` for one
   column differs (1 ulp) from the same column solved within a block of 4 (shown in
   R on `multi_term`). Our port reproduces the blocks (aligned to the global column
   index for the per-term solve).
3. Matrix 1.7-5 / R 4.5.3 (conda) are built with `-march=nocona -O2`, no FMA in
   Matrix.so (objdump) and no fast-math: plain IEEE operation order is enough.
4. Matrix and lme4's core link the same OpenBLAS (`liblapack.so.3` -> libopenblas):
   `dgetrf/dgecon/dgetrs` (Matrix's `solve(<matrix>, <dgeMatrix>)`) and `dgesdd`
   (R's `svd`) are called through `_capi._lib` like Track I's linpack.
5. `solve(t(RX), B)` in hatvalues is a general LU solve (`.m2dense(a, ",ge")`), with
   Matrix's rcond check (ported: "computationally singular" error), not a triangular
   solve.
6. Not distinguished by any fixture (ported in R's order anyway, so not controls):
   Matrix colSums order vs numpy sum, `dgetrs` vs `np.linalg.solve`, `dgesdd` vs
   numpy's SVD, `Lambdat %*% Zt` order (no 3-term sums here).

## DESIGN decisions (N1-N7)

- **N1 `ranef` condVar.** Options: keep Python's old default `condVar=False`; R's
  default `TRUE`. Choice: **R's `TRUE`** (closest to R; the old default existed only
  because condVar was not ported). `RanefFrame.postVar` = R's `attr(, "postVar")`:
  ndarray `nc x nc x nlevels`, or for a factor with several terms a dict keyed by R's
  names (`as.character(cnms)`: `"x2"`, `'c("(Intercept)", "Days")'`), None when
  absent. `drop=True` returns `RanefVector` (a `dict` subclass: level -> value) with
  `.postVar` (length-nlevels array, R's `drop()`), so existing dict comparisons still
  hold. Package callers that R calls with `condVar = FALSE` (coef, predict) now pass it.
- **N2** several terms per factor: R's sparse path ported (not the C++), see Finding 1.
- **N3 `CHMfactor`** (R `getME(m, "L")`): C API v5 `lme4_merPredDL` returns a read-only
  view of the core's cholmod_factor (R copies it in CHF2M; Python copies at once);
  Python dataclass `_capi.CHMfactor` with R's slot names (`perm` None for natural
  order, `colcount`, `type`, `p`, `i`, `x`, `nz`, `nxt`, `prv`; supernodal `super`,
  `pi`, `px`, `s`). Not wired into `getME` (inference.py, H3) — proposal below.
- **N4** CHOLMOD solve port covers simplicial LL' only; supernodal or LDL' factors
  raise `NotImplementedError` (R would use BLAS supernodal kernels). Affects
  hatvalues/cooks/rstudent and multi-term condVar only; single-term condVar runs the
  C++ and works for any factor.
- **N5 rePCA** -> `dict[name, Prcomp]` (R's prcomplist), `Prcomp(sdev, rotation,
  center=False, scale=False)`; `Prcomp.summary()` -> `PrcompImportance(values,
  rownames, colnames)` (R's `summary(...)$importance`).
- **N6 names/args.** `cooks.distance` -> `cooks_distance` (C2 rule); `residuals(...,
  scaled=)`; `type` matched like `match.arg` (unique prefix); "partial" ->
  `NotImplementedError("partial residuals are not implemented yet")` (R's stop);
  `hatvalues(fullHatMatrix=True)` -> NotImplementedError; vectors are ndarrays
  without names (E2).
- **N7** `rankMatrix(X)` (cooks.distance): numpy SVD singular values (shortcut;
  differs only at the tolerance threshold).

## Shared-structure changes

- `accessors.RanefFrame`: new field `postVar` (default None). Read by: nobody else yet.
- `accessors.ranef`: default `condVar=True` (was False, which raised when True);
  `drop=True` returns `RanefVector` (dict subclass). `inference.coef` and
  `prediction` now call `ranef(m, condVar=False)` (one line each, as R does).
- `accessors.residuals`: new `scaled` argument; types pearson/deviance now return
  `resp$wtres` instead of raising. `tests/test_accessors.py::
  test_residuals_other_types_not_ported` changed accordingly (now: only "partial"
  raises; the old assertions expected the NotImplementedError this track removes).
- C API v5 (`LME4_CAPI_VERSION` 5, `_capi.CAPI_VERSION` 5): + `lme4_merPredDcondVar`,
  `lme4_merPredDL`, struct `lme4_chmfactor`. `src/core/predModule.{h,cpp}`:
  `condVar` back (change log at the top of each file).
- `__init__`: + `RanefVector`, `Prcomp`, `cooks_distance`, `hatvalues`, `rePCA`, `rstudent`.

## Not verified

- Supernodal factors (refused, N4); LDL' (lme4 never builds one).
- Large models: the Python CHOLMOD port and `_ssmult` use dense q x n arrays and
  Python loops over L's columns (fine at these sizes; not timed at scale).
- Names of the returned vectors (R: model-frame row names; ndarrays here, E2).
- `hatvalues(fullHatMatrix=TRUE)`, `influence()` (out of scope), `rstandard` (glmer only).
- Term-name deparse for multi-term postVar keys with quotes/control characters.
- Fits produced by Track M's refit code (should work: they keep `pp`).

## Proposed doc changes

- ROADMAP WP-DIAG: items 1, 2 (minus influence) and rePCA done.
- DESIGN H3: `getME(m, "L")` can now return `m.pp.L()` (N3) — a one-line change in
  inference.py for its owner.
- D6 status: C API v5 entries.

## DESIGN entry

```
## D15 — `DESIGN` Diagnostics (Track N, WP-DIAG) `DECIDED`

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
```

## Pitfalls

(numbered from the next free number in `docs/TRANSLATION_R_TO_PYTHON.md`, 52; renumber
if wave-2 merges already took 52+)

```
## 52. The same R function can take two numerical paths

`ranef(condVar = TRUE)` uses C++ for one term per factor and Matrix sparse
algebra for several; the two sum in different orders.

**Check:** a fixture for each branch (`any(lengths(rp$terms) > 1)`).

## 53. A sparse solver's result depends on how many right-hand sides it gets

CHOLMOD solves 4 columns per kernel call, and the 4-column L' kernel has no
3-column chains: a column solved alone differs by an ulp from the same column in a
block of 4. Keep R's blocking (aligned to R's column index).

**Check:** solve each column alone; it must differ from R somewhere.

## 54. `solve(<matrix>, <Matrix>)` is a general LU solve

Matrix coerces a triangular base matrix to a general dgeMatrix (dgetrf + dgetrs +
an rcond check), not a triangular solve.

**Check:** read the S4 method R dispatches to (`selectMethod("solve", ...)`).
```

## ROADMAP status

- WP-DIAG item 1 `ranef(m, condVar=TRUE)`: ✅ (C++ condVar back, C API v5).
- WP-DIAG item 2: `hatvalues`, `cooks.distance`, `rstudent`, `residuals(type=)`,
  `rePCA` ✅; `influence` ⬜ (out of scope, refits); `fullHatMatrix` ⬜.
- WP-DIAG item 3 plots: 👤 unchanged.
