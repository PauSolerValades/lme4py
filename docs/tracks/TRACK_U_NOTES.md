# Track U notes — leftovers sweep

> Integrated into DESIGN, pitfalls and ROADMAP after merge;
> DESIGN entries are authoritative.

Tests: `/tmp/lme4venv/bin/python -m pytest -q tests/test_leftovers.py tests/test_leftovers_trace.py`
Repro: `OPENBLAS_NUM_THREADS=1 PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_leftovers.R`

**Escalated first:** `docs/tracks/ESCALATION_U.md` — CHOLMOD error-handler parity (item 4).
R's lme4 runs CHOLMOD with Matrix's error handler (warnings/errors become R
conditions); our core has none. Reproduced: at degenerate theta R warns twice per
devfun call `CHOLMOD warning 'not positive definite' ...`, we are silent (values equal);
on a CHOLMOD failure (out of memory) R errors, we would dereference NULL. Needs a
`src/` + C API change: not made. Recommendation there (option B).

## Results (all vs genuine R 4.5.3 / lme4 2.0-6 / Matrix 1.7-5, bitwise or byte-exact)

Fixtures `tests/fixtures/leftovers/<case>/` (14 fit cases + `cholmod_notposdef/`),
generator reproducible (two runs: identical md5 of every file).

| item | what | evidence |
|---|---|---|
| 1 | `predict(m, se_fit=True)` -> `PredictSE(fit, se_fit)`: R's every branch (raw fit, re.form NA/~0/full/partial, random.only, newdata incl. NA covariates, subset levels, new levels with allow.new.levels -> pad_Cmat/zero_padding), R's errors ("non-conformable arguments" of a partial re.form or `||` subsets, "new levels detected") | 48 calls on 14 fits (sleepstudy ML/REML, cake x4, Penicillin crossed, Pastes nested, Dyestuff p=1, three terms, cs/diag, `||`, na.exclude): fit and se.fit 0 ulps (NA positions equal), 4 R errors with R's message |
| 1 | `vcov(m, full=True)`, `vcov_full(m) -> (ndarray, names)` | 14 fits, 0 ulps, R's dimnames |
| 2 | `terms(m, fixed_only, random_only)` -> `rformula.Terms` | 14 x 3 variants: variables, labels, order, intercept, response, offset, factors equal |
| 2 | `model_matrix(m)` -> `ModelMatrix` (ndarray + `colnames`, `assign`, `contrasts`); `type="random"`/`"randomListRaw"`; unknown type -> None (R's switch) | 14 fits incl. contrasts=contr.sum, interaction + offset, rank-deficient X (assign[keep]) |
| 2 | `getME` `L`, `ST`, `Tlist`, `Ztlist`, `mmList` (ModelMatrix each), `devfun`, `devarg`, `glmer.nb.theta`, `ALL` | 14 fits: values bitwise, names (incl. R's NA name padding), devfun at 2 thetas and the fit's live state after it (u slot, b, mu, RX, Lambdat) |
| 2 | `formula(m, fixed_only/random_only)` fixed for specials, nested `/`, `||` (needed by terms) | `terms` tests above; existing formula tests pass |
| 3 | trace hook per thread/context (`contextvars`), `driver.TRACE = []` API unchanged | `test_leftovers_trace.py`: other threads don't append; concurrent traced fits each equal their sequential trace bitwise |
| 4 | CHOLMOD handler analysed, ESCALATED | `test_cholmod_not_posdef_values_as_R` passes; `test_cholmod_warnings_as_R` xfail(strict) |

Also fixed (found while porting se.fit): `predict(m, re_form=...)` without newdata on
an na.exclude fit is now `napredict`-padded as R (was n, not N, long).

Controls (each fails on the wrong mechanism): numpy-order quadratic form (9 of 10
cases differ), numpy crossprod for Cmat (>= 5 differ), unpadded fit (166 vs 180),
the "intended" Penicillin subset differs from R's (R keeps Cmat's first rows:
`keep_idx[seq_along(mask)]`), unexpanded `||` frame terms (intercept 1 vs R 0),
assign without chkRank's keep, live u after devfun, unsorted mmList, ST without
`diag(ST) <- diag(L)`; trace tests fail on the old module globals (2 of 4, run).

Acceptance commands (last run): `make test` PASS (no FAIL lines); `pytest -q`: 1851
passed, 19 skipped, 1 xfailed; `pytest -m slow tests/test_matrix.py`: 19 passed (Track
T matrix incl. slow cells); pyflakes: no undefined names; every module imports.

## Findings

- se.fit operation order (R): `vcov_full` = `solve(t(RX))` (LAPACK dgesv + rcond),
  `solve(L, Lambdat, "L")` (cholmod_spsolve), `-RXtinv %*% t(RZX)` (dgemm, or dgemv
  for p = 1), `%*% LinvLambdat` (cholmod_sdmult transpose), rbind/cbind (dense parts
  lose zeros), `crossprod` (cholmod_aat), then `rowSums(tcrossprod(ZX, Cmat) * ZX)`
  (cholmod_ssmult over a dsCMatrix expanded to general; with a padded Cmat — a base
  matrix after `zero_padding` — cholmod_sdmult and a *dense* product/rowSums). All
  these are plain double sums in ascending index order; unstored entries only add
  exact zeros, so dense loops in that order give R's bits. Stored patterns matter
  only for where a NaN (NA in newdata) propagates; ported with masks.
- R quirks kept: a partial `re.form` keeps Cmat's *first* rows of the wrong factor
  (Penicillin `~(1|sample)` keeps plate rows) or fails non-conformable; `pad_Cmat`
  does not advance its offset past factors without new levels; under na.exclude
  `fit` is padded and `se.fit` is not.
- `getME(m, "devfun")` moves the fit's own C objects (R's `pp$ptr()`): afterwards
  R's `getME(m, "u")` is still the slot, `b` = live Lambdat x u slot; live `mu`, `RX`,
  `Lambdat` move. Ported (u slot kept on first devfun creation).
- `formula(m, fixed.only=TRUE)` = nobars (removes specials); `random.only=TRUE` =
  reOnly: one `(bar)` per expanded term, specials kept as `(cs(Days | Subject))`.
  Our old string version kept specials in the fixed part.
- CHOLMOD: see ESCALATION_U (Matrix stubs.c handler; NPRINT in both builds).
- Not found an R-defined `str()` method for merMod (lme4 has none): nothing to port.

## DESIGN decisions taken (options + choice)

- **U1 `predict(se_fit=True)` result**: R list(fit, se.fit). Options: tuple; dict;
  dataclass. Chosen: dataclass `PredictSE(fit, se_fit)` (D3), names dropped (L2).
- **U2 `model_matrix` attributes**: options: keep ndarray and drop attributes (H8);
  a dataclass (breaks `model_matrix(m)` as an array); an ndarray subclass carrying
  R's attributes (like H2's float subclass). Chosen: `ModelMatrix(np.ndarray)` with
  `colnames`, `assign`, `contrasts` (dict var -> "contr.*" or matrix; None = R has no
  attribute); arrays derived by numpy carry None (R drops attributes on subsetting).
  Not carried: `msgRankdrop`, `col.dropped`, `msgScaleX`, `scaled:*`. Supersedes H8.
- **U3 `terms(m)`**: returns `rformula.Terms` (D14); R's `predvars`, `dataClasses`,
  `specials`, `.Environment` attributes not carried. `fixed_only=None` = R's missing.
- **U4 `vcov(full=True)`** returns the dense symmetric ndarray (H1); names via
  `vcov_full(m)` -> (ndarray, names) (R's rownames, `"<factor>.<level>.<column>"`).
- **U5 getME types**: `L` -> `CHMfactor` (N3); `ST`/`Tlist` -> dict factor -> ndarray
  (list of pairs if names repeat, M1); `Ztlist` -> dict name -> CSC (None for R's NA
  names); `mmList` -> dict term -> ModelMatrix; `devfun` -> Python callable on the
  fit's live C objects; `devarg` -> dict; `glmer.nb.theta` -> nan; `ALL` -> dict of
  R's formals names. `getME` raises for none of R's names now.
- **U6 trace hook**: `contextvars` (per thread / asyncio task) behind a module
  subclass so `driver.TRACE = []` keeps working; new threads start untraced.
- Shortcuts (commented in code): dense n x (q+p) arrays in se.fit and a dense q x q
  Cmat (R: sparse); mmList evaluates a variable missing from m.frame from its
  columns; an explicit `us()` special prints bare in `formula(random_only=True)`.

## Shared-structure changes

- `LmerMod` instances: `getME(m, "devfun")` sets an undeclared attribute
  `m._u_slot` (R's `object@u`); read by `getME` "u"/"b" (inference only).
- `inference.formula(m, fixed_only/random_only)`: output changed for specials
  (fixed part no longer keeps `cs(...)`), nested and `||` formulas (now R's);
  readers: `inference.terms` and `compare._fixed_terms` (drop1 scope, fixed_only:
  now correct for specials). Full suite passes.
- `inference.model_matrix` returns `ModelMatrix` (an ndarray subclass) and takes
  `type=`; existing callers only compare values.
- `prediction._predict` got an optional `keep` dict (X, newRE for se.fit); callers
  unchanged. `predict()` now napredict()s a no-newdata, non-raw prediction.
- `driver.TRACE` / `driver._phase` are module properties backed by ContextVars
  (`_TRACE`, `_PHASE`); readers: compare._mkdevfun (unchanged code), tests.
- `__init__`: exports `ModelMatrix`, `terms`, `PredictSE`.
- Tests changed (brief items): `test_inference.py::test_vcov_options` and
  `::test_getME` asserted `vcov(full=True)` / `getME("L")` raise
  NotImplementedError; now they assert the result's shape (bitwise in test_leftovers).

## Not verified

- se.fit on supernodal / METIS models (chm_solve refuses supernodal factors:
  NotImplementedError, as diagnostics), on `predict(newparams=)` (not ported),
  with `re.form` + newdata NA in grouping factors beyond Track Q's cases; GLMM parts.
- `vcov_full` at a singular fit with an exactly zero RX column (never reached).
- mmList for transformed / `dummy()` LHS variables; `Ztlist` for hom diag/cs with
  R's NA names (code path written, no fixture).
- CHOLMOD out-of-memory path (escalated; not reproducible here).
- Performance of se.fit on large models (dense O(n (q+p)^2)).

## Proposed doc changes

- `tests/fixtures/README.md`: add "## leftovers/ (Track U)" -> `tests/fixtures/leftovers/README.md`.
- `docs/DESIGN.md` D6 "Open": point to ESCALATION_U; D10 C5: trace is per context;
  D12 H3/H8: superseded by U5/U2; D16 "Not ported: se.fit": now ported.
- ROADMAP: WP-PRED se.fit done; WP-INF leftovers done; WP-HARD thread-safety done,
  CHOLMOD handler escalated.

## DESIGN entry

```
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
```

## Pitfalls

```
## 99. Sparse kernels sum in index order; a dense loop can copy them

cholmod_ssmult/sdmult/aat and Matrix rowSums add one product at a time in ascending
index order from 0; adding the unstored (exact zero) products too keeps the bits, so a
dense loop in that order equals R — numpy's `@` (BLAS blocking) does not.
**Check:** a numpy `@` control must fail somewhere (se.fit: 9 of 10 fits).

## 100. A stored pattern decides only where NaN goes

`0 * NaN` is NaN in a dense product but absent in a sparse one (`*` of two dgCMatrix
keeps the common entries). Port the patterns where newdata can carry NA.

## 101. An R object can change class mid-function

predict's se.fit: Cmat is a dsCMatrix until `pad_Cmat` makes it a base matrix; then
tcrossprod takes another kernel and `*` returns a dense matrix.
**Check:** `class()` of every intermediate in each branch (trace() the helper).

## 102. A getter that looks live may read a slot

`getME(m, "u")` is `m@u` (frozen) while `getME(m, "b")` uses the live `pp$Lambdat`;
calling `getME(m, "devfun")` moves only the live half.

## 103. Library error handlers are part of the behaviour

R's Matrix installs a CHOLMOD error handler for lme4 (warnings/errors become R
conditions); a plain `cholmod_start` is silent and returns NULL on failure.
**Check:** a degenerate theta (sleepstudy (0, 1e20, 1e20)) in R: two warnings per call.
```

## ROADMAP status

- WP-PRED: `se.fit` ✅ (Track U).
- WP-INF leftovers: `terms` (+fixed/random only), `vcov(full=TRUE)`, model.matrix
  `assign`/`contrasts`, getME `L ST Tlist Ztlist mmList devfun devarg glmer.nb.theta ALL`
  ✅ (Track U); `str()`: no merMod method in R, nothing to port.
- WP-HARD: trace-hook thread safety ✅ (Track U); CHOLMOD error-handler parity ⛔
  ESCALATION_U (analysis done, code change needs the owner).
