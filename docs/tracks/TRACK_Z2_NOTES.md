Tests: `/tmp/lme4venv/bin/python -m pytest -q tests/test_helpers_*.py` (140 tests; full suite after merging master: 2207 passed, 22 skipped)

> Integrated into DESIGN, pitfalls and ROADMAP after merge;
> DESIGN entries are authoritative.
Repro: `PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_helpers.R` (re-run: byte-identical, `git status` clean); package data: `... Rscript --vanilla tools/gen_gqn_table.R` (byte-identical on re-run)

# Track Z2 — user-facing helpers of lme4 2.0-6: notes

Escalations (`docs/tracks/ESCALATION_Z2.md`), resolved by the owner 2026-11-30:
1. **E8 ship GQN — done, as a data file.** Time-boxed check of the build-time path:
   lme4's `GQN` comes from SparseGrid ("Originally based on package SparseGrid's hidden
   GQN()", man/GHrule.Rd), whose 1-D Gauss-Hermite rules are tabulated decimal
   constants (sparse-grids.de, SparseGrid 0.8.2 R/GQN.R), not computed. Re-running
   SparseGrid 0.8.2's `createSparseGrid("GQN", d, k)` finds every lme4 node but the
   weights' bits differ for (d, k) = (2, 5), (3, 4), (3, 6), (4, 3), (5, 4) (equal only
   for d = 1 and small k): the script that produced lme4's table (its summation order)
   is unknown. So the table cannot be regenerated bitwise; it is shipped:
   `lme4python/data/GQN.f8.z` (zlib of R's 326,359 float64, 604,327 bytes) +
   `GQN.index` (d k nrow ncol offset), written by `tools/gen_gqn_table.R`. Test: md5 of
   all 326,359 numbers equals R's, per-d counts, R's vector entries, 9 GQdk cases from
   the shipped table. Wheel and sdist contain both files; `GQdk` from an installed
   wheel passes (site-packages path checked).
2. **E9 lmList wheel tolerances — done.** `tests/test_helpers_lmlist.py`: `close()` /
   `same_text()` are bitwise on the dev build (as before) and use per-quantity
   (rtol, atol) only when `blas_tolerance.IS_SCIPY`; cbpp_glm (separated herds) has its
   own row. Installed wheel: all 140 Z2 tests pass; dev build: bitwise. Control: on the
   tolerance path a 1-ulp change passes, a 1e-9 relative change fails.

Measured on the installed wheel (max over cases; tolerance >= 10x):

| quantity | lm cases measured rel / abs | lm tol (rtol, atol) | cbpp_glm measured rel / abs | cbpp_glm tol |
|---|---|---|---|---|
| coef | 9.2e-15 / 3.4e-13 (gt_fail: 4.7e-15 abs on ~1e-15 values) | 1e-13, 1e-11 | 25 / 2.3e-9 | 1e-9, 1e-7 |
| fixef | 1.8e-15 / 2.8e-14 | 1e-13, 1e-12 | 5.0e-11 / 1.8e-10 | 1e-9, 1e-8 |
| ranef | 7.1e-12 / 3.4e-13 | 1e-10, 1e-11 | 8.6e-10 / 2.1e-9 | 1e-8, 1e-7 |
| summary coefficients | 7.1e-14 / 3.4e-13 | 1e-12, 1e-11 | 25 / 2.0e-5 (SEs ~5e4) | 1e-8, 1e-6 |
| cov.unscaled | 7.9e-16 / 8.9e-16 | 1e-14, 1e-14 | 7.5e-10 / 2.1 (~1e9) | 1e-8, 1e-6 |
| sigma, RSE, summary sigma | 6.6e-15 / 4.1e-14 | 1e-13, 1e-12 | 0 | 1e-13, 1e-12 |
| r.squared, adj | 1.2e-14 / 1.8e-15 | 1e-13, 1e-13 | — | — |
| fstatistic | 1.3e-14 / 9.1e-13 | 1e-13, 1e-11 | — | — |
| confint (all three) | 1.4e-14 / 4.6e-13 | 1e-13, 1e-11 | — | — |
| printed text (numbers per token) | last printed digit | 1e-6, 1e-11 | | 1e-6, 1e-6 |

Observed, not Z2's: on installed wheels `tests/test_large.py` fails 9 tests
(supernodal CHOLMOD on scipy-openblas32); a wheel built from `master` alone fails the
same 9 (checked from `git archive master`), so it predates this merge.

## Results (all vs genuine R lme4 2.0-6 / R 4.5.3 fixtures, `tests/fixtures/helpers/`)

| item | module | evidence |
|---|---|---|
| `mlist2vec`, `vec2mlist`, `vec2STlist`, `Cv_to_Vv`, `Cv_to_Sv`, `Vv_to_Cv`, `Sv_to_Cv` | `vcconv.py` | 500 random cases (nc 1..4, with/without `s`, 3 blocks) x 4 conversions bitwise; all `safe_chol` branches (0, 1x1, diagonal, PD, semidefinite pivot via LAPACK dpstrf, NA); control: tcrossprod as a plain sum fails |
| `findbars`, `nobars`, `subbars`, `expandDoubleVerts`, `reOnly` | `formula_tools.py` | 26 formulas/terms (`||`, `/`, `*`, `:`, specials, one-sided, RE-only, long): every result byte-equal to R's `deparse1()`, and `inference.deparse_lines` equal to R's `deparse()` line breaks; control: without the `a/b` reversal 5 tests fail |
| `isNested`, `factorize` | `formula_tools.py` | 13 factor pairs on the 5 datasets + R's length error; 6 factorize calls incl. `char.only` |
| `getData`, `fortify_merMod`, `as.data.frame(VarCorr)` (both orders), `rstandard`, `rstudent` (glmer), `mkVarCorr`, `getL`, `getReCovs`, `anyStructured` | `helpers.py` | 6 fits (sleepstudy REML, sleepstudy ML `diag()`, Penicillin crossed, Pastes nested, cbpp binomial, grouseticks poisson): fits bitwise, every value bitwise, R's warnings in order, R's errors |
| `glFormula` | `helpers.py` | cbpp binomial, grouseticks poisson (2 terms), gaussian (-> lFormula, REML TRUE): X, y, Zt, theta, lower, Lind, cnms, flist bitwise; quasi error |
| `GQN`, `GQdk` | `helpers.py`, `lme4python/data/` | shipped table = R's (md5 of all 326,359 numbers); 9 (d, k) cases bitwise; R's 4 errors; control: exact row uniqueness differs from R's 15-digit `unique.matrix` |
| `pt`, `dt`, `qt` (+ TOMS 708 `bratio`) | `pt.py` | 7,656 x 2 tails pt, 7,656 dt, 2,640 qt values bitwise; control: `1 - pt(-x)` differs |
| `lmList` (lm and glm), `coef`, `fixef`, `ranef`, `sigma`, `print`, `summary` (+print), `confint` (+`pool=TRUE`, `level`, print) | `lmlist.py`, `lmfit.py` | 10 cases (sleepstudy, weights, offset() term, subset, Penicillin intercept-only, Pastes factor covariate, grouseticks rank-deficient groups and 42 failing groups, cbpp binomial cbind with a failing herd, grouseticks poisson): every array bitwise, every text byte-exact (minus `data =`, H6), warnings and R's 3 errors; control: numpy lstsq gives other bits |

Installed wheel: all 140 Z2 tests pass (lmList with E9 tolerances).

## Findings

- `accessors._tcrossprod`'s FMA chain (noted "verified nc <= 2 only") is now verified
  bitwise for nc = 3 and 4 (60 random cases each, vcconv fixture).
- Python's `hatvalues` lacked R's GLMM warning and `rstudent` used the lmer method for
  glmer fits (R has `rstudent.glmerMod`: pearson / (sigma sqrt(1 - h))) — both fixed in
  `diagnostics.py` (small local edits, tested against R).
- lme4 2.0-6 quirks ported as R behaves: `reOnly(doublevert_split =)` errors (argument
  passed twice); `confint.lmList4` ignores the `pool` slot (reads `object$pool` on the
  list = NULL) and fills groups by position when dimensions match, by name otherwise
  ("subscript out of bounds" when a later group has a coefficient the first lacks);
  `GQdk(d, 1)` errors for vector table entries; `ranef.lmList` is a classed list, not
  a data.frame.
- R prints NA and NaN apart (lmList summaries have both); the C default NaN on x86-64
  has the sign bit set (`0/0`, nmath's `ML_NAN`), Python's `math.nan` does not.

## DESIGN decisions taken (Z2-1 .. Z2-10; full text in the DESIGN entry below)

## Shared-structure changes

- None changed meaning. Added, all local: dispatch lines at the top of
  `inference.coef`, `inference.summary`, `confint.confint`, `accessors.ranef` (an
  `LmList4` goes to `lmlist`); `diagnostics.hatvalues` warns for GLMMs;
  `diagnostics.rstudent` has a GLMM branch. New type `helpers.GlFormula` subclasses
  `LFormula` (adds `family`); `LFormula` unchanged. `__init__.py`: one Track Z2 block.

## Skipped (as the brief says, or out of reach)

- `isNewMerMod`, `forceNewMerMod`, `lme4_testlevel`, `dummy` (already in formulas, J7),
  plots, `nlmer`.
- lme4's one-time "has moved to the reformulas package" warning (Z2-2).
- `confint` of a glm lmList (R: profile likelihood, `confint.glm`): NotImplementedError.
- glm.fit step halving, glm with offset + intercept (null-deviance refit), glm `aic`
  (summary keeps `aic = None`), families other than binomial-logit, poisson-log,
  gaussian-identity in lmList; lm with zero weights; `warnErrList` text when the
  groups fail with *different* errors (shortcut: R's printed table not ported);
  unknown per-group error calls (only the contrasts error's call text is R's).
- `reOnly(bracket = FALSE)` (R sums the formula's own components): NotImplementedError.
- `lbeta` branch of `pt` (x^2 > 1e100 n) and `qt` log-scale branches: NotImplementedError.

## Not verified

- sdist: built and its file list checked (GQN data included), not installed from source.
- lmList with weights *and* subset, NA in grouping/subset, one-group summaries (R drops
  a dimension), `getData` error branches, `isNested` with NA, `factorize` on Categoricals.
- `pt`/`qt` paths only reachable at extreme arguments (bgrat log-scale retry, basym
  log_p) beyond the 7.6k fixture grid.

## DESIGN entry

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

## Pitfalls

128. **R's NA and NaN are different values.** lmList's summary prints `NA` for a
    coefficient a group lacks and `NaN` for 0/0 standard errors; one Python `nan`
    loses that. Carry R's NA_real_ bit pattern (low word 1954; a signalling NaN, so
    numpy warns "invalid value" on arithmetic with it: silence at the source).
129. **C's 0.0/0.0 is a negative NaN on x86-64.** nmath's `ML_NAN`, R's `0/0`,
    `colMeans` of an empty column give `0xfff8...`; Python's `math.nan` is `0x7ff8...`.
    **Check:** compare NaN bits, not only positions.
130. **`x %o% y` is a matrix product.** outer(, "*") is tcrossprod: each entry is
    `0 + x[i]*y[j]`, so `-0` becomes `+0` (confint.lm of a zero-variance group).
131. **`a$x <- a$y <- 0` assigns right to left.** summary.lm's intercept-only branch
    creates `adj.r.squared` before `r.squared`: names() order follows.
132. **`object$slot` on an S4 list is the list element, not the slot.**
    confint.lmList4's `object$pool` is NULL, so the per-group branch is R's default.
133. **A wrapper can make an argument impossible.** `lme4::reOnly(f, doublevert_split
    = FALSE)` errors: lme4 passes it a second time.
134. **R's deparse breaks lines by width with every argument present.** Dropping an
    argument R printed (data =) moves the breaks; compare the call line modulo spaces.
135. **A method may exist for a subclass only.** R has `rstandard.glmerMod` but no
    merMod method (lmer: "no applicable method"), and `rstudent.glmerMod` differs from
    `rstudent.merMod`.
136. **A package's internal table may not be regenerable.** lme4's `GQN` matches
    SparseGrid's sparse-grid nodes exactly but not its weights' bits (Smolyak sums in
    another order): ship R's numbers rather than a "same algorithm" generator.
    **Check:** md5 of every number against R before replacing data by code.

## ROADMAP status

- WP-NLMM: `lmList` ✅ (Z2: lm and glm fits, coef/fixef/ranef/sigma/print/summary/
  confint; glm confint not ported); `nlmer` 👤.
- New row WP-HELP (Track Z2) ✅: vcconv, formula tools (findbars, nobars, subbars,
  expandDoubleVerts, reOnly, factorize, isNested), getData, fortify.merMod,
  as.data.frame(VarCorr) verified on glmer, rstandard/rstudent (glmer), glFormula,
  mkVarCorr, getL, getReCovs/anyStructured, nmath pt/qt;
  `GQN`/`GQdk` ✅ (E8, table shipped); lmList on wheels ✅ (E9 tolerances).
