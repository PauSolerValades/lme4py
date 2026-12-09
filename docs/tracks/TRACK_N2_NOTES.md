Tests: `/tmp/lme4venv/bin/python -m pytest -q tests/test_nlmer_post.py` (125 tests; full suite: `/tmp/lme4venv/bin/python -m pytest -q`)

> Integrated into DESIGN, pitfalls and ROADMAP after merge;
> DESIGN entries are authoritative.
Repro: `LOGDIR=$(mktemp -d) tools/regen_fixtures.sh gen_fixture_nlmer_post.R gen_fixture_plots.R` (needs R; byte-identical on re-run, checked with md5sum / git status)

# Track N2 — nlmer post-fit surface vs R lme4 2.1-0

Upstream lme4 2.1-0 (`/home/psoler/.local/src/lme4-2.1-0`), R 4.5.3 (main conda lib).
Escalations: none.

## Results (evidence)

Generator `tools/gen_fixture_nlmer_post.R` -> `tests/fixtures/nlmer_post/` (8 N1 fits:
orange_Asym, orange_Asym_xmid, orange_nAGQ0, orange_na_subset, orange_deriv, theoph_nm2,
theoph_nm3, puromycin_SSmicmen; plus `anova/`, `update/`, `errors/`). R calls are built
as a user types them (formula as language, data/control as symbols/calls, see pitfall
153). Plot data: new case `plots/nlmer_orange` in `tools/gen_fixture_plots.R`.
`tests/test_nlmer_post.py`, all bitwise (0 ulps), names and order included:

| what | cases | result |
|---|---|---|
| `summary(m)` object (coefficients, vcov, correlation `@x`, AICtab, residuals, sigma, logLik, methTitle, objClass `nlmerMod`, isLmer FALSE, ngrps, fitMsgs) + R's warnings | 8 | bitwise |
| `str(summary(m))`, `print_merMod(m)` text (minus `Data:`/`Control:`, H6) | 8 | byte-exact |
| `vcov(m)`: Hessian used (puromycin), R's fallback warning (5 cases), nAGQ = 0 (theta-only Hessian -> RX); `use_hessian=False` + R's "differ by >1e-04" warning | 8 | bitwise + warnings verbatim |
| nobs, ngrps, df.residual, logLik (+df, nobs, print), AIC, BIC, deviance, extractAIC, methTitle, isGLMM/isLMM/isNLMM/isREML/isSingular | 8 | bitwise / equal |
| VarCorr (cov matrices, sc, useSc, as.data.frame vcov/sdcor) + `print(VarCorr(m))` text | 8 | bitwise / byte-exact |
| residuals deviance/pearson/response/working, scaled; fitted; predict (link, response, re.form = NA) | 8 | bitwise |
| ranef(condVar=TRUE) values, names, postVar (array or per-term list), coef | 8 | bitwise |
| confint(method="Wald") (NA rows for the variance parameters) + warnings | 8 | bitwise |
| every getME name R lists (48): arrays/CSC slots/named vectors; R's errors for mmList, p_i, q_i, m_i; devarg's setNames error (nAGQ 0) | 8 | bitwise / messages verbatim |
| anova(m1, m2), anova(m0, m1) table + text; anova(m) error + warning | 1 | bitwise / byte-exact |
| update(m, control = nlmerControl(tolPwrss = 1e-8)) fit + its 2 warnings | 1 | bitwise |
| R's errors: predict(newdata), simulate, profile, confint (profile, boot), bootMer, refit, residuals partial, REMLcrit, hatvalues, cooks.distance, influence, getME "ALL", vcov(use.hessian=TRUE) at nAGQ 0, calling getME "devfun"; warnings R gives before them | 15 | messages verbatim |
| predict(newdata, re.form = NA) (works in R: n x p matrix of beta rows) | 1 | bitwise |
| Z2 helpers: fortify_merMod (+ R's "replacement has 29 rows" error), rstandard error, anyStructured, getData, getReCovs | 8 | bitwise / verbatim |
| plot data: plot.merMod (+id, idLabels), qqmath.merMod, dotplot/qqmath/plot of ranef, dotplot.coef, plot.coef's R error | 1 | diffs() == [] (test_plots helpers) |

Controls (each fails when its mechanism is undone): ranef with the fit's b(0) instead of
pp$b(1); getME "u" from pp$u(1) instead of object@u = u(0); the non-PD Hessian estimate
instead of the fallback; one vcov call in summary (1 warning, R gives 2); a symmetrised
correlation instead of R's `@x`; class `lmerMod` in the printed text; update's fit differs
from the original fit. Error tests compare the message string exactly.

Build modes (owner rule): `for m in debug safe fast; do zig build -Doptimize=$m && zig
build test -Doptimize=$m && pytest -q; done` -> see "Acceptance" at the end.
pyflakes: no undefined names (4 pre-existing unused-variable notes in driver/rformat/
rformula, untouched); every module imports.

## Findings

1. **ranef reads `pp$b(1)`, the fit stores `u(0)`.** R's `ranef.merMod` uses
   `object@pp$b(1)`; nlmer's mkMerMod stores `u = pp$u(0)` (fac = 0) and getME "b" is
   `crossprod(Lambdat, object@u)`. For lmer/glmer delu = 0 after the fit and the two agree;
   for nlmer they differ at 1e-7 relative. Python's ranef used `m.b` (b(0) for nlmer):
   now the live `pp.b(1.0)` for NLMM. getME "u" read `pp.u(1.0)` for every fit: nlmer now
   sets `m._u_slot` (R's object@u), so getME u/b are R's.
2. **summary.merMod calls vcov twice** (standard errors with `use.hessian`, then `$vcov`
   with the default), and each call warns: R prints the fallback warning twice. Python
   called it once.
3. **Python's vcov never gave R's fallback warning** ("... is\nnot positive definite or
   contains NA values: falling back to var-cov estimated from RX"); and its "differ by"
   warning said `>0.0001` where R pastes `1e-04`. Both fixed (affect glmer fits too).
4. **R 2.1-0 nlmer artefacts are R's behaviour**: predict(newdata) -> "object 'Asym' not
   found"; simulate/bootMer/confint(boot)/getME mmList -> "model frame and formula mismatch
   in model.matrix()"; profile/confint(profile)/calling getME "devfun" -> "object 'dpars'
   not found" (profile first runs summary(), so its two vcov warnings come first);
   hatvalues/cooks.distance -> a nested "non-conformable arguments" solve error; influence
   -> nlmer's stopifnot on `start$nlpars`; anova(m) -> "duplicate 'row.names' are not
   allowed" after a "non-unique values" warning. `predict(m, newdata, re.form = NA)`
   *works*: the nlmer fixed part's model matrix is the intercept column, so
   `X %*% fixef` is an n x p matrix of beta rows.
5. **The error text depends on how the R call was made**: `do.call(nlmer, list(<formula
   value>, Orange))` makes predict(newdata)/simulate/bootMer fail with "the condition has
   length > 1" instead (m@call holds a formula object, not language). Fixtures use the
   call a user types (pitfall 153).
6. **gen_fixture_plots.R could not run**: line 14 read `...  # oracle pin (AGENTS.md);
   library(lattice)` — `library(lattice)` had become part of the comment, so `qqmath` was
   not found. Restored as its own line; re-running reproduces every existing plot fixture
   byte for byte (git status clean) and adds `nlmer_orange`.
7. devCrit's `isTRUE(REML) && !isLMM(object)` check was missing: `REMLcrit(<glmer or
   nlmer>)` returned a number; now R's error.
8. getME "devarg" names were theta names only (zip truncation); R uses theta names +
   fixef names for non-LMMs and fails in setNames when the lengths differ (nlmer nAGQ 0).
9. allFit on an nlmer fit (R: every optimizer "[failed]" with "results are not guaranteed
   when using nlmer") and drop1 were seen working in both, not compared (not in the brief).

## DESIGN decisions taken (options + choice)

- **N2-1 exception classes.** Options: one class for all of R's errors; or by kind.
  Choice (closest to N1-4): R's errors for what lme4 2.1-0 cannot do on an nlmer fit ->
  `NotImplementedError` with R's conditionMessage verbatim, even where the message is an
  artefact of R's evaluation ("object 'dpars' not found"); R's own stop/stopifnot checks
  -> `ValueError` (influence, REMLcrit, anova(m), devarg, vcov use.hessian);
  "no applicable method" -> `TypeError` (rstandard, as Z2-6). Table: `nlmm.NLMM_ERRORS`.
- **N2-2 predict(newdata, re.form = NA)** returns R's n x p matrix (ndarray), built as
  `tile(1.0 * beta)` (shortcut: not through model.matrix; same bits, X is all ones).
- **N2-3 predict(newdata) with random effects**: R's message names the first missing
  variable of the random terms; taken as the first term's first parameter (shortcut,
  correct for `p | g` and `(p1 + p2 | g)`).
- **N2-4 getME(m, "devfun")** returns a callable (as R) that raises R's error when called.
- **N2-5** `m.b` of an nlmer fit stays b(0) (N1-6; test_nlmer compares it with R's getME
  "b"); ranef uses the live `pp.b(1.0)` for NLMM; `m._u_slot = u(0)` (R's object@u).
- **N2-6** summary calls `_vcov_merMod` twice as R (so `summary(m, use_hessian=False)` of a
  glmer fit now has R's default-path `$vcov`).
- **N2-7** update(<nlmer fit>, ...) re-evaluates `nlmer(**call)`; a new `formula` raises
  NotImplementedError (no update.formula for three-part formulas here).
- **N2-8** H6 holds for nlmer text: no `Data:` and `Control:` lines (R prints
  `Control: nlmerControl(tolPwrss = 1e-08)`); anova heading without `Data:`.
- **N2-9** getME "glmer.nb.theta" of a non-NB fit stays Python NaN where R has NA_real_
  (as before; the test accepts NaN for R's NA there).

## Shared-structure changes

- `inference._vcov_merMod`: emits R's fallback warning; "differ by >1e-04" text (readers:
  vcov, summary, confint Wald, every glmer caller).
- `inference.summary`: `objClass` from `_obj_class(m)` (lmerMod/glmerMod/nlmerMod),
  `isLmer` FALSE for nlmer, two vcov calls; `print_merMod` uses `_obj_class`;
  `_merMod_msgs` returns [] for nlmer.
- `inference.getME`: NLMM errors for mmList/p_i/q_i/m_i, NLMM devfun; `Tp`/`l_i` no longer
  need mmList; `devarg` = R's names (theta + fixef for GLMM/NLMM) and R's length error.
- `driver.devCrit`: `REML=True` on a GLMM/NLMM raises R's error (REMLcrit callers).
- `accessors.ranef`: NLMM reads `m.pp.b(1.0)`.
- `nlmm.mkMerMod_nl`: sets `m._u_slot`; new `nlmm.NLMM_ERRORS`, `is_nlmm`, `check_nlmm`
  (used by prediction, profiling, bootmer, compare, diagnostics).
- `compare.update`: NLMM -> nlmer; `compare._anova_single`: NLMM error.
- `plots._id_labels`: grouping factors from `findbars` for NLMM; `plot_coef_data`'s error is
  R's exact text (the suffix "(lme4 2.0-6 ...)" removed; test_plots used `match=`).
- `helpers.rstandard`: class in the message from the fit.
- `tools/gen_fixture_plots.R`: `library(lattice)` restored; `nlmer_orange` case.

## Not verified

- allFit, drop1, rePCA, model_frame/model_matrix/terms/formula on nlmer fits (not in the
  brief; Python's model_matrix fails on the three-part formula, R's works).
- predict(newdata) error text for random terms whose first variable is not the first
  parameter; update with a formula; anova with more than two nlmer fits; vcov(full=TRUE).
- Wheels (scipy-openblas BLAS): not built or run.

## Acceptance

- `for m in debug safe fast; do zig build -Doptimize=$m; zig build test -Doptimize=$m;
  /tmp/lme4venv/bin/python -m pytest -q; done`: every C/C++ test PASS in each mode;
  pytest `2511 passed, 22 skipped` in debug, safe and fast (baseline before N2: 2386
  passed). `zig build test` (fast) exit 0.
- `/tmp/lme4venv/bin/python -m pytest -q tests/test_nlmer_post.py`: `125 passed`.
- `/tmp/lme4venv/bin/python -m pyflakes lme4python/`: no undefined names (4 pre-existing
  unused-variable notes); the import check over every module: ok.
- Re-running `gen_fixture_nlmer_post.R`: identical md5 of every file; re-running
  `gen_fixture_plots.R`: `git status` clean (old and new plot fixtures).

## DESIGN entry

```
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
```

## Pitfalls

```
## 150. Two accessors can read different states of the same fit
R's `ranef()` uses `object@pp$b(1)` while `getME(m, "b")` and `object@u` hold the
`fac = 0` state. They agree when the last PRSS step is zero (lmer, glmer) and differ for
nlmer (1e-7 relative). Read each accessor's source; do not reuse a stored `b`.

## 151. A summary method can call the same helper twice, and warn twice
`summary.merMod` calls `vcov()` for the standard errors and again for `$vcov`; each
call gives the Hessian fallback warning. Count R's warnings, not distinct ones.

## 152. A Matrix object's slot is not its `as.matrix()`
`as(V, "corMatrix")` computes both triangles of `@x` (`x/sd/rep(sd, each = n)`);
`as.matrix()` of the symmetric result copies one triangle. Record the representation
the Python object claims to hold (here `@x`), not a conversion of it.

## 153. R's error text can depend on how the call was built
`do.call(nlmer, list(<formula object>, Orange))` stores a formula object in `m@call`;
methods that re-evaluate the call (predict(newdata), simulate, bootMer) then fail with
"the condition has length > 1" instead of the error a user who typed the call sees.
Build oracle calls as a user types them (formula as language, data as a symbol).

## 154. A generator you did not touch may no longer run
A one-line edit (the oracle pin) turned `library(lattice)` into part of a comment in
gen_fixture_plots.R; its fixtures were still in git, so nothing noticed. Run a
generator before adding to it, and check that the old fixtures come back byte for byte.

## 155. `paste(1e-4)` is "1e-04"
R formats 1e-4 as `1e-04` in paste()/warning() (15 significant digits, fixed vs
scientific by width); a hand-written Python message with "0.0001" is not R's text.
```

## ROADMAP status

```
| 18 | N2 (Claude) | nlmer post-fit | done; summary/print (nlmerMod) byte-exact, vcov (Hessian, fallback warning), Wald confint, ranef+condVar, VarCorr, fitted/residuals/predict, logLik family, 48 getME names, anova, update, plot data, Z2 helpers bitwise vs R 2.1-0; R's errors verbatim for predict(newdata)/simulate/profile/confint profile+boot/bootMer/refit/hatvalues/cooks/influence/REMLcrit |
```
WP-NLMM: nlmer fit (N1) and post-fit (N2) done; lmList done (Z2).
