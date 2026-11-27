Tests: `/tmp/lme4venv/bin/python -m pytest -q tests/test_data_handling.py` (all: `/tmp/lme4venv/bin/python -m pytest -q`; `make test`)

> Integrated into DESIGN, pitfalls and ROADMAP after merge;
> DESIGN entries are authoritative.
Repro: `PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_data.R`

# Track K notes — WP-DATA: data handling

**Escalated first:** `docs/tracks/ESCALATION_K.md` — (1) integer `subset=` indices
(1- vs 0-based): not implemented, raises pointing there; (2) whether
`fitted()`/`residuals()` should return R's names (D11 E2 kept: ndarray; names on
`m.row_names` + `na_action(m)`).

Code: `lme4python/rformula.py` (`fixed_part`: model frame rows — subset,
extras `(weights)`/`(offset)`, na.action; `NaAction`, `napredict`, NA-aware
`data_column`/`r_factor`/`_na_rows`/`_take`), `lme4python/modular.py` (`lFormula`
arguments, random-term columns from the frame's rows, explicit levels in
`makeFac`, checks `checkNlevels`/`checkZdims`/`checkZrank`/`chkRank_drop_cols`/
`checkScaleX`, `mkRespMod` weights), `lme4python/driver.py` (`lmer` arguments,
`LmerControl` check fields, `devCrit` ldW, `m.frame` rows + extras, fixef
unscaling), `lme4python/accessors.py` (fitted/residuals padding),
`lme4python/inference.py` (2 small edits, see Shared-structure changes).
Fixtures `tests/fixtures/data/` (38 cases, README there), data
`tests/data/{sleepstudy_k,sleepstudy_na,sleepstudy_r,rz}.csv`.
Sources: lme4 2.0-6 `R/modular.R` (mkFormula, lFormula, checks, chkRank.drop.cols,
checkScaleX), `R/utilities.R` (mkRespMod, checkFormulaData), `R/lmer.R` (lmer,
devCrit, fitted/residuals/weights/fixef.merMod), `R/lmerControl.R`; R 4.5.3 stats
`model.frame.default`, `na.omit.data.frame`, `naresid.exclude`, `model.offset`;
Matrix 1.7-5 `rankMatrix`, `qr2rankMatrix`.

## Results (evidence)

Every case is a genuine R call with the arguments written as a user types them
(`subset = obs > 15`, `weights = w`, `na.action = na.exclude`, `offset = off`,
`control = lmerControl(check.rankX = "warn+drop.cols")`). Full cases are checked
**bitwise**: lFormula arrays (X, y, Zt, Lambdat, Lind, theta0, lower,
model.weights, model.offset), frame row names and the `na.action` attribute,
every devfun call, fit (fixef, theta, sigma, logLik, optinfo incl. derivatives),
whole `devcomp`, `logLik(REML = FALSE/TRUE)` (ldW), `nobs`, `weights()`, frame
names, accessors (ranef, VarCorr, as.data.frame, fitted, residuals + R's names);
NA compared by position (R's NA_real_ bits are not numpy's nan). lFormula-only
cases: R's warnings/messages **in order** and errors (exact text), X bitwise,
and `lmer()`'s error where R's fails.

| item | R cases (`tests/fixtures/data/`) | result |
|---|---|---|
| 1 na.omit / na.exclude / na.fail | `na_omit` (NA in y, x, character g; a whole level lost; NA in an unused column), `na_exclude`, `na_omit_intercept` (start values on the reduced y), `na_fail` (error) | bitwise |
| 2 subset, offset= | `subset_expr`, `subset_na_exclude` (padding to the subset's rows, names `16..180`), `subset_scale` (scale() on **all** rows, then subset), `offset_arg`, `offset_both` (`(offset)` + `offset()`, REML) | bitwise |
| 3 weights (ldW) | `weights_ml`, `weights_reml` (cross-criterion logLik uses ldW), `weights_intercept` (NA weight drops a row), `weights_na_exclude` (R's `logLik(m, REML=FALSE)` is NA: weights() pads NA), `weights_negative` (error) | bitwise |
| 4 rank-deficient X | `rankdef_reml` (REML with p = 2 after the drop), `rankdef_middle` (2 columns dropped by LINPACK pivot, kept order `(Intercept) Days2 halfa`), `rankdef_{warn,silent,stop,ignore}` (ignore: lmer fails with R's "Downdated VtV is not positive definite" — first run of the core's `LME4_ERR_RUNTIME` path) | bitwise / exact text |
| 5 explicit grouping levels | `levels_group` (reversed levels + an unused level, REML), `levels_interaction` (`Subject:half` ordered by both explicit orders), `levels_lhs` (`(half\|Subject)`, half levels `b a`); all `sleepstudy_r` cases use the explicit levels; Categorical code -1 = NA (`na_omit` again) | bitwise |
| 6 lmerControl checks | `nlev5_{warning,message}`, `nlev_gtr1_warning`, `nobs_nlev_{warning,message}` (R's switch without default: "message" is a no-op), `rankZ_{ok,stop,warningSmall}` (rank 19 < q = 20 decides), `formula_lhs_stop`, `scaleX_{warning,stop,warn_rescale,message_rescale,silent_rescale,ignore}` (rescaled X and fit; fixef unscaled as R) | bitwise / exact text |

Controls (each fails when its mechanism is removed): scale() evaluated after the
subset (X differs), no na.exclude padding, ldW = 0 (the D10 TD4 shortcut; ML
logLik of a weighted REML fit differs), weights / offset argument ignored (call
#0 differs), na.fail on NA data, no LINPACK pivot (R's own "Dropping columns
failed" guard trips), REML p before the drop (call #0), code-point instead of
explicit levels (Zt, levels), rank(Z) = q instead of R's rank (stops where R
passes). Plus: bool-array subset and array weights/offset reproduce the same R
traces. Generator reproducible (two runs, identical md5 of all files).

## Findings

1. **model.frame evaluates every variable on all rows, then subsets, then drops
   NAs.** `scale(Days)` / `poly()` therefore use rows that `subset` removes
   (shown in R: `subset_scale`). Ported in that order.
2. **`logLik(m, REML = !isREML(m))` is NA under na.exclude** in R: devCrit sums
   `log(weights(object))` and `weights()` pads NA (`weights_na_exclude`). Ported.
3. **check.scaleX "message+rescale" prints nothing** (only "warn+rescale" warns);
   the rescale kinds set `scaled:scale` without `scaled:center`, so fixef's
   intercept shift is `sum(numeric(0)) = 0` and only the scaled columns change.
4. **checkNlevels part 2 has no switch default**: `check.nobs.vs.nlev = "message"`
   silently does nothing; parts 1, 3, checkZdims, checkZrank stop with "unknown
   check level". checkZrank validates its level only when not "ignore".
5. R's `lmer` with `check.rankX = "ignore"` on a deficient X fails in the C++
   (`Downdated VtV is not positive definite`); ours gives the same text via
   `LME4_ERR_RUNTIME` → RuntimeError (first exercised path of D6's open item).
6. A comparison with NA (e.g. `subset = "Days > 2"` with an NA Days) is NA in R
   and inserts an all-NA row; we raise `NotImplementedError` in every comparison
   with a missing operand instead of returning False (numpy's NaN semantics would
   silently keep or drop rows).

## DESIGN decisions taken (K*)

- **K1** argument forms (closest to R): `subset` = bool array or an R expression
  string evaluated in data (`"obs > 15"`); `weights`/`offset` = numeric array or
  an R expression string (`"w"`, `"1/w"`); `na_action` = R's function name as a
  string: `"na.omit"` (default, as R's `getOption("na.action")`), `"na.exclude"`,
  `"na.fail"`; `"na.pass"` raises NotImplementedError. Integer subsets:
  escalated (E-K1). A logical subset must have length N (R recycles; shortcut).
- **K2** row names: R's data.frame row names of a Mapping are `"1".."N"`;
  `m.row_names` = `row.names(m@frame)`; `m.na_action` / `na_action(m)` =
  `NaAction(kind "omit"|"exclude", omit = 1-based positions, names)` (R's
  attribute); `fitted`/`residuals`/`weights` pad NA (nan) for na.exclude
  (napredict/naresid), still ndarrays (E2; names: escalated E-K2).
- **K3** missing values in input: float NaN, None / float NaN in object columns,
  Categorical code -1 = R's NA. pandas nullable dtypes (pd.NA) not handled.
- **K4** lmerControl check options as `LmerControl` fields with R's names (`.` →
  `_`) and defaults; `check_rankX` / `check_scaleX` validated in `__post_init__`
  (R's match.arg, exact names only). Not added: `autoscale`, `sparseX`,
  `standardize.X` (no effect in lme4 2.0-6 for the last two).
- **K5** "stop" checks raise `ValueError` (the existing checks did), warnings
  `warnings.warn`, R `message()` → logger (C4).
- **K6** `check.nobs.vs.rankZ`: rank by numpy SVD with R's relative tolerance
  (`max(dim) * eps`) instead of Matrix's sparse QR (CSparse, not vendored).
  Shortcut, comment in code: a borderline singular value could decide differently.
- **K7** rescaled X (check.scaleX `*rescale`): fit and `fixef` as R;
  `vcov`/`model_matrix`/`summary` raise NotImplementedError (R unscales them via
  `scale_vcov`/`sweep`; not ported) rather than mix scales.

## Shared-structure changes

- `rformula.FixedPart`: + `weights`, `rows`, `row_names`, `na_action` (defaults
  None). `fixed_part(formula, data, contrasts, subset, weights, offset,
  na_action)` (new args positional-compatible). `vals` are no longer
  `_drop_unused` before row selection (after it, as R). New `NaAction`,
  `napredict`, `_take`, `_na_rows`, `_extra`, `_subset_rows`.
- `rformula.data_column`: NA no longer raises; object columns keep NA as None;
  Categorical code -1 kept (NA). `r_factor`/`_drop_unused` keep code -1.
  Comparisons with a missing operand raise NotImplementedError. `poly()` with NA
  raises R's error; `scale()` with NA raises NotImplementedError.
- `modular.LFormula`: + `weights`, `rows`, `row_names`, `na_action`, `X_scale`.
  `lFormula(..., subset, weights, na_action, offset, control)`. `modular._column`
  and `_isna` removed (unused); random-term columns come from
  `rformula.data_column` (Categoricals keep their levels: `makeFac` accepts an
  `RFactor`, `_is_factor(RFactor)` is True). `mkRespMod(..., weights=)`.
- `driver.LmerControl`: + 8 check_* fields; `driver._checkCtrlLevels(cstr, val,
  smallOK=False)`; `driver.CHECK_RANKX`, `CHECK_SCALEX`. `LmerMod`: +
  `na_action`, `row_names` (Track L's predict needs them for napredict).
  `m.frame` holds the frame's rows (+ `"(weights)"`, `"(offset)"` columns as R);
  `m.fixef` is R's `fixef()` (unscaled for a rescaled X). `lmer(...)`: + keyword
  args `subset, weights, na_action, offset` (after `contrasts`, additive).
- `inference.na_action` returns `m.na_action`; `inference.weights` pads NA;
  `vcov`/`model_matrix` refuse a rescaled X (`_no_rescale`).
- Tests changed (old assertions said "not implemented" for what this brief
  ports): `test_glue_sleepstudy.py` (NA now dropped / na.fail error; one-sided
  formula left the NotImplemented list: it is R's check.formula.LHS error;
  constant-x row left test_R_checks), `test_shapes.py`
  (`test_rank_deficient_X_drops_column`), `test_fixed_formula.py`
  (`test_control_term_order_by_degree`: the unsorted-term X is now dropped, so
  "X" mismatches).

## Not verified / not done

- `print`/`summary` text: R prints `Weights:`, ` Offset:`, ` Subset:` lines and
  `fit warnings:` (msgRankdrop / msgScaleX); not ported (WP-INF text).
- `fixef(m, add.dropped = TRUE)`, `predict` with dropped columns (WP-PRED).
- na.pass; NA inside a subset expression; logical-subset recycling; integer
  subsets (escalated); pandas nullable dtypes.
- `autoscale` (lme4 2.x) not ported; `sparseX`/`standardize.X` not added.
- check.scaleX sd: ported with R's long-double var; a numpy-var control did *not*
  change these fixtures' bits (no evidence the long double matters here).
- checkZrank with "Small" levels on a > 1e6-entry Zt (skip branch) not run.
- Zero weights (R: allowed, log(0) = -Inf in the core) not run against R.

## DESIGN entry

```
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
```

## Pitfalls

```
## 52. model.frame evaluates variables before `subset`

`scale(x)`/`poly(x)` in a formula use every row of data, also the rows
`subset=` then removes; subsetting the data first gives another X.
**Check:** `subset_scale` fixture (X row 16 = (Days - mean(all))/sd(all)).

## 53. A missing value in a comparison is NA, not FALSE

`NaN > 2` is False in numpy; R's NA in a subset inserts an all-NA row, in a
formula variable it drops the row. Never let numpy's comparison decide.

## 54. An accessor's NA padding can reach a criterion

`devCrit` sums `log(weights(m))`; under na.exclude `weights()` pads NA, so R's
`logLik(m, REML = !isREML(m))` is NA. Port the accessor chain, not the formula.

## 55. A `switch()` without a default is a silent no-op

`check.nobs.vs.nlev = "message"` passes `checkCtrlLevels` and then does nothing;
sibling checks with a default arm stop with "unknown check level".
**Check:** each accepted level through each switch, in R.
```

## ROADMAP status

WP-DATA: items 1 (na.action), 2 (subset; integer indices ⛔ ESCALATION_K), 3
(weights), 4 (offset=), 6 (explicit levels, grouping factors), 7 (rank-deficient
X), 8 (checks: nobs.vs.rankZ, nlev.gtreq.5, rankX variants, formula.LHS, scaleX
incl. rescale; not `autoscale`/`standardize.X`/`sparseX`) ✅; item 5 (contrasts)
was Track I. Open: summary/print lines (Weights/Offset/Subset, fit warnings),
vcov/model.matrix of a rescaled fit, `fixef(add.dropped=)`.
