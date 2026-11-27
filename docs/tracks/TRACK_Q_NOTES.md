Tests: `make -j8 && make shared && /tmp/lme4venv/bin/python -m pytest -q tests/test_followups.py` (all suites: `make test`, `/tmp/lme4venv/bin/python -m pytest -q`)

> Integrated into DESIGN, pitfalls and ROADMAP after merge;
> DESIGN entries are authoritative.
Repro: `PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_followups.R` (identical bytes on re-run, checked)

# Track Q — follow-ups: influence, predict newdata (NA, levels), print lines

All three goals are done. Every check compares against a genuine R 4.5.3 / lme4
2.0-6 call. Values match bitwise (0 ulps) and text matches byte for byte. Fixtures
are in `tests/fixtures/followups/` (README there); tests are in
`tests/test_followups.py` (60 tests).

## Results (with evidence)

### 1. `influence(m)` + dfbeta / dfbetas / cooks.distance (lme4 2.0-6 methods.R)

`diagnostics.influence(m, groups=None, data=None, maxfun=1000, do_coef=True,
start=None, parallel="no")` is a port of influence.merMod. It refits with
`compare.update(m, data=<data + .groups (+ .case) + del>, subset="(.groups !=
del)", start={"theta": m.theta}, control=lmerControl(optCtrl={"maxfun": maxfun}))`,
with warnings suppressed as R does. It returns `InfluenceMerMod`. Also ported:
`dfbeta(infl, which)`, `dfbetas(infl)` (R's "non-conformable arrays" error when
p = 1), and `cooks_distance(infl)`, which is cooks.distance.influence.merMod
(base `solve` = LAPACK dgesv + dgecon; `v %*% M %*% v` = R's matprod dgemv "T"
then dgemv "N").

Seven R cases, every element bitwise (`test_influence`,
`test_influence_derived`):
- sleepstudy grouped by Subject (REML);
- grouped by case (ML, 180 refits);
- numeric groups (`Days`);
- Dyestuff `(1|Batch)`, p = 1;
- crossed Penicillin;
- `||` (names `Subject` / `Subject.1`);
- weights + na.exclude (180 refits, including the NA rows).

Every refit matches: feval, `converged`, fixef, var.cov comps, vcov.
`influence(m, do_coef=False)` returns R's `hat`.

Controls (`test_influence_controls`):
- refits started from another theta change both `fixed_effects_sub` and `feval`;
- numpy's `inv` + `@` give a different cooks.distance than R (5 of 18 values).

Prerequisite: `lmer(start=)`. R's influence passes `start = list(theta =)`, and
our driver refused start values. I ported R's `getStart` (nAGQ = 0) and the
`is.null(start)` condition of mkLmerDevfun's `(1|f)` start values:
- `test_start`: a numeric start, `list(par, theta)` with R's "ignoring
  start$theta" message, and R's three error messages;
- `test_start_skips_intercept_start_values`: mkLmerDevfun's theta with and
  without start, vs R.

Finding: our C3 warning ("unknown NLopt option(s)", our own deviation from R)
ended up in `optinfo.warnings`. That made every refit `converged = FALSE`, because
R's lmerControl(optCtrl = list(maxfun =)) is an unknown NLopt option. It also
made `print`/`summary` report "1 optimizer warnings" where R reports none. Fixed
in `optwrap`: that warning is still emitted, but it no longer goes into
`optinfo.warnings`.

### 2. `predict(m, newdata)` with Track K's data handling

`prediction.py` now reads every newdata column through `rformula.data_column`.
`modular._column` is removed: nothing else used it. What this gives:
- duck-typed Categorical columns (levels in another order, unused levels) work in
  the fixed and random parts;
- fits with explicitly levelled factors now predict: `m.frame` keeps them as
  RFactor, so `_newdata_X`'s guard passes;
- NA follows predict's default `na.action = na.pass`.

| NA in newdata | R's result, ported |
|---|---|
| numeric fixed covariate | NA prediction. R's matprod sees a NaN and uses `simple_matprod` for **all** rows: a plain double sum (not long double, not BLAS) |
| fixed factor (plain column) | get.orig.levs adds NA as a level, so X gets one column too many and R stops with "non-conformable arguments" |
| grouping variable | "NAs are not allowed in prediction data for grouping variables unless allow.new.levels is TRUE"; with `allow_new_levels`, that term's Zt column is empty (no random effect for that row) |
| random-term covariate | NA (NaN entry in Zt) |

Six R cases, 25 calls (`test_predict_newdata`), including crossed factors with NA
in one factor only, `re_form`, `random_only`, and a 2000-row newdata.

Controls (`test_predict_newdata_controls`):
- a long double sum and BLAS dgemv both give other bits than R on
  `pred_cake_matprod`; this is how I found that R uses a double sum;
- keeping the stand-in level's Zt entries for an NA grouping value changes
  `pred_crossed`.

Before the change, 20 of the 25 calls failed (TypeError / NotImplementedError /
DID NOT RAISE).

### 3. print / summary text: Weights / Offset / Subset lines, fit warnings

- `inference._prt_call` prints R's `Weights:`, ` Offset:`, ` Subset:` lines for
  arguments given as R expression strings, deparsed as R does.
- `summary(m).fitMsgs` and `print_merMod` give R's `fit warnings:` block:
  msgRankdrop, then msgScaleX.

Eight R cases (`test_print_text`, `test_summary_text`), byte-exact without the
Data line (H6):
- weights (REML), offset (ML), subset;
- weights + offset + subset + na.exclude together;
- rank-deficient X;
- X on very different scales;
- both of the above;
- warn+rescale (print only).

The fit-time messages and warnings also match R's, in order. Before the change all
15 text tests failed.

## Findings

- R's `matprod` with any NaN/Inf uses `simple_matprod` with a **double**
  accumulator for the whole matrix. One NA row changes the code path, but not the
  bits, of every other row. Pitfall 72.
- influence's refits go through `update()`, which **replaces** the fit's own
  `subset` and `control`. A model fitted with `subset=` is refitted on all rows
  minus the deleted group. Ported as R does.
- The `converged` bug above: a Python-only warning must not reach an R-visible
  structure. Pitfall 74.
- `dfbetas` on p = 1 fails in R itself ("non-conformable arrays"). Ported as an error.
- NA in a fixed-part factor column of newdata is an error in R, not an NA
  prediction. Pitfall 75.

## DESIGN decisions taken (options + choice)

- **Q1 `InfluenceMerMod`** (R list → dataclass, D3). R's names cannot be
  attributes (`fixed.effects[-Subject]`), so they map to `fixed_effects`,
  `fixed_effects_sub`, `var_cov_comps`, `var_cov_comps_sub`, `vcov`, `vcov_sub`,
  `groups`, `deleted`, `converged`, `function_evals`; `do_coef=False` sets only
  `hat`. Options for `vcov_sub`: a dict keyed by label, a list, or an array.
  Chosen: an ndarray of n × p × p, rows in `deleted` order. `deleted` holds the
  raw values (str or float), in R's unique() order.
- **Q2 `lmer(start=)`**: R's numeric vector → array-like; R's `list(par=, theta=)`
  → a dict with those keys. Other names raise R's error (`fixef`/`beta` are
  invalid for nAGQ = 0, as in R). `start` is recorded in `m.call`, so update()
  keeps it, as R's call does.
- **Q3 print lines for array arguments**: R deparses the expression the user
  typed. An array has no such text. Options: omit the line; print a placeholder
  such as `<array>`; print the values. Chosen: **omit**, following H6's Data line
  (`test_print_text_array_arguments`). The owner may want to review this, since
  it is user-visible.
- **Q4 influence scope**: only `parallel="no"`. `groups` with several columns
  raises NotImplementedError: R pastes *every* column of
  `as.matrix(data)` (formatted, padded) per row, which is close to per-row
  deletion. `ncores` (deprecated in R) is not accepted.
- **Q5 predict NA scope**: only R's default `na.action = na.pass` (no
  `na_action` argument). NA in an interaction/nested grouping factor, or in a
  grouping variable also used as a covariate, raises NotImplementedError. The port
  substitutes an existing level so mkReTrms' levels and term order stay R's, and
  that substitution is only proven for single-variable factors.

## Shared-structure changes

- `driver.getStart(start, rho)`: implements R's getStart (was: raise unless None).
  `driver.mkLmerDevfun(lf, start=None)`: new keyword. `lmer()` passes `start` and
  records it in `m.call["start"]`. **Track P's item 4 is also `start=`.** When
  merging, keep one getStart. Both port the same R function; this one is checked
  against R in `test_start*`.
- `driver.optwrap`: `optinfo.warnings` no longer holds our C3 "unknown NLopt
  option(s)" warning (the warning is still emitted). Read by
  influence's `converged` and by `inference._prt_warn`'s warning count.
- `modular._column` removed (no users left).
- `prediction`: `_labels` takes data_column values (RFactor too) and gives None
  for NA. `_nrow` counts via data_column (Categoricals). `_dgemv` gained R's
  simple_matprod path. `_relevel` maps NA. `mkNewReTrms` handles NA. Its
  `flist` codes are -1 at NA rows.
- `inference.SummaryMerMod.fitMsgs` is now filled (was always `[]`).
  `print_merMod` prints `fit warnings:`. `_prt_call` may print 3 more lines. New
  `inference._merMod_msgs(m)` recomputes the messages from `m.call` / `m.lf`,
  because lFormula does not keep them. Proposed later cleanup: store them in
  `LFormula` (modular, not in this lane).
- `diagnostics.cooks_distance` also accepts an `InfluenceMerMod`.
- `__init__`: + `InfluenceMerMod`, `dfbeta`, `dfbetas`, `influence`.

## Not verified / not done

- influence with `groups` of several columns, `parallel`, `ncores`; GLMM branches.
- `simulate(newdata=)` with NA (it now goes through the same mkNewReTrms; not
  checked against R). predict's `na.action` other than na.pass; `se.fit`.
- NA in a factor covariate *inside* a random term (e.g. `(f|g)` with NA f).
- The `Control:` line of summary (H6 still omits it), and the Data line.
- `_merMod_msgs` for a model whose `m.call` cannot be re-evaluated (e.g. a
  hand-built LmerMod).
- simple_matprod with Inf (only NaN was run).

## Proposed doc changes

- ROADMAP: WP-DIAG "influence() open" → done (plots still open). WP-PRED
  follow-up done. WP-DATA/WP-INF print lines done. Note on WP-OPT: `start=` is
  done here (Track Q).
- tests/fixtures/README.md: add a line for `followups/` (README inside).

## DESIGN entry

```
## D19 — `DESIGN` Follow-ups (Track Q) `DECIDED`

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
```

## Pitfalls

```
## 72. One NA switches R's whole matrix product to a plain double loop

`X %*% beta` with any NaN/Inf in X or beta goes to `simple_matprod` (double
accumulator, every row), not BLAS dgemv and not long double.
**Check:** a newdata with one NA row and many others (`pred_cake_matprod`).

## 73. update() replaces the call's arguments

influence.merMod refits with `update(model, subset = ..., control = ...)`: the
model's own subset and control are dropped, not combined.

## 74. A Python-only warning must stay out of R-visible state

Our extra nloptr warning (C3) landed in `optinfo$warnings`, turning influence's
`converged` FALSE and the printed warning count non-zero.
**Check:** compare every field R derives from optinfo, not just the fit.

## 75. NA in a newdata factor column becomes a level

predict's get.orig.levs appends `unique(as.character(x))`, NA included, and
model.frame's `factor(, exclude = NULL)` keeps it: X gains a column and R stops
("non-conformable arguments"). A numeric NA just gives an NA prediction.

## 76. `t(vapply(..., numeric(1)))` is a row, not a column

dfbetas.influence.merMod fails for p = 1 in R itself.
```

## ROADMAP status

- WP-DIAG: `influence()` (+ dfbeta, dfbetas, cooks.distance of it) ✅ (Q). Plots still 👤.
- WP-PRED follow-up: newdata via `rformula.data_column` (Categoricals, NA as na.pass) ✅ (Q); se.fit still open.
- WP-DATA / WP-INF: print/summary `Weights:`/` Offset:`/` Subset:` lines and `fit warnings:` ✅ (Q).
- WP-OPT item 2: `start=` ✅ (Q, needed by influence; reconcile with Track P). `verbose=` not touched.
