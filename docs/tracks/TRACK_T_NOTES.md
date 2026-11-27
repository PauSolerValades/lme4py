Tests: `/tmp/lme4venv/bin/python -m pytest -q tests/test_matrix.py` (326: 303 cells + 4 controls pass, 19 profile cells skipped, ~5 s); slow cells: `/tmp/lme4venv/bin/python -m pytest -q -m slow tests/test_matrix.py` (19, ~80 s)

> Integrated into DESIGN, pitfalls and ROADMAP after merge;
> DESIGN entries are authoritative.
Repro: `PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_matrix.R` (~5 min; re-run 3 times, identical bytes: `git status` of `tests/fixtures/matrix` empty after each)

# Track T notes — combination matrix: post-fit functions x fit options

## Result

19 fit configurations x up to 19 post-fit cells = **322 cells**, each from a genuine R
call (`tools/gen_fixture_matrix.R`, fixtures `tests/fixtures/matrix/<config>/`, format
in its README). A cell passes if every value is bitwise equal to R's, every printed
text byte-exact (minus R's `Data:`/`Control:` lines, DESIGN H6), or, where R stops,
we raise R's message — **and the warnings and messages R signalled are ours, in
order** (302 of 303 non-slow cells already matched on conditions when this check was
added; the one difference was a bug, fixed below).

**All 322 cells pass.** Before Track T, 80 of them failed (run of the final test file
and fixtures against `lme4python/` at b33f0fb: `82 failed, 244 passed` incl. 2
controls; list in the table: `F`).

Legend: ✓ passed before; F failed before, fixed; E R stops, we raise R's message; EF R
stops, we raised another error/none before, fixed; · not in the matrix.

| config | summ | print | vcov | wald | profile | boot | update | anova | refitML | refit | predict | pred_nd | pred_fix | sim | ranef | infl | allFit | aF_sum | aF_print |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ss_reml | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | F | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| ss_w_reml | ✓ | ✓ | ✓ | ✓ | F | F | ✓ | F | F | F | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| ss_w_ml | ✓ | ✓ | ✓ | ✓ | F | F | ✓ | ✓ | ✓ | F | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | · | · | · |
| ss_off_reml | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | F | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| ss_sub_ml | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | F | ✓ | F | ✓ | ✓ | ✓ | F | ✓ | ✓ | ✓ | ✓ | ✓ |
| ss_naexcl_reml | ✓ | ✓ | ✓ | ✓ | ✓ | F | ✓ | ✓ | ✓ | EF | ✓ | ✓ | ✓ | F | ✓ | EF | ✓ | ✓ | ✓ |
| ss_naomit_ml | ✓ | ✓ | ✓ | ✓ | ✓ | F | ✓ | ✓ | ✓ | F | ✓ | ✓ | ✓ | F | ✓ | EF | · | · | · |
| ss_w_naexcl_reml | ✓ | ✓ | ✓ | ✓ | F | F | ✓ | F | F | EF | ✓ | ✓ | ✓ | F | ✓ | EF | · | · | · |
| ss_subna_reml | F | F | F | F | F | F | F | F | F | F | F | F | F | F | F | EF | · | · | · |
| ss_subna_naexcl_ml | F | F | F | F | F | F | F | F | F | EF | F | F | F | F | F | EF | · | · | · |
| ss_bobyqa_reml | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | F | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | · | · | · |
| ss_nm_reml | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | F | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | · | · | · |
| ss_nlminb_ml | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | F | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | · | · | · |
| ss_diag_reml | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | F | F | ✓ | F | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | EF | ✓ |
| ss_cs_ml | ✓ | ✓ | ✓ | ✓ | F | F | F | F | ✓ | F | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | · | · | · |
| ss_ar1_ml | ✓ | ✓ | ✓ | ✓ | EF | F | F | F | ✓ | F | ✓ | ✓ | ✓ | ✓ | ✓ | E | · | · | · |
| cake_factor_reml | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | F | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | · | · | · |
| pen_crossed_reml | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | F | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | · | · | · |
| pastes_nested_ml | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | F | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | · | · | · |

Totals: ✓ 241, F 70, EF 10, E 1, not run 39. Open: none.

### Selection (what is in the matrix and why)

- Configurations: sleepstudy `Reaction ~ Days + (Days|Subject)` REML (baseline) and
  with each fit option: `weights = w` (REML and ML), `offset = off`, `subset = obs >
  15`, `na.action = na.exclude`, the default `na.omit` on data with NAs, weights +
  na.exclude, `subset = junk > 0` on a column with NAs (na.omit and na.exclude),
  `optimizer =` bobyqa / Nelder_Mead (REML) / nlminbwrap (ML), `diag()` (REML),
  `cs()` and `ar1()` (ML); cake (factor fixed effects), Penicillin (crossed),
  Pastes (nested `batch/cask`, ML).
- Cells: every brief function on every configuration, as a user writes it (`update`
  drops one term; `anova(m0, m)` of that update; `refit(m, simulate(m, seed = 1))`;
  `predict` with newdata = rows 21:30 of the data, with and without random effects;
  `influence(m, groups = <the grouping factor>)` (per-observation influence is 180
  refits, the group version is what users run); boot with nsim = 20, seed = 101).
- `allFit` (+ summary + print) only where the fit option must survive allFit's
  `update()`: plain, weights, offset, subset, na.exclude, diag (6 configurations).
- Profile cells (19, ~5 s each in Python) are marked `slow` and skipped unless
  selected (`-m slow`); the default suite takes ~56 s.

## Fixes (each cell above marked F/EF failed before; all ports of R's code)

1. **refitML / refit / profile / boot on weighted fits** (the brief's example).
   `refitML`: R passes `weights = rr$weights` to `new(lmerResp)`; ours passed none
   (raised NotImplementedError). `refit`: `mkRespMod(model.frame(object))` includes
   the `(weights)` column; pp copy keeps `Xwts` (R's `pp$copy()`). Fixed-effect
   profile: R builds `new(lmerResp, y = y)` then `rr$setWeights(w)`, which sets
   weights, sqrtrwt and ldW but **not sqrtXwt** — so R profiles the fixed effects of a
   weighted fit with unit X weights. Ported as is; control: sqrtXwt = sqrt(w) makes
   `ss_w_ml-profile` differ. (A possible lme4 bug: the fixed-effect profile CIs of a
   weighted fit are not those of the weighted model. Reported here, not "fixed".)
2. **refit(m, simulate(m))** (R's documented idiom; every config's refit cell): a
   `SimFrame` is R's data.frame (a list): first column, with its `na.action`
   attribute. Then R's `newresp[-na.act]` when the frame has an na.action and newresp
   none, and R's own errors: `replacement has N rows, data has n` (`[[<-.data.frame`)
   and `length(newresp <- as.numeric(as.vector(newresp))) == length(rr$y) is not TRUE`
   (both messages checked in R). On na.exclude fits R's idiom fails (the simulation is
   padded and carries na.action, so nothing is dropped): we raise R's message.
3. **simulate**: row names are `names(fitted(m))` of the non-NA rows (the frame's row
   names, e.g. "16".."180" under subset), not "1".."n"; with an na.exclude fit each
   column is `napredict`ed (NA at the omitted rows, their names refilled); new
   argument `na_action` = R's `na.action` (replaces the class of the fit's na.action,
   as `.simulateFun`); `SimFrame.na_action` = attr "na.action".
4. **bootMer on fits with omitted rows**: the guard (meant as NotImplementedError)
   crashed with numpy's "truth value of an array" error; R calls
   `simulate(x, nsim, na.action = na.exclude)` and `refit(x, ss[[i]])` drops the NA
   rows again — ported (na.exclude and na.omit fits).
5. **anova(m0, m) of subset fits**: R's heading has `Subset: <expr>` (abbrDeparse)
   and stops with "all models must use the same subset" when they differ.
6. **update() of a fit with a covariance special**: `update.formula` writes
   `Reaction ~ (diag(Days | Subject))`; our formula parser did not unwrap the
   parentheses around a special (R's findbars_x does).
7. **profile / boot for cs() and ar1()**: getVC/setVC/setProfPar/getProfLower/Upper
   for cs/ar1 ported (par = (sd..., rho); `nc.` = 1 for hom). R's own ar1 profile
   stops ("objective in x0 returns NA") after an R warning "NaNs produced" from
   `sqrt(1 - rho^2)` in ar1's getTheta — now warned too (Track J had silenced it).
   cs's getTheta: numpy's 0/0 warning at rho = 1 (the unused last loop value) leaked
   into bootMer's message table ("20 warning(s): invalid value encountered") — now
   silent, as R (cs's getTheta uses suppressWarnings).
8. **summary(allFit) of a diag() fit**: R stops with "length of 'dimnames' [2] not
   equal to array extent" (getVCNames gives 2 names + sigma, as.data.frame(VarCorr)
   3 values + sigma); ours returned a table. Ported R's error.
9. **NA in a `subset=` comparison** (influence on data whose grouping column has an
   NA; `subset = junk > 0` with NA junk): R's `[.data.frame` inserts an all-NA row
   (row names `NA`, `NA.1`, ...) that na.omit/na.exclude then omits (it is in
   na.action: na.exclude pads an extra NA for it, refit drops it), na.fail stops.
   Before: NotImplementedError (pitfall 53). Now ported for a comparison at the top
   of the subset expression (`_NALogical`); influence with an NA group stops like R
   ("0 (non-NA) cases", when the NA group itself is deleted).

## Findings

- R's fixed-effect profile of a weighted fit ignores the weights in X (fix 1).
- R's `refit(m, simulate(m))` fails on every na.exclude fit with omitted rows
  ("replacement has 180 rows, data has 166"); `refit(m, simulate(m)[[1]])` works, and
  bootMer works (it passes the column).
- R's `influence()` fails on any data whose grouping column has an NA, and on any
  ar1 fit (`start = list(theta =)` vs par length: "starting value of 'par' has length
  not equal to 2"); R's profile fails on the ar1 example; summary(allFit) fails on
  diag() fits. We reproduce each error.
- The conditions check found one real bug (fix 7, cs) and one missing R warning (ar1);
  all 322 cells' warnings/messages now equal R's in order.

## DESIGN decisions taken (T*)

- **T1** fixture layout: one directory per fit configuration (cells as keys/files),
  not one per cell (322 directories); README in `tests/fixtures/matrix/`.
- **T2** pass criterion: bitwise values, byte-exact text minus `Data:`/`Control:`
  (H6), R's error message for R errors (any exception type), and R's conditions
  (warnings + logger messages, C4) in order.
- **T3** `simulate(..., na_action=None)`: None = R's missing; "na.exclude" / "na.omit"
  / "na.pass" (R's class "NULL": no padding) / "na.fail" (R: `na.fail(NA)` stops,
  "missing values in object"); options: a callable like R, or strings like `lmer`'s
  `na_action` — took strings (consistent with K1). `SimFrame.na_action` added.
- **T4** `refit(m, SimFrame)` honours its na_action; a dict is an R list without
  attributes (NA rows dropped).
- **T5** NA comparisons are ported only at the top of a `subset=` expression;
  `&`/nested comparisons with NAs and formula variables still raise
  NotImplementedError.
- **T6** slow cells skip themselves unless `-m` selects `slow` (local to
  tests/test_matrix.py; Track R's slow tests keep running by default, R3).
- **T7** `simulate(newdata=)` of an na.exclude fit: NotImplementedError (R pads the
  newdata simulation at the *fit's* omitted positions; meaningless, not in the matrix).

## Not verified

- `simulate(na_action=)` with "na.omit"/"na.pass"/"na.fail" given explicitly (only
  "na.exclude", via bootMer on na.omit and na.exclude fits).
- `refit` with a short newresp that divides n (R's stopifnot message checked in R by
  hand: `refit(m, Reaction[1:90])`; ours raises the same text; not a fixture).
- cs/ar1 `setProfPar` with `hom = TRUE` on a profile that R completes (R's ar1
  profile stops; cs in the matrix is heterogeneous); `prof_scale = "varcov"` for
  cs/ar1 (R stops with its own message, ours NotImplementedError).
- influence's per-group results when the grouping column has an NA (R stops at the
  NA group, so the other groups' refits are never compared); the NA-row mechanism
  itself is checked by the two `ss_subna_*` configurations (every cell).
- allFit on 13 of the 19 configurations; per-observation influence (groups missing).

## Shared-structure changes

- `prediction.SimFrame`: new field `na_action` (default None) — read by `compare.refit`.
- `prediction.simulate`: new keyword `na_action`; `row_names` = the frame's row names
  (were "1".."n"); na.exclude fits: columns padded to N rows — read by `bootMer`,
  `refit`, users.
- `compare.refitML`: weights to the response; result carries `na_action`, `row_names`.
- `compare.refit`: weights, `Xwts` copied, `SimFrame` accepted, `newresp[-na.act]`,
  R's error messages.
- `compare.anova`: "all models must use the same subset"; heading line `Subset: ...`.
- `profiling._check_kind`/`getVC`/`setVC`/`setProfPar`/`getProfLower`/`getProfUpper`:
  cs and ar1; fixed-effect profiles of weighted fits.
- `bootmer.bootMer`: fits with omitted rows allowed (simulate with na.exclude).
- `allfit.summary_allFit`: R's error when VC names and sdcor columns differ.
- `modular.parse_formula`: unwraps parentheses around a covariance special.
- `modular.Covariance.getTheta`: cs silent at rho = 1; ar1 warns "NaNs produced".
- `rformula`: `_Eval(data, na_logical=False)`, `_NALogical`; `_subset_rows` returns
  -1 for an NA; the model frame names those rows `NA`, `NA.1`, ... and omits them.
- Existing tests changed: `tests/test_compare_refit.py::test_refit_control` now
  expects R's exact message for a 179-value newresp ("replacement has 179 rows, data
  has 180", was the regex "length"); `tests/test_data_handling.py::
  test_unsupported_data_arguments_raise`: subset `Days > 2` with an NA Days is now
  ported, so instead of NotImplementedError it checks R's 115 rows and na.action
  names `5 14 ... 50 NA 150` (from R 4.5.3).

## Proposed doc changes

- ROADMAP WP-CI: weighted fits done (refitML, profile, boot); WP-DATA: NA in a
  subset comparison done (top level).
- DESIGN D16 (simulate): row names and na.exclude padding now as R; `na_action=`.
- DESIGN D23x O7: cs/ar1 in profile/boot and prior weights in fixed-effect profiles
  are implemented.

## DESIGN entry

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

## Pitfalls

## 94. A setter can update a field and leave its sibling

`lmResp::setWeights` sets weights, sqrtrwt and ldW but not sqrtXwt; R's fixed-effect
profile of a weighted fit therefore runs with unit X weights.
**Check:** list every field the C++ setter writes; a control with the "natural"
value must fail.

## 95. An NA in a logical subset inserts a row

`d[c(TRUE, NA), ]` has an all-NA row named "NA" ("NA.1", ...); na.omit drops it but
records it in na.action, so na.exclude pads an extra NA and refit's `newresp[-na.act]`
counts it.
**Check:** `names(attr(model.frame(..., subset = x > 0), "na.action"))` with NA x.

## 96. An attribute of a list travels with its first element

`refit(m, simulate(m))` copies the data.frame's na.action onto the response; a padded
(na.exclude) simulation is then not re-dropped and R stops; `simulate(m)[[1]]` works.
**Check:** call the function with the object the idiom passes, not its column.

## 97. Warning suppression is per call site

R's cs getTheta wraps its sqrt in suppressWarnings, ar1's does not ("NaNs produced"):
silencing numpy everywhere hides an R warning, not silencing it adds one.
**Check:** compare the warnings of each cell with R's, in order.

## 98. An R summary method can stop where the fit works

summary(allFit) of a diag() fit fails in R (dimnames length); the port must raise too.

## ROADMAP status

- WP-CI: weighted fits (refitML, profile incl. fixed effects, bootMer) ✅; cs()/ar1()
  in profile and bootMer ✅ (T).
- WP-DATA: NA in a `subset=` comparison ✅ (top level, T5).
- WP-PRED: simulate row names / na.exclude padding / `na_action=` ✅ (T).
- WP-CMP: refit(m, simulate(m)), refit/refitML with weights, anova Subset line ✅ (T).
- Combination matrix (Track T): 322 cells pass, none open.
