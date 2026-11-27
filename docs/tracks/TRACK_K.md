# Track K — WP-DATA: data handling

Rules: `docs/tracks/COMMON.md` (read it first: Escalation, Shared structures).
Backlog: `docs/ROADMAP.md` WP-DATA — items in order, as many as you can verify
(items 5 and the fixed-part half of 6 were done by Track I; see DESIGN D14).

## Goal

`lmer(..., subset=, weights=, na_action=, offset=)` as R, bitwise:
1. Missing values: `na.omit` (R's default), `na.exclude` (fitted/residuals padded
   with NA as R), `na.fail`; the model frame, row names and `nobs` as R.
2. `subset=` (a boolean mask or row indices; R semantics), `offset=` argument
   (combined with `offset()` terms as R does).
3. Prior `weights=`: the core supports them (lmResp weights); remove D10's TD4
   shortcut (`ldW = 0`) and compute R's `ldW` exactly (R sums in long double).
4. Rank-deficient X: drop columns with R's message (`chkRank.drop.cols`), incl.
   the REML `p` R then uses.
5. Explicit levels for **grouping** factors (D9 B2 "later"; Track I did the fixed
   part): duck-typed pandas Categorical as in D14.
6. Remaining `lmerControl` checks (`check.nobs.vs.rankZ`, `check.nlev.gtreq.5`,
   `check.rankX` variants, `check.formula.LHS`, `check.scaleX`).

## Ownership

`lme4python/modular.py` (`lFormula`, data columns, checks), `rformula.fixed_part`
(model frame NA/subset handling), `driver.py` (`lmer` arguments, `mkRespMod`
weights/offset, `devCrit` ldW), `accessors.fitted/residuals` (na.exclude padding);
tests `tests/test_data_handling*.py`; generator `tools/gen_fixture_data.R`;
fixtures `tests/fixtures/data/<case>/`; notes `docs/tracks/TRACK_K_NOTES.md`.
Tracks L (predict/simulate) and M (anova/update/refit, multi-term summary) run in
parallel: keep `lmer()`'s signature additive (new keyword arguments only).

## Acceptance

Per item: genuine-R cases with lFormula arrays, devfun-call trace, fit, devcomp
and accessors bitwise (as `tests/test_shapes.py` / `test_lmer_reml.py`); a control
per mechanism; all suites pass; pyflakes clean.
