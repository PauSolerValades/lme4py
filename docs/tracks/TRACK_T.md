# Track T — combination matrix: post-fit functions x fit options

Rules: `docs/tracks/COMMON.md` (read it first: Escalation, Shared structures,
import check). Context: DESIGN D10–D23, `docs/ROADMAP.md`.

## Why

Each feature was built and verified by one track, mostly on plain fits. Their
combinations are largely untested. Example found at merge: `confint(m)` on a
weighted fit raises `NotImplementedError("refitML() of a fit with prior weights")`
(refitML predates Track K's weights; profile() needs it). R handles it.

## Goal

1. Build a matrix in R (generator `tools/gen_fixture_matrix.R`): fit
   configurations — prior weights, `offset=`, `subset`, `na.action = na.exclude`,
   REML and ML, optimizers (`bobyqa`, `Nelder_Mead`, `nlminbwrap`), a `diag()`/`cs()`
   covariance structure, factor fixed effects, a crossed and a nested model —
   crossed with post-fit functions: `summary`/print text, `vcov`, `confint`
   (Wald, profile, boot with a seed), `anova` (2 models), `update`, `refit`,
   `refitML`, `predict` (with/without newdata), `simulate` (seed), `ranef(condVar)`,
   `influence`, `allFit`. Record R's results (or R's error) per cell. Keep it to
   cells users plausibly hit (not the full product); document the selection.
2. Run ours on every cell; a cell passes if bitwise/byte-exact equal to R, or if
   R errors and we raise the same message.
3. Fix every failing cell where R works, most common first (start with refitML
   + weights). Fixes are ports of R's behaviour; keep diffs minimal and local;
   list every changed function under Shared-structure changes.
4. Cells you cannot fix: precise reason in notes (or ESCALATE per COMMON).

## Ownership

Bug fixes anywhere in `lme4python/` (minimal, logged; not `src/`, `vendor/`);
tests `tests/test_matrix*.py`; generator `tools/gen_fixture_matrix.R`; fixtures
`tests/fixtures/matrix/<cell>/`; notes `docs/tracks/TRACK_T_NOTES.md` incl. the
final matrix (cell -> pass/fixed/open). No other track runs in parallel.
Keep the default pytest run under ~90 s (mark slow cells `@pytest.mark.slow` and
register the marker if needed; document how to run them).

## Acceptance

Matrix table in notes; every fixed cell has a test that failed before the fix
(show it); `make test`, pytest, pyflakes + import check clean.
