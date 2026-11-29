# Track Z2 — user-facing helpers of lme4 2.0-6

Rules: `docs/tracks/COMMON.md` (commit after every verified step).
Build `zig build`, pytest `/tmp/lme4venv/bin/python -m pytest -q`.
A parallel track (Z1, GLMM profile/bootMer) edits `__init__.py`/`inference.py`
too: keep your additions in their own blocks, do not reorder or reformat.

## Goal

Port these exported lme4 2.0-6 functions (NAMESPACE + R/ sources in
`/tmp/lme4-206`) for lmer *and* glmer fits, each equal to R (values bitwise,
names/order/types as R; DESIGN entry when an R type has no obvious Python form):

1. `lmList` (+ its `coef`, `fixef`, `summary`/`print`, `confint` if R has them
   for lmList) — per-group `lm`/`glm` fits; port only the `lm`/`glm` parts it needs.
2. `isNested`, `getData`, `fortify.merMod` (data + `.fitted`, `.resid`, ...),
   `as.data.frame(VarCorr(m))` (`grp`, `var1`, `var2`, `vcov`, `sdcor`, `order`
   argument), `rstandard` for merMod if R has it in 2.0-6.
3. Formula tools: `findbars`, `nobars`, `subbars`, `expandDoubleVerts`,
   `reOnly`, `factorize` — public functions on formula strings; reuse
   `rformula.py`, results printed the way R deparses them.
4. `glFormula` exposed (lFormula's GLMM sibling), `mkVarCorr`, `getL`,
   `GQN`/`GQdk` (GHrule exists), `Cv_to_Sv`/`Sv_to_Cv`/`Cv_to_Vv`/`Vv_to_Cv`,
   `vec2mlist`/`mlist2vec`/`vec2STlist`, `getReCovs`/`anyStructured` (2.0 API).
Skip (say so in notes): R object-version helpers (`isNewMerMod`,
`forceNewMerMod`), `lme4_testlevel`, `dummy` unless trivial, plots, `nlmer`.

## Fixtures (genuine R; generator under tools/; D8)

sleepstudy, cbpp, grouseticks, Penicillin (crossed), Pastes (nested): R's
values for every function above, including R's errors for misuse.

## Acceptance

1. Each function bitwise vs R on its fixtures; deparsed formulas byte-equal.
2. A control per mechanism; `zig build test`, full pytest, pyflakes + import check.
3. Notes with DESIGN / pitfalls / ROADMAP blocks (next free: D34, pitfall 118;
   Z1 may take numbers too: the integrator renumbers, just use them in order).
