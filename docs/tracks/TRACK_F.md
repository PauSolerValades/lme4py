# Track F — more model shapes

Rules: `docs/tracks/COMMON.md` (read it first).

## Goal

Widen `lFormula`/`mkReTrms`/`mkLmerDevfun` beyond `y ~ x + (x|g)` by porting
lme4 2.0-6 / reformulas 0.4.4, one shape at a time, in this order. Each case is
an ML fit (`REML=False`; Track D does REML) on an lme4 dataset, exported to
`tests/data/<name>.csv` by R (round-trip checked):

1. `Reaction ~ Days + (1|Subject)` (sleepstudy) — random intercept only. Note:
   this makes `mkLmerDevfun`'s start-value branch for all-`(Intercept)` terms
   reachable (`v.rel`, R/modular.R) — port it.
2. `Yield ~ 1 + (1|Batch)` (Dyestuff) — intercept-only fixed part.
3. `diameter ~ 1 + (1|plate) + (1|sample)` (Penicillin) — crossed terms.
4. `strength ~ 1 + (1|batch/cask)` (Pastes) — nested `/` expansion.
5. `Reaction ~ Days + (Days||Subject)` (sleepstudy) — double bar.
6. A factor fixed effect with treatment contrasts (e.g. cake:
   `angle ~ recipe + temp + (1|replicate)`, `temp` numeric).

Factor level order (D9 B2): our order is code-point; R's comes from the dataset's
stored factor levels. If a dataset's R levels are not in code-point order, either
pick another case or implement explicit levels (D9 B2's planned "later" item),
whichever is smaller; record it as `DESIGN`.

## Files you own

- Formula/construction regions of `lme4python/modular.py` (parser, `mkReTrms`,
  `lFormula`, covariance helpers) and `mkLmerDevfun`'s start-value branch plus
  `mkTheta`/`mkPar` in `lme4python/driver.py`.
- `tests/test_shapes.py`; generator `tools/gen_fixture_shapes.R` (generalise
  Track C's tracing to any formula/dataset), fixture dirs
  `tests/fixtures/shapes/<case>/`, `tests/data/<dataset>.csv`;
  `docs/tracks/TRACK_F_NOTES.md`.

## Acceptance (per case, in order; stop at the first case you cannot make match)

1. lFormula arrays (`X`, `y`, `Zt`, `Lambdat`, `Lind`, `theta`, `lower`) equal R's exactly.
2. The devfun-call trace of `lmer(..., REML=False)` equals R's genuine `lmer()`
   trace bitwise; fit (fixef, theta, sigma, logLik) bitwise.
3. Shapes still unsupported raise `NotImplementedError` naming the feature;
   existing NotImplementedError tests updated only where a shape became supported.
4. A control per new mechanism (e.g. wrong level order, missing nested term).
5. All suites pass. In your notes: a table of cases with status.
