# Track N2 — nlmer post-fit surface, bitwise / byte-exact vs R lme4 2.1-0

Rules: `docs/tracks/COMMON.md` (commit after every verified step; one step at a time).
Context 128K: grep/sed ranges, short outputs, never `cat` big files.
Build `zig build` (debug/safe/fast must all be bitwise, AGENTS.md), pytest
`/tmp/lme4venv/bin/python -m pytest -q`. Read DESIGN D39 and D40 first.
Upstream: lme4 2.1-0 at `/home/psoler/.local/src/lme4-2.1-0`. R oracle: main conda
R (generators keep `stopifnot(packageVersion("lme4") == "2.1.0")`).

## State you build on (merged)

`lme4python.nlmer()` fits bitwise vs R (Track N1, D40; `lme4python/nlmm.py`,
fixtures `tests/fixtures/nlmer/`, C API v11). lmer/glmer post-fit functions exist
(summary/print, accessors, vcov, confint, anova, getME, plots `*_data`).

## Goal — what R 2.1-0 supports after an nlmer fit (measured 2026-11-30)

Works in R, so must equal R: `summary(m)`/`print(m)` text byte-exact
(`Nonlinear mixed model fit by maximum likelihood ['nlmerMod']`, ...), the
summary object; `ranef` (+ condVar), `VarCorr`, `fitted`, `residuals` (types R
allows), `predict(m)` without newdata, `vcov` (finite-difference Hessian, with
R's fallback warning text when not positive definite), `confint(method="Wald")`,
`anova(m1, m2)` between nlmer fits, `logLik`/`AIC`/`BIC`/`deviance`/`nobs`/
`ngrps`/`df.residual`, `getME` names, `isNLMM`/`isGLMM`/`isLMM`.
Also check, in R, the plot `*_data` functions (D34/D36) and the Z2 helpers on an
nlmer fit: port what works in R, reproduce R's error for what does not.

Broken in R 2.1-0 (D39): `nAGQ > 1`, `predict(newdata=)`, `simulate`, `profile` /
`confint(method="profile")`, `bootMer` — raise an error carrying R's message
(check the current text in R; do not guess it).

## Fixtures (genuine R 2.1-0; generator under tools/; D8)

Reuse N1's fits (Orange `Asym | Tree` and `Asym + xmid | Tree`, Theoph, Puromycin,
a custom `deriv()` model): `capture.output(summary(m))`, `print(m)`, every accessor,
vcov (incl. a fallback-warning case), Wald confint, an anova, and R's errors.
Re-running the generator must give identical bytes.

## Acceptance

1. Text byte-exact, values bitwise (names/order included), R's errors/warnings.
2. A control per mechanism; `zig build test` + full pytest bitwise in debug, safe
   and fast; pyflakes + import check.
3. Notes with DESIGN / pitfalls / ROADMAP blocks (next free: D41, pitfall 150).
