# sleepstudy_reml — R's default REML lmer(), traced (Track D)

Generator: `tools/gen_fixture_reml.R` (lme4 2.0-6, nloptr 2.2.1 / NLopt 2.11.0,
R 4.5.3). It reuses Track C's tracing (`tools/gen_fixture_opt_sleepstudy.R`:
every top-level expression except its `run(...)` calls), so trace points and
phase codes are those of `../sleepstudy_ml_opt/README.md`. `lmer(Reaction ~ Days
+ (Days|Subject), sleepstudy)` with R's default `REML = TRUE`; the traced fit's
fixef, theta, `optinfo` and `devcomp` are `identical()` to an untraced fit.
Re-running gives identical bytes (checked with md5sum).

Arrays (format D8, names in `manifest.txt`):

- `trace_theta`, `trace_deviance`, `trace_phase`: every devfun call (66; feval 43);
  the deviance is the REML criterion.
- `optinfo_*`: `m@optinfo` fields, as in `sleepstudy_ml_opt`.
- `fixef`, `theta`, `sigma` (= `sigmaREML`), `REMLcrit`, `logLik` (`logLik(m)` =
  `-REMLcrit/2` for a REML fit), `logLik_df` (6), `deviance` (`deviance(m)`:
  warns, returns the REML criterion), `deviance_REML_FALSE`, `logLik_REML_FALSE`,
  `ldRX2`.
- `devcomp_cmp` (f8, names in the manifest comment; `NA` stored with R's
  `NA_real_` bits), `devcomp_dims` (i4).
- `ML_*`: the same model with `REML = FALSE`: `REMLcrit()`, `logLik(REML = TRUE)`,
  `deviance()`, `devcomp$cmp` (devCrit's ML -> REML branch).

`optinfo.txt` (`key<TAB>value`): optimizer message, lme4 convergence messages,
`isREML`, `resp$REML` (value and class: `2 integer` = `p`), and the text of the
warning `deviance()` gives on a REML fit.

## `singular/`

Track C's singular data (`y.f8`, byte-identical to `../sleepstudy_ml_opt/singular/y.f8`),
`lmer(y ~ Days + (Days|Subject))` by REML: theta[3] ends at 0, `restart_edge`
runs (3 calls), `deriv12` skipped; 59 calls, feval 52.
