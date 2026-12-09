# Fixtures

Ground truth from R (lme4 2.1-0, R 4.5.3; regenerated from 2.0-6 by Track M1, DESIGN
D38). Tests never need R; only the generators do: `tools/regen_fixtures.sh` runs them all
(re-running gives identical bytes).

- `lmer_sleepstudy_ml.yaml` — fitted scalars (fixef, sigma, logLik, theta),
  `%.17g`. Generator: `tools/gen_fixture_lmer_sleepstudy.sh` (prints values).
- `sleepstudy_ml/` — arrays (binary). Generator:
  `tools/gen_fixture_arrays_sleepstudy.R` (writes, then reads each file back and
  checks it is identical).

## Binary array format (DESIGN D8)

- One file per array, raw **little-endian**, no header:
  `name.f8` = float64 (IEEE double; never read as float32), `name.i4` = int32.
- `manifest.txt`: `#` comments, then one line per entry: `name dtype dim1 [dim2]`.
  Dense matrices are **column-major** (R order): numpy `reshape(shape, order="F")`.
- Sparse (R `dgCMatrix`): `name.x` (f8 values), `name.i` (i4 0-based row of each
  value), `name.p` (i4 column pointers, length ncol+1), and a line
  `name csc nrow ncol`. Stored entries are kept exactly, including explicit
  zeros (they decide the CHOLMOD ordering; DESIGN D4).
- Index conventions are R's: `Lind` is 1-based; `i`, `p`, `perm` are 0-based.

Readers: `tests/fixtures_io.py` (`read_fixture`) and `tests/c/fixture_io.h`
(`Fixture`). Both check file sizes against the manifest.

## sleepstudy_ml contents

Inputs (what the Python glue must reproduce, from `lFormula`): `X`, `y`, `Zt`,
`Lambdat` (values are placeholders; the core sets them from theta via `Lind`),
`Lind`, `theta0`, `lower`.

Construction state (`init_pp_*`, `init_resp_*`): every array R passes to
`merPredDCreate` / `lmer_Create`, as left by `mkLmerDevfun`, which ends with
one `devfun(theta0)` evaluation (lme4 2.0-6 `R/modular.R:704`; e.g. `init_pp_delb`
is already filled). Corrected after Track B found it; arrays the C++ code writes
are state, not R-code output (Track B notes, Finding 1). Note `init_pp_Lambdat` holds theta0 values (the C++ constructor's
`setTheta` writes into R's buffer), unlike lFormula's placeholder `Lambdat`.
`mkTheta_probe_in/out`: R's `mkTheta(par)` is the identity for this model.

Core state after R's `devfun(theta)`, for `theta_t0` (start) and `theta_hat`
(optimum): `deviance_*`, `ldL2_*`, `LamtUt_*`, `perm_*` (CHOLMOD fill-reducing
permutation; fixed at analysis, so equal for both).

## sleepstudy_ml_opt (Track C)

Every devfun call of a genuine R `lmer(..., REML = FALSE)` (traced with
`base::trace()`; the traced fit is identical to an untraced one), with a phase
code per call, plus `optinfo` and the nloptr options R used (`optinfo.txt`, text
facts). Subdirectory `singular/`: a model ending on a bound (covers
`restart_edge`). Generator: `tools/gen_fixture_opt_sleepstudy.R`; details in
`sleepstudy_ml_opt/README.md`.

## shapes/<case> (Track F) and branches/<case> (Track G)

`shapes/`: 6 model shapes (lFormula arrays + traced genuine `lmer()`), data in
`tests/data/<dataset>.csv` with R's column classes; generator
`tools/gen_fixture_shapes.R`. `branches/`: 13 genuine `lmer()` runs taking the
driver branches D10 lists, conditions recorded in order (`facts.txt`, newlines
escaped as `\n`); generator `tools/gen_fixture_branches.R`. Details in each README.

## data/<case> (Track K)

38 genuine `lmer()`/`lFormula()` calls with `subset`, `weights`, `na.action`,
`offset`, explicit factor levels and `lmerControl` check options; generator
`tools/gen_fixture_data.R`; details in `data/README.md`.

## glmer_nb/<case> (Track Y4)

Genuine `glmer.nb()` fits (lme4 2.1-0, MASS 7.3-65): `grouseticks`,
`grouseticks_initCtrl` (`initCtrl = list(theta = 2)`), `epil`, `epil_nbcontrol`
(`nb.control = glmerControl(optimizer = "bobyqa")`). Each records every devfun
call (`trace_*`, with `trace_seg` = optwrap call number), the theta iterations
(`nb_theta`/`nb_dev` from refitNB, `est_theta`/`est_theta_SE`), the fit,
post-fit arrays, `summary.txt`/`print.txt`/`simulate.txt` and (grouseticks)
`verbose.txt`. `nmath/`: R's `digamma`/`trigamma` on 527 points and
`negative.binomial(theta)$family` names. Generator `tools/gen_fixture_glmer_nb.R`
(re-running is byte-identical).

## helpers/<section> (Track Z2)

User-facing lme4 2.1-0 helpers from genuine R calls (generator
`tools/gen_fixture_helpers.R`; re-running is byte-identical). `vcconv/` (500 random
Cv/Sv/Vv conversions + safe_chol branches, mlist2vec, vec2mlist, vec2STlist),
`formulas/` (findbars/nobars/subbars/expandDoubleVerts/reOnly as `deparse1()` and
`deparse()` lines of 26 formulas), `data/<dataset>` (sleepstudy, cbpp, grouseticks,
Penicillin, Pastes, a mixed-type frame, `ss_w`: columns with R's classes in
`facts.txt`), `nested/` (isNested, factorize), `nmath_t/` (pt/dt/qt grid),
`GQdk/` (R's GQN entries and GQdk output), `models/<fit>` (getData, fortify.merMod,
as.data.frame(VarCorr), rstandard/rstudent, mkVarCorr, getL, getReCovs on 6 lmer/
glmer fits), `glFormula/<case>`, `lmList/<case>` (fits, coef/fixef/ranef/sigma,
summary, confint, printed text, warnings, R's errors).

## glmm_inference/<case> (Track Z1)

Genuine R `profile()` / `confint(method = "profile" | "boot")` / `bootMer()` /
`refit(m, simulate(m, seed = 7))` / `getME(m, "devfun")` on glmer fits: `cbpp_nAGQ1`,
`cbpp_nAGQ0` (R's profile error), `cbpp_weights` (proportion + weights), `grouseticks`
(poisson), `epil_nb` (glmer.nb), `sleep_gamma` (R's profile error for a scale family);
`rng_var`: R's `rpois` (mu >= 10) and `var()` on random input. Conditions
(`*_conditions`, `*_error`, `*_output`) in facts.txt. Profiles are generated after the
bootstraps: R's GLMM devfun2 writes into the fit's own Lambdat (Track Z1 notes).
Generator `tools/gen_fixture_glmm_inference.R` (re-running is byte-identical).

## plots/<case> (Track Z3)

lme4's lattice plot methods (and `lme4:::plot.allFit`, ggplot2) from genuine calls on
`sleepstudy` (lmer REML), `penicillin` (crossed) and `cbpp` (glmer binomial):
per plot key `k`, facts `k_xlab/_ylab/_main` (expressions as deparse), `k_condlevels`,
`k_strip` (strip.custom labels), `k_ylevels` (factor axis), `k_calls` (`panel:fn` of
every drawing call made when R printed the object, traced lattice primitives) with
their arguments `k_c<j>_<arg>` (arrays; text labels as facts), `k_p<i>_x/_y`
(panel.args), `k_xlim[<i>]` (lattice limits), `k_dlim<i>` (`current.panel.limits()$xlim`
at draw time). `strip/`: `lme4:::stripExpr` labels. Generator
`tools/gen_fixture_plots.R` (re-running is byte-identical).

## nlmer/<case> (Track N1)

Genuine lme4 2.1-0 `nlmer()` fits (generator `tools/gen_fixture_nlmer.R`; re-running is
byte-identical): `models/` (R 4.5.3's ten selfStart model functions on a 200-point grid:
arguments, value, gradient; formals/pnames/gradient column names in `facts.txt`); one
directory per fit (Orange, Theoph = lme4's tests/nlmer*.R, Loblolly, Puromycin, CO2,
Indometh, DNase, ChickWeight, a `deriv()` model, NA + subset): data columns (factors as
codes + `data_levels.txt` with the ordered flag), every devfun call (`trace_*`, phase
codes in the manifest), the construction state before the first call (`init_pp_*`,
`init_resp_*`, from `devFunOnly = TRUE`), the fit and its conditions (`facts.txt`);
`errors/` (R's messages in `errors.txt`; the devfun calls before an error for nAGQ = 2
and prior weights); `verbose/` (R's `verbose = 4` console text).

## nlmer_post/<case> (Track N2)

What R 2.1-0 gives after an `nlmer()` fit, from genuine calls (generator
`tools/gen_fixture_nlmer_post.R`; re-running is byte-identical). One directory per N1 fit
(same calls, the Python test reads the data from `nlmer/<case>`): summary object
(`coefficients`, `summary_vcov`, the correlation's `@x` slot, ...) and `summary.txt` /
`print.txt` / `VarCorr.txt` (capture.output), vcov (default and `use.hessian = FALSE`),
counts/logLik/AIC/BIC, VarCorr, residual types, fitted, predict, ranef + postVar, coef,
Wald confint, every `getME` name (array, class or R's error in `facts.txt`), Z2 helpers.
`warnings.txt`: `<call key><TAB><message>` per R warning, in order; `errors.txt`: R's
error messages. `anova/` (two anovas + `anova(m)`'s error), `update/` (an update() fit),
`errors/` (R's errors for what 2.1-0 cannot do, the warnings before them, and
`predict(newdata, re.form = NA)`). Plot data of an nlmer fit: `plots/nlmer_orange`.

## plots/{splom_*,lmlist_*,audit_*,seq_int} and p1/ (Track P1)

Added to `tools/gen_fixture_plots.R` (re-running is byte-identical; the older plots/
fixtures did not move): `splom_<profile>/` (splom.thpr: per drawing call `k_calls` =
"<i>,<j>:<fn>" for lattice's pairs cell, its arguments and the cell's
`current.panel.limits()` as `k_c<n>_xlim/_ylim`; `k_z<i>` the data splom receives;
conditions/errors), `splom_ranef3/` (plot(ranef)/plot(coef) with 3 terms), `lmlist_<case>/`
(plot.lmList4, plot.lmList4.confint; `k_error` for R's errors), `audit_<item>/` (Track Z3's
"not run vs R" items, lattice's `panel.error` recorded as an `error` call), `seq_int/`
(R's `seq.int(from, to, length.out)` on random input). The recorder now also turns
`llines(<xyVector | matrix>)` into its x/y as llines.default does.
`p1/` (generator `tools/gen_fixture_p1.R`): `predict/<fit>` (GLMM predict(newdata) with
non-default links, Gamma/gaussian families and eta beyond the link clamps; data and newdata
columns as `data_*`/`nd_*`, factors as 0-based codes + levels), `errors/` (R's errors and
the closure-link fits of ESCALATION_P1).
