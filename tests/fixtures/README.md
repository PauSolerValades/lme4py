# Fixtures

Ground truth from R (lme4 2.0-6, R 4.5.3). Tests never need R; only the
generators do.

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

Genuine `glmer.nb()` fits (lme4 2.0-6, MASS 7.3-65): `grouseticks`,
`grouseticks_initCtrl` (`initCtrl = list(theta = 2)`), `epil`, `epil_nbcontrol`
(`nb.control = glmerControl(optimizer = "bobyqa")`). Each records every devfun
call (`trace_*`, with `trace_seg` = optwrap call number), the theta iterations
(`nb_theta`/`nb_dev` from refitNB, `est_theta`/`est_theta_SE`), the fit,
post-fit arrays, `summary.txt`/`print.txt`/`simulate.txt` and (grouseticks)
`verbose.txt`. `nmath/`: R's `digamma`/`trigamma` on 527 points and
`negative.binomial(theta)$family` names. Generator `tools/gen_fixture_glmer_nb.R`
(re-running is byte-identical).

## helpers/<section> (Track Z2)

User-facing lme4 2.0-6 helpers from genuine R calls (generator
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
