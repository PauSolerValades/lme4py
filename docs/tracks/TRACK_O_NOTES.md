Tests: `/tmp/lme4venv/bin/python -m pytest -q tests/test_confint.py` (80 tests, ~18 s)

> Integrated into DESIGN, pitfalls and ROADMAP after merge;
> DESIGN entries are authoritative.
Repro: `PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_confint.R` (~2 min; identical bytes on re-run, checked with md5sum 4 times)

# Track O notes — WP-CI: confidence intervals

## Results (all bitwise, 0 ulps, vs genuine R; fixtures `tests/fixtures/confint/`)

Six model cases: sleepstudy `(Days|Subject)` ML and REML, Dyestuff `(1|Batch)`,
Penicillin crossed `(1|plate) + (1|sample)`, Dyestuff2 (singular: `.sig01 = 0`),
`diag(Days|Subject)` ML.

1. **Wald** — `confint(m, method="Wald")`: 5 variants per case (default, level 0.9,
   `parm="beta_"`, `parm="theta_"`, names + level 0.99): values (NA rows for the
   variance parameters), row names `.sig01.. .sigma (Intercept) ..`, column names
   from R's `format.perc` (`"2.5 %"`, `"0.5 %"`, `"5 %"`).
   Control: level one ulp off changes the bits.
2. **profile** — `profile(m)` (`lme4python/profiling.py`): the whole table (every
   row: `.zeta`, sd/cor/sigma, fixed effects; `.par`), forward and backward splines
   (knots + polynomial coefficients), `lower`/`upper`; `confint(<profile>)` at 95 and
   90 %; `confint(m)` (default method) and `confint(m, parm=, level=)` (re-profiles
   with `which=`); `varianceProf` / `logProf` (tables, splines, CIs, and R's own
   error "spline must be monotone" for `(Days|Subject)`). The profile tables matched
   on the first run for 4 of 6 cases; the 2x2 `us` cases needed semichol's eigen
   branch (see Findings). Controls: delta one ulp off moves the table; keeping
   sd-scale splines in varianceProf changes the CIs.
   Building blocks, each vs R on random input:
   - `qgamma.py`: R's `qchisq` (nmath qgamma/qchisq_appr/dgamma; profile's cutoff
     `sqrt(qchisq(0.99, nptot))` sets every step size) — 3014 values, every branch.
     Control: CPython's `math.lgamma` changes bits.
   - `splines.py`: `interpSpline` (splineDesign/spline_basis + LAPACK dgesv),
     `polySpline`, `backSpline` (both end adjustments, reversed knots), `predict`
     (NA / linear extrapolation outside the knots) — 40 random data sets.
     Control: solving by an explicit inverse fails all 40.
   - `rlapack.py`: R's `solve` (dgesv + dgecon check), `chol` (dpotrf),
     `eigen(symmetric=TRUE)` (dsyevr), through the OpenBLAS the core links (R's
     `La_library()` is the same file).
   - `semichol` on 16 matrices (PD; 2x2 with r = +/-1; 3x3 of rank 1 and 2), incl.
     R's signed zeros. Control: numpy's QR fails.
3. **bootMer** — `bootMer(m, FUN, nsim=40, seed=101)` (`lme4python/bootmer.py`):
   t0, all 40 x k replicates, `.Random.seed` after, and the factory's message /
   warning / error tables (e.g. 27 "boundary (singular) fit" messages for Dyestuff2);
   `confint(<bootMer>)` perc / norm / basic at 95 and 90 % incl. boot's "extreme
   order statistics" warning; `confint(m, method="boot", nsim=40, seed=202)` incl.
   its messages (print.bootWarnings text, e.g. a "Model failed to converge"
   warning from one refit) — all 6 cases. Controls: another seed; numpy percentile.

`make test` PASS; full pytest 1097 passed (before the diag case; with it all
`test_confint.py` 80 pass); pyflakes: no undefined names, my modules clean; all
modules import.

## Findings

- **lme4 quirk, ported:** in profile's variance-parameter rows the fixed-effect
  columns are `pp$beta(1)` of devfun2's *outer* `pp` copy, never updated by the
  deviance calls (each makes its own fresh copy). So they are constant = the ML
  fixef in every variance-parameter row (R output shows it, e.g. 1527.5 for Dyestuff).
- **profile rows depend on bit-exact pieces you would not suspect:** delta =
  `sqrt(qchisq(0.99, nptot))/8` is the step of every profile point, so qchisq must
  be exact (ported nmath qgamma); `unique()` on the rbind of both directions
  compares rows pasted at 15 significant digits (ported as such).
- **semichol's fallback is reached in ordinary profiles:** for `(Days|Subject)`,
  BOBYQA evaluates the correlation at its bound +/-1 (153 calls in sleep_ml), where
  `chol` fails and lme4 uses `eigen` (LAPACK dsyevr) + LINPACK `qr` (dqrdc2,
  Track I's port). Without it the profile cannot run.
- **varianceProf fails in R for 2x2 `us` terms** (lme4 2.0-6): `.sig03` is a
  correlation (2.0-6 orders profile parameters sd1, sd2, cor) and its square is not
  monotone, so backSpline stops. Ported as is (ValueError with R's message).
- **R's profile/devfun2 are pure functions of their input** (fresh `pp$copy()` per
  call, resp state fully overwritten by `lmer_dev`, pp1's u0/beta0 never installed),
  so each optimization is independent; useful for localising mismatches.
- R's `.Call` `lm_setOffset` writes the mapped offset buffer (Eigen `=` into a
  Map), so writing our numpy offset buffer is the same operation; no C API change.
- `fixed-effect profile with p = 1`: `Xdrop` has 0 columns (p = 0 core, cf. E1);
  ML criterion does not read `ldRX2`, so it is safe and matches R (Dyestuff).
- A numpy RuntimeWarning (0/0 in getVC for a singular refit) leaked into bootMer's
  factory capture where R is silent; silenced at the source (getVC).

## DESIGN decisions taken (O*)

- **O1** `confint` returns `ConfInt(values: ndarray k x 2, rownames, colnames)` (R's
  numeric matrix with dimnames; D1 ndarray + names, like H4's CharMatrix). No print
  method yet. Options: ndarray only (loses names), dict of pairs, dataclass (chosen).
- **O2** `parm` / `which` accept names, `"theta_"`, `"beta_"` (lists of them); integer
  positions raise TypeError (R's are 1-based) — the same safe choice as E2.
- **O3** `profile()` returns `Profile(columns: dict name -> ndarray (R's column order,
  .zeta first), par: list[str] (the .par column as strings, not a factor: R's level
  order is locale collation), forward/backward: dict name -> splines.PolySpline or
  the exception R stores as an error object, lower, upper)`.
- **O4** `bootMer(x, FUN, nsim, seed, use_u, re_form)` → `BootMer(t0, t, R, names,
  seed, mle, statistic, bootFail, boot_fail_msgs, boot_all_msgs)`; FUN returns a dict
  (R named vector) or a 1-d array. Message tables are dicts message -> count.
  `confint_bootMer(b, parm, level, type)` = R's `confint(<bootMer>)`.
- **O5** confint's messages ("Computing profile/bootstrap confidence intervals ...",
  bootWarnings) go to the `lme4python` logger (C4); `quiet=True` as R.
- **O6** module names `profiling.py` / `bootmer.py` (pitfall 22: `profile`/`bootMer`
  are exported functions).
- **O7** shortcuts (NotImplementedError naming the gap): `prof_scale="varcov"`,
  `boot_scale="vcov"`, `signames=False`, cs/ar1 terms in profile/boot bootFun, prior
  weights in fixed-effect profiles (R calls `lm_setWeights`; would need that C entry),
  `verbose`, parallel, semiparametric bootstrap, bootMer of fits with omitted NA rows,
  `print.bootWarnings(verbose=TRUE)`.
- **O8** a refit raising `NotImplementedError` inside bootMer propagates (R's factory
  would turn any error into NA; a port gap must not look like a failed replicate).

## Not verified

- `diag()` verified (diag_ml); `cs()`/`ar1()` not supported in profile/boot.
- confint.thpr's fallback when a backSpline failed (`approxfun`, "bad spline fit")
  is ported (R's approx1 formula) but never ran: no case has a failed backSpline.
- profile warnings/errors: "NAs detected in profiling", "slightly lower deviances",
  "profiling detected new, lower deviance", minstep warnings, basecheck failure —
  ported, never triggered.
- `unique()` uses `%.15g` strings for R's `as.character` (equality only); a row
  pair equal at 15 digits but not in bits never occurred.
- bootMer message tables with 2+ distinct messages are sorted in code-point order
  (R: locale collation); boot.ci's `const()` with NA replicates.
- `_tcrossprod` (Track E) chain order is verified only for nc <= 2 (getVC uses it).

## Shared-structure changes

None. Read-only use of `driver.optwrap`, `compare.refit/refitML`,
`prediction.simulate`, `inference.summary/vcov`, `accessors._tcrossprod`,
`modular.merPredD/_csc_matmul/mkMkTheta`, `linpack.dqrdc2`, `pchisq` internals,
`rrng`. Only `lme4python/__init__.py` gained exports (Track O block at the end).

## Proposed doc changes

- `tests/fixtures/README.md`: add "confint/<case> (Track O)" pointing to
  `tests/fixtures/confint/README.md`.
- ROADMAP WP-CI: ✅ items 1–3.

## DESIGN entry

```
## D2x — `DESIGN` Confidence intervals (Track O, WP-CI) `DECIDED`

`lme4python/confint.py` (confint, Wald, confint.thpr), `profiling.py` (profile.merMod,
devfun2, getVC/setVC/semichol, getProfPar/convParToProfPar, varianceProf, logProf),
`bootmer.py` (bootMer + error factory, boot 1.3-32 boot.ci perc/norm/basic,
confint.bootMer), `splines.py` (R's splines: interpSpline, backSpline, predict),
`qgamma.py` (nmath qchisq), `rlapack.py` (R's solve/chol/eigen via OpenBLAS LAPACK).
Bitwise vs genuine R on 6 fits (sleepstudy ML/REML, Dyestuff, Penicillin crossed,
Dyestuff2 singular, diag()): Wald, the whole profile table and splines, profile CIs,
varianceProf/logProf, 40 bootstrap replicates + seed + message tables, boot CIs
(tests/test_confint.py, fixtures confint/).
- **O1** `ConfInt(values, rownames, colnames)` (R matrix with dimnames).
- **O2** parm/which: names, "theta_", "beta_"; integers raise (as E2).
- **O3** `Profile(columns, par, forward, backward, lower, upper)`; `.par` as strings.
- **O4** `BootMer(t0, t, R, names, seed, mle, statistic, bootFail, boot_fail_msgs,
  boot_all_msgs)`; FUN returns dict or 1-d array.
- **O5** confint messages via the lme4python logger (C4). **O6** modules
  profiling.py/bootmer.py (pitfall 22).
- **O7** not implemented: varcov scales, signames=FALSE, cs/ar1 in profile/boot,
  prior weights in fixed-effect profiles (needs lm_setWeights), parallel, verbose,
  semiparametric bootstrap. **O8** NotImplementedError inside bootMer propagates.
```

## Pitfalls

```
## 69. A profile's step size is a quantile

profile() steps by sqrt(qchisq(1 - alphamax, nptot))/8; every profile point
depends on qchisq's last bit. Port nmath's qgamma, not an approximation.

## 70. unique() on a numeric matrix compares 15-digit strings

duplicated.matrix pastes rows with as.character (15 significant digits); rows
equal to 15 digits are duplicates even if their bits differ.

## 71. A fallback branch can be on the main path

lme4's semichol (chol, else eigen + LINPACK qr) looks like an edge case, but
BOBYQA evaluates correlations at their bound +/-1, so every (x|g) profile uses it.
**Check:** count how often a "rare" branch runs on a real fit before skipping it.

## 72. A field read in a closure may be a stale copy

profile's variance rows report `pp$beta(1)` of devfun2's outer pp copy, never
updated (each deviance call copies pp afresh): the fixed effects are constant
there. Port which object is read, not what it should be.

## 73. Warnings your numerics raise are not R's

numpy warns on 0/0 where R returns NaN silently; code that records warnings
(bootMer's factory) then reports a warning R never gave. Silence at the source.
```

## ROADMAP status

WP-CI ✅ items 1–3 (Track O): Wald, profile (+ varianceProf/logProf) and
confint(method="profile"), bootMer + confint(method="boot") — bitwise vs R on 6
fits. Not done: varcov/vcov scales, signames=FALSE, cs/ar1 in profile/boot,
weights in fixed-effect profiles, parallel, plots (xyplot/splom/densityplot).
