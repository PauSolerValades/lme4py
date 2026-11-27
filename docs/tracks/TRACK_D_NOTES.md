# Track D notes — REML

> Integrated into DESIGN D9 B5/D6/D10 (REML status), pitfalls 4, 23-25 after merge. Kept as the track's original record;
> the DESIGN entries are authoritative.

Brief: `docs/tracks/TRACK_D.md`. Upstream read: lme4 **2.0-6** tarball
(`/tmp/trackD_src/lme4`). No C change was needed: the core already had
`lmer_setREML`, `ldRX2` and `Laplace`'s REML branch.

## Result

`lme4python.lmer("Reaction ~ Days + (Days|Subject)", data)` (R's default
`REML=True`) follows R's REML path: **66 devfun calls, the same as R's genuine
REML `lmer()`, every phase, theta and REML criterion bitwise equal** (init 1,
nloptr probes 2, BOBYQA 43, derivatives 19, reset 1). `optinfo` (feval 43,
`NLOPT_XTOL_REACHED`, gradient, Hessian) bitwise. Fit at **0 ulps**: fixef,
theta, sigma (`sigmaREML`), `REMLcrit`, `logLik` (`-REMLcrit/2`), **`ldRX2`
(first check of `ldRX2` vs R)**, the whole `devcomp$cmp` and `devcomp$dims`.
Track C's singular data under REML: 59 calls (BOBYQA 52, `restart_edge` 3, no
derivatives), same checks, all bitwise.

## Where REML changes R's lmer path (lme4 2.0-6)

| place | what REML does | ported in |
|---|---|---|
| `lFormula` (modular.R:523) | stores `REML` | already (`LFormula.REML`) |
| `mkLmerDevfun` (modular.R:664) | `REMLpass <- if(REML) p else 0L` -> `mkRespMod(fr, REML = REMLpass)`: the integer is **p** (rank of X), not a flag | `modular.mkLmerConstruction` |
| `lmerResp$initializePtr` | `lmer_setREML(ptr, REML)` | already (`_capi.lmerRespPtr.initializePtr`) |
| C++ `lmerResp::Laplace` | `ldL2 - ldW + ldRX2 + nmp*(1 + lnum - log(nmp))`, `nmp = n - REML` | C core (unchanged) |
| `optimizeLmer`, `optwrap`, `checkConv`, `check.boundary` | **nothing** (they only see the criterion) | — |
| `mkMerMod` (utilities.R:479) | `dims["REML"] = resp$REML`; `cmp["REML"] = opt$fval`, `cmp["dev"] = NA`; `sigmaREML = sqrt(sigmaML*(n/nmp))` (with `sigmaML = pwrss/n`) | `driver.mkMerMod` |
| `sigma.merMod` (methods.R:236) | `cmp[["sigmaREML"]]` if `dims[["REML"]]` | `LmerMod.sigma` |
| `logLik.merMod` (lmer.R:1068) | `-devCrit(m, REML = isREML(m))/2` = `-REMLcrit/2` | `LmerMod.logLik` |
| `deviance.merMod` (lmer.R:697) | REML fit: **warning** "deviance() is deprecated for REML fits; ..." and returns `devCrit(m, REML=TRUE)` = REML criterion; `deviance(m, REML=FALSE)` = ML deviance at the REML estimates | `LmerMod.deviance` (property), `devCrit` |
| `REMLcrit` / `devCrit` (lmer.R:745/760) | REML fit: `cmp["REML"]`; ML fit: recomputes REML from `ldL2, ldRX2, pwrss` (and the reverse) | `driver.REMLcrit`, `driver.devCrit` |
| `isREML` | `as.logical(dims[["REML"]])` | `LmerMod.REML` |

What R returns for each thing `LmerMod` exposes, REML fit (sleepstudy; all
checked bitwise against R in `tests/test_lmer_reml.py`):

- `fixef`, `theta`: the REML estimates.
- `sigma`: `sigmaREML` = 25.59179572167535 (ML would be `sigmaML` = 25.449...).
- `logLik`: `-REMLcrit/2` = -871.814135979976 (R's `logLik(m)` for a REML fit is
  the REML log-likelihood). R's `attr(, "df")` = 6 is in the fixture
  (`logLik_df`) but `LmerMod.logLik` is a plain float (C1), so it is not checked.
- `deviance`: R warns and returns the REML criterion 1743.628271959952; ours too
  (property, same warning text, checked). `devCrit(m, REML=False)` =
  `deviance(m, REML=FALSE)` = 1751.9858664319975; `-devCrit(m, False)/2` =
  `logLik(m, REML=FALSE)`.
- `devcomp`: `cmp` (`dev` and `drsum` NA, `REML` = criterion) and `dims`
  (`REML` = 2).
- `optinfo`: as for ML; `REML`: True.
- ML fit of the same model: `REMLcrit(m)` = 1743.6740... and `logLik(m,
  REML=TRUE)` (devCrit's ML->REML branch), `deviance` without warning, and the
  ML `devcomp$cmp` (incl. `ldRX2`) — bitwise.

## Evidence

- Fixture `tests/fixtures/sleepstudy_reml/` (+ `singular/`), generator
  `tools/gen_fixture_reml.R`. It evaluates every top-level expression of Track
  C's `tools/gen_fixture_opt_sleepstudy.R` except its `run(...)` calls, so the
  trace points, phase codes and singular data are Track C's, not a copy. The
  traced fit is `identical()` to an untraced one (fixef, theta, optinfo,
  devcomp). Re-run: md5sum of all 51 files identical. The singular `y.f8` is
  byte-identical to Track C's.
- `tests/test_lmer_reml.py` (13 tests): trace bitwise; optinfo; fit + devcomp
  bitwise; accessors (deviance value+warning, devCrit both ways); ML fit's
  REML criteria; construction `resp.REML == [2]` int32 (R: `2 integer`).
- Controls:
  - `test_control_wrong_REML_to_core_breaks_trace`: the core given `REML=0` or
    `REML=1` instead of p = 2 differs from R at **call #0**. With `REML=0` the
    whole trace equals R's ML trace (`sleepstudy_ml_opt`) bitwise: the flag alone
    selects the path.
  - Mutations run by hand (then reverted), `pytest tests/test_lmer_reml.py`:
    `sigmaREML = sqrt(pwrss/nmp)` (algebraically equal) -> 1 failed (singular
    case: R's `(pwrss/n)*(n/nmp)` order decides the last bit); ML->REML or
    REML->ML devCrit value times (1+2^-52) -> 2 failed each; no deviance
    warning -> 2 failed.

## DESIGN decisions (this track)

- **TD1 `deviance` on a REML fit.** Options: (a) plain field holding R's value
  (REML criterion), no warning; (b) field holding the ML deviance; (c) property
  that does what `deviance.merMod` does: warn, return the REML criterion.
  **Chosen (c)**, closest to R and in line with C3 (no silent trap). Cost: the
  `deviance` dataclass field became a property computed from `devcomp`
  (`LmerMod(...)` no longer takes `deviance=`; nothing else constructed it).
  `deviance(m, REML=)` and `logLik(m, REML=)` are not methods (would break
  `m.logLik` as a float, C1); use `devCrit(m, REML)` and `-devCrit(m, REML)/2`.
- **TD2 `devcomp`.** R's `m@devcomp` = `Devcomp(cmp: dict, dims: dict)`, R's
  names and order (named numeric vectors -> dict, like `fixef`, C1); R `NA` ->
  `math.nan` (pitfall 6; R's NA payload is not kept). `cmp` omits `tolPwrss`
  and `dims` omits `nAGQ`/`compDev`, as R's `c()` drops them (NULL for lmer).
- **TD3 `devCrit`, `REMLcrit` exported** as functions (R: `REMLcrit` exported,
  `devCrit` internal). devCrit is exported because it is the only way to get
  `deviance(m, REML=FALSE)` without a method.
- **TD4 ldW shortcut.** `devCrit`'s `ldW = sum(log(weights(m, "prior")))` is 0.0
  (prior weights are always 1: `mkRespMod` has no weights). `-0 + ldL2` is
  exactly `ldL2`, so no bit changes. Revisit when weights are ported (R's
  `sum` accumulates in long double).

## Changes to existing tests (logged as COMMON requires)

- `tests/test_lmer_sleepstudy.py::test_REML_default_not_ported` ->
  `test_REML_default_is_REML` (allowed by the brief).
- `tests/test_glue_sleepstudy.py::test_unsupported_inputs_raise`: removed the
  two lines asserting `mkLmerConstruction(lFormula(FORMULA, data))` raises
  `NotImplementedError("REML")`. Not named in the brief, but the brief makes
  `mkLmerConstruction`'s REML (D9 B5) mine, and porting it makes that assertion
  false. The positive check is `test_construction_REML_is_p`.

## Not verified

- `logLik` df attribute (not exposed).
- REML with prior weights (not supported), with rank-deficient X (R would pass
  the reduced p), or with `p = 0` (R's REML double duty makes REML impossible
  with no fixed effects: `REMLpass = 0` silently fits ML — mirrored, not run).
- `devCrit` stop for non-LMMs (unreachable: lmer only).
- REML fits that reach `check_boundary`, an actual restart, etc. (Track G's
  branches, REML side).

## Proposed doc changes

- DESIGN D9 B5: "REML: `mkLmerConstruction` passes `REML = p` (R's
  `REMLpass`), Track D."
- DESIGN D10: REML ported (remove "REML raises NotImplementedError"); add
  TD1-TD4; status line "REML: 66 calls bitwise (sleepstudy), 59 (singular);
  ldRX2 0 ulps".
- D6 status: `ldRX2` now checked against R (0 ulps, at the REML and ML optima,
  via `devcomp$cmp`).
- AGENTS.md "Current slice": REML (default) also passes; pitfall 4 "current
  slice uses ML" is out of date.
- `tests/fixtures/README.md`: add a `sleepstudy_reml` section pointing to its
  README.

## New translation pitfalls

- **23. A flag can be a count.** lme4 passes `REML = p` (ncol(X)), not
  `TRUE`/1, to the response; the C++ uses it as `n - REML`. Passing 1 gives
  a wrong criterion from the first call (control test). Check: read how the
  callee *uses* a "logical" argument.
- **24. Algebraically equal is not bitwise equal.** `sqrt((pwrss/n)*(n/nmp))`
  (R) vs `sqrt(pwrss/nmp)` differ in the last bit on the singular case. Port
  the expression as written.
- **25. An accessor may answer a different question by fit type.**
  `deviance()` on a REML fit returns the REML criterion (with a deprecation
  warning), not a deviance; `logLik()` returns the REML log-likelihood.
