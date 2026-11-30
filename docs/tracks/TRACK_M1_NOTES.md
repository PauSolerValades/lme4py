# Track M1 notes — lme4 2.0-6 -> 2.1-0

Tests: `/tmp/lme4venv/bin/python -m pytest -q` (and `zig build test`), in `-Doptimize=debug|safe|fast`
Repro: `tools/regen_fixtures.sh` (all `tools/gen_*.R`; `R_LIBS=/home/psoler/.local/R-lme4-2.1-0` before step 4)

## Step 1 — oracle

Sources (CRAN): `lme4_2.1-0.tar.gz` md5 `673b4943af202f4ea2fec10aa92732eb`,
`Archive/lme4/lme4_2.0-6.tar.gz` md5 `cf60da58c196ac7f2ac8094b6a13b6ce`,
`RcppEigen_0.3.4.0.2.tar.gz` md5 `d636083ce19deae8f32883170314f2ea` (still the *current*
CRAN release, not in `Archive/`: `tools/vendor_eigen.sh`'s Archive URL now 404s).

Install (separate library, the 2.0-6 install untouched):

```bash
export PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH:/home/psoler/.local/miniconda3/bin
L=/home/psoler/.local/R-lme4-2.1-0; mkdir -p $L
R CMD INSTALL -l $L RcppEigen_0.3.4.0.2.tar.gz              # build-time only (LinkingTo)
PKG_CPPFLAGS=-DHAVE_WORKING_LOG1P R_LIBS=$L R CMD INSTALL -l $L lme4_2.1-0.tar.gz
R_LIBS=$L Rscript -e 'packageVersion("lme4")'               # [1] '2.1.0'
```

Dependencies are the main library's, unchanged: Matrix 1.7.5, reformulas 0.4.4, MASS 7.3.65,
minqa 1.2.8, nloptr 2.2.1, Rcpp 1.1.2, lattice 0.22.9, boot 1.3.32 (checked with
`packageVersion` under `R_LIBS=$L`). 2.1-0's DESCRIPTION has the same Depends/Imports/
LinkingTo as 2.0-6: no newer dependency needed.

Compiler and flags:
- ours: conda `x86_64-conda-linux-gnu-c++` **gcc 15.2.0** (conda-forge 15.2.0-7), R's Makeconf:
  `-std=gnu++17 ... -DNDEBUG -DEIGEN_DONT_VECTORIZE -fpic -fvisibility-inlines-hidden
  -fmessage-length=0 -march=nocona -mtune=haswell -ftree-vectorize -fPIC
  -fstack-protector-strong -fno-plt -O2 -ffunction-sections -pipe` (+ `-D_FORTIFY_SOURCE=2`);
  `PKG_CPPFLAGS=-DHAVE_WORKING_LOG1P` as conda-forge's `build.sh` (not used by lme4's sources).
- conda-forge's r-lme4 2.0-6 binary (`pkgs/r-lme4-2.0_6-r45h3697838_0/info/recipe`):
  **gcc 14.3.0** (`conda_build_config.yaml` c/cxx_compiler_version 14; `.so` comment
  `GCC: (conda-forge gcc 14.3.0-19)`), r-base 4.5.3, r-rcppeigen 0.3.4.0.2, the same Makeconf
  flags, `R CMD INSTALL --build .` with `PKG_CPPFLAGS=-DHAVE_WORKING_LOG1P`.

**Control (compiler):** lme4 **2.0-6** built from source the same way (gcc 15.2, a scratch
library) and every generator re-run at HEAD in a scratch copy of the repo: **all fixtures
byte-identical except `fixed/no_fixed/reml_REMLcrit.f8`** (1989.67969094 -> 1986.67969094):
that value is lme4's uninitialized `ldRX2` at p = 0 (DESIGN D26 E1, pitfall 87; the test
deliberately does not read it). So gcc 14.3 -> 15.2 moves no oracle bit we test, and every
fixture move in step 2 is lme4 2.0-6 -> 2.1-0.

## Step 2 — measure (before any porting)

Generators: `tools/gen_*.R` now check `packageVersion("lme4") == "2.1.0"` and write
"lme4 2.1-0" in their headers (commit "generators pin lme4 2.1.0"). Two generators stopped
under 2.1-0 and were adapted to the new behaviour (their old assertions were 2.0-6 facts):
- `gen_fixture_glmer.R`: `glFormula(..., weights = weights)` inside a function now fails
  (`invalid type (closure) for variable '(weights)'`): 2.1-0 removed lFormula/glFormula's copying
  of `weights`/`offset` into `environment(formula)` (NEWS 2.1-0, first item), so `weights` is
  found as `stats::weights`. The generator now passes the values with `do.call` (as its glmer
  calls already did); the arrays are the same R values.
- `gen_fixture_random.R`: asserted 2.0-6's error for the ar1 `setTheta` fallback with rho < 0
  ("missing value where TRUE/FALSE needed"); 2.1-0's `.rhoFallback` returns a value. Replaced
  by a fixture `random/covariance/fallback.txt` (7 ar1/cs cases incl. NA + warning).

Reproducible: a second full run of every generator left `git status` clean (0 bytes changed).
`tools/gen_fixture_lmer_sleepstudy.sh` (prints values) gives the YAML's values unchanged;
the YAML's `lme4_version` set to "2.1-0".

### Moved fixtures (`git diff --stat 6385a59 733b596 -- tests/fixtures`: 1535 files)

351 changed only in a `#` header line (version string). 1144 changed in content, 40 new:
- **LMM devcomp `dims` grew 13 -> 16** (`dispProfile`, `maxPhiIter`, `qEff`, NA for lmer):
  `data/*` (19 cases), `sleepstudy_reml{,/singular}`, `compare/{refit*,update*}` (15),
  `optimizers/*` (29), `nlminb/lmer_*` (12) — `devcomp_dims.i4` + facts/manifest. No LMM
  numeric value moved (fits, traces bitwise unchanged).
- **profile/confint (monotone Hermite splines, `profSplines`)**: `confint/sleep_ml`,
  `confint/sleep_reml`: `varianceProf` now succeeds (2.0-6: "spline must be monotone") -> 40 new
  `var_*.f8`; `confint/dyestuff2`: `log_*`/`var_*` splines and CIs; `matrix/ss_w_{ml,reml}`,
  `matrix/ss_w_naexcl_reml`: `profile.f8` (+ one condition message).
- **refit newresp length check**: `matrix/ss_naexcl_reml`, `matrix/ss_subna_naexcl_ml`:
  `error_refit` text is 2.1-0's new message.
- **covariance fallback** (`.rhoFallback`): `random/covariance` (`*_parback`, `*_Lambda` of
  cs/ar1 het nc4 fallback columns) + new `fallback.txt`.
- **every GLMM** (PIRLS refresh before Laplace/AGQ; Gamma dispersion profiling, `-2`
  in Laplace for free-dispersion families; AGQ via `Laplace()`; dims 16):
  `glmer_core/*` (320), `glmer_opt/*` (84), `glmer_post/*` (139), `glmer_nb/*` (155),
  `glmm_inference/*` (195), `helpers/models/{cbpp,gt}` (36), `plots/cbpp` (76).
- `fixed/no_fixed/reml_REMLcrit.f8`: uninitialized `ldRX2` (E1; not tested; also moved in
  the 2.0-6 compiler control).

### Gap list (pytest on the regenerated fixtures, before porting): 246 failed, 1961 passed

| test file | failing tests (cases) | cause (2.1-0 change) |
|---|---|---|
| test_data_handling, test_lmer_reml, test_compare_refit/update, test_optimizers, test_nlminb_lmer | fit_bitwise (19), reml (2), refit/update (15), lmer_equals_R (29+1), nlminbwrap (12) | devcomp dims 13 -> 16 |
| test_confint | sleep_ml/reml/dyestuff2: fit, wald, profile, splines, boot (27) | dims; profSplines (varianceProf) |
| test_matrix | 3 cells | refit error text; weighted profiles |
| test_random_terms | covariance_methods cs/ar1_het_nc4 | `.rhoFallback` |
| test_glmer_core | deviance_and_pirls_state (4) | C++ `profilePhi` refresh (updateXwts + updateDecomp) |
| test_glmer, test_glmer_post, test_glmer_nb, test_glmm_inference, test_helpers_models | 4+3x4, 30, 22, 54, 16 | GLMM: refresh, Gamma phi, AGQ, dims |
| test_plots, test_plots_render | 7 (cbpp) | GLMM fit moved |
