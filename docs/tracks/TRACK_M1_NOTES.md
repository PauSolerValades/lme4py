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
