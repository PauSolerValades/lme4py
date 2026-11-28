# Track W — replace the Makefile with build.zig (Zig 0.17.1)

Rules: `docs/tracks/COMMON.md` (Escalation, Shared structures, import check).
You may change the build (owner-approved for this track): `build.zig`,
`build.zig.zon`, `Makefile` (delete at the end), `lme4python/_capi.py` (library
lookup only), `.gitignore`. Do NOT change any C/C++/Python numerics or tests' logic.

**Context budget:** your model has a 128K context. Never `cat` large files; use
`grep -n`, `sed -n 'a,bp'`, `wc -l`, `head`. `vendor/` is huge: list, don't read.

## Goal

`zig build` (Zig **0.17.1**: `build.zig.zon` with `.minimum_zig_version = "0.17.1"`;
`zig` here is anyzig, which picks the version from that file) replaces every
Makefile target with the **same sources, flags and outputs**:

- `libsuitesparse.a`: the vendored SuiteSparse objects exactly as the Makefile
  lists them (`src/cholmod_sources.txt` + AMD/COLAMD/CAMD/CCOLAMD/config +
  `src/compat/lme4_rmath_support.c`), C flags `-O2 -fPIC -std=c11 -DNDEBUG -DNPRINT
  -DNTIMER`, include dirs as `CHOLMOD_INC`, and `-fmacro-prefix-map=vendor/suitesparse/CHOLMOD/=`
  for CHOLMOD sources (R's file names in CHOLMOD warnings, Track V).
- `liblme4core.a` and `liblme4core.so`: `CORE_SRC` with `-std=c++17 -O2 -fPIC
  -DNDEBUG -DEIGEN_DONT_VECTORIZE`; the `.so` links the static libs + BLAS/LAPACK,
  exports only `lme4_*` (`src/capi/exports.map`), `-z defs`.
- Every C/C++ test target (`test-cholmod`, `test-eigen`, `test-lme4-cholmod`,
  `test-sleepstudy-cholmod`, `test-sleepstudy-deviance`, `test-metis-rng`,
  `test-cholmod-handler`, with their argv) as steps, and `zig build test` runs all.
- BLAS/LAPACK: a build option (e.g. `-Dblas-dir=`) defaulting to the current
  conda path (`/home/psoler/.local/miniconda3/lib`, `-llapack -lblas`, rpath);
  packaging will replace it later.
- `lme4python/_capi.py` finds the `.so` where the zig build installs it (keep the
  `LME4PYTHON_LIB` override).

## The one numerical trap (read twice)

Zig/clang targets the **native CPU** by default; this machine has FMA, so clang
may fuse multiply-adds. R's lme4/Matrix were built with gcc for generic x86-64
(no FMA). Build for **baseline x86-64** by default (`-Dcpu` override allowed) and
check that bitwise results are unchanged. Report (with evidence) what happens
with `-Dcpu=native`: if bitwise tests fail, that is the control proving the default.
Also note any other difference vs gcc (libc++ vs libstdc++, math lib) and show the
tests settle it.

## Acceptance (show commands + output)

1. From a clean tree (`rm -rf zig-out .zig-cache build`): `zig build` and
   `zig build test` pass, all 7 C/C++ tests PASS.
2. `/tmp/lme4venv/bin/python -m pytest -q` passes (1860 tests) using the zig-built
   `.so`; also `-m slow` (33 tests).
3. The `.so` exports exactly the same `lme4_*` symbols as the Makefile build
   (compare `nm -D --defined-only`), and no CHOLMOD symbols.
4. Changing a header triggers a rebuild of its dependents (the Makefile bug we
   just fixed must not come back): show it.
5. Then delete the Makefile, update `.gitignore`, and propose (in notes, as a
   ready-to-paste block) the new "Build and test" section for `AGENTS.md`.
