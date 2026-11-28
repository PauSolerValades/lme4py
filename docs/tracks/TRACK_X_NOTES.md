# Track X — packaging: pip-installable wheel + sdist (Linux x86_64)

> Integrated into DESIGN, pitfalls and ROADMAP after merge;
> DESIGN entries are authoritative.

Tests: `tools/test_installed.sh <venv>/bin/python -q` (and `-m slow`) against an installed
wheel/sdist; dev: `zig build && zig build test && /tmp/lme4venv/bin/python -m pytest -q`.
Repro: `python -m build --outdir <dir> .` (venv with `build`; pulls hatchling 1.33.0,
ziglang 0.17.1, scipy-openblas32 0.3.33.0.0); no new R fixture (the R oracle is unchanged).

**E6 decided (option A):** the owner chose scipy-openblas32 + documented tolerances for
the installed-wheel tests. Implemented (2026-11-28): `lme4python._capi.blas_kind()`,
`tests/blas_tolerance.py` (one rtol/atol table with the measured maxima and >=10x margins),
and the 24 measured tests compare with `assert_allclose` only when
`blas_kind() == "scipy-openblas"`; the dev build stays bitwise. Full options/evidence in
`docs/tracks/ESCALATION_X.md`.

## What was built

- `pyproject.toml`: hatchling 1.33.0 backend + `hatch_build.py` hook; name `lme4python`,
  version `0.1.0.dev0`, `GPL-2.0-or-later`, `license-files` = `LICENSE` + vendored
  SuiteSparse/Eigen licenses; `requires-python >=3.10`; deps `numpy`, `nlopt==2.11.0`.
- `hatch_build.py`: `python -m ziglang build -Dtarget=x86_64-linux-gnu.2.28 -Dcpu=baseline
  -Dblas=scipy-openblas -Dblas-dir=<scipy_openblas32 lib> -Drpath=$ORIGIN` with private
  Zig caches (`ZIG_*_CACHE_DIR`, no HOME needed), then puts `liblme4core.so`,
  `libscipy_openblas.so`, its `libgfortran-*`/`libquadmath-*` and scipy-openblas32's
  `LICENSE.txt` (OpenBLAS, LAPACK, GCC runtime, libquadmath) into `lme4python/_lib/`;
  wheel tag `py3-none-manylinux_2_28_x86_64`. Other platforms raise (shortcut).
- `build.zig` (new options only; default build byte-identical, sha256 `8252fbb9…` before
  and after): `-Dblas=system|scipy-openblas` (scipy: `addCMacro("dgemm_", "scipy_dgemm_")`
  etc. for the 12 names CHOLMOD references, on libsuitesparse only; links
  `scipy_openblas`), `-Drpath=` (e.g. `$ORIGIN`; default: blas-dir as before).
- `lme4python/_capi.py`: lookup `$LME4PYTHON_LIB` > `lme4python/_lib/` > `zig-out/lib/` >
  `build/`; `_CoreLib(CDLL)` falls back to `scipy_<name>` for BLAS/LAPACK names
  (`linpack`, `rlapack`, `diagnostics`, `test_large`'s `openblas_set_num_threads` work
  unchanged); `blas_kind()` -> `"system"` (dev) / `"scipy-openblas"` (wheel) by probing
  for the `scipy_`-prefixed BLAS symbol.
- `tests/blas_tolerance.py` (E6 option A): the single rtol+atol table, `eq()` (bitwise on
  dev, `allclose` on a wheel) and a comment with the measured maxima/margins;
  `tools/blas_tolerance_control.py`: tolerances /100 must fail on a wheel, no-op on dev.
- `tests/test_packaging.py` (installed mode with `LME4PYTHON_TEST_INSTALLED=1`): imported
  copy is in site-packages, core and BLAS mapped from `<pkg>/_lib`, nothing from conda;
  0 FMA in the core (objdump); sleepstudy ML fit `==` the yaml fixture.
- `tools/test_installed.sh`: copies `tests/` to a temp dir with its own `pytest.ini`
  (`pythonpath = tests`, no `.`), runs under `env -i PATH=/usr/bin:/bin`.
- `tools/pytest_ulps_report.py`: diagnostic plugin (max ulps / rel / abs of failing `==`).

## Acceptance evidence

1. `python -m build`: `Successfully built lme4python-0.1.0.dev0.tar.gz and
   lme4python-0.1.0.dev0-py3-none-manylinux_2_28_x86_64.whl` (wheel 12.5 MB, sdist 2.0 MB,
   915 members: `lme4python/`, `src/`, `vendor/`, `build.zig[.zon]`, `hatch_build.py`,
   `LICENSE`, `pyproject.toml`; no tests/fixtures). Wheel: 24 modules +
   `_lib/{liblme4core.so, libscipy_openblas.so, libgfortran-83c28eba.so.5.0.0,
   libquadmath-2284e583.so.0.0.0, LICENSE.scipy-openblas32.txt}` + dist-info licenses.
   `auditwheel show`: "consistent with the following platform tag: manylinux_2_27_x86_64"
   (the bundled OpenBLAS needs glibc 2.27; our core's max is GLIBC_2.18) — so the
   `manylinux_2_28` tag is valid. Core: `RUNPATH [$ORIGIN]`, `NEEDED libscipy_openblas.so`,
   12 `U scipy_*`, 0 FMA, 0 VEX instructions.
2. Wheel, fresh `env -i` venv from `/usr/bin/python3` (3.12.3):
   `lme4python.__file__ = <venv>/lib/python3.12/site-packages/lme4python/__init__.py`;
   mapped core/BLAS all in `site-packages/lme4python/_lib/`; `ldd` of the core: 0 lines
   with conda or /home; sleepstudy ML: fixef/theta/sigma/logLik `==` yaml (fixef
   251.40510484848565, 10.467285959595767; logLik -875.9696722444954).
   Full suite: `1863 passed, 20 skipped`; `-m slow`: `33 passed`.
3. sdist, fresh `env -i` venv: `pip install lme4python-0.1.0.dev0.tar.gz` builds with
   ziglang from PyPI in 1m55s; same checks: 3 packaging tests pass, `ldd` clean, suite
   `1863 passed, 20 skipped`, `-m slow` `33 passed`.
4. Dev: `zig build` (same `.so` bytes), `zig build test` `19/19 steps succeeded`,
   repo pytest `1861 passed, 22 skipped`; pyflakes: no undefined names; all modules import.
5. Controls: (a) build without the name mapping (`if (false)` on the `addCMacro` line):
   `ld.lld: undefined symbol: dtrsv_` (link fails, `-z defs`); (b) `-Dcpu=native` core:
   1019 FMA instructions (`test_wheel_core_has_no_fma` asserts 0); (c) the pytest.ini
   trap: `LME4PYTHON_TEST_INSTALLED=1` pytest in the repo fails
   `'site-packages' in '/home/.../lme4python-trackX/lme4python/__init__.py'`.
   Minimum Python measured: 3.10.20 (uv) installed wheel: same `1863 passed, 20 skipped`,
   `-m slow` 33 passed; 3.9: `No matching distribution found for nlopt==2.11.0`
   (nlopt 2.11.0 wheels are cp310+; hatchling 1.33 needs >=3.10). (d) E6 option A control:
   `tools/blas_tolerance_control.py` with the tolerances /100 on the installed wheel:
   `FAILED tests/test_fixed_formula.py::test_fit_bitwise_equal_to_R[ordered_col]`; on the dev
   build it prints "blas_kind()==system: tests stay bitwise, nothing to tighten".

## BLAS findings (input to the escalation)

Kernel sweep (`tools/blas_kernel_sweep.py`: fixed random inputs, 1 thread, raw bits; conda vs each
scipy-openblas32 build), count of differing doubles:

| build | ddot | dsyevr | dgemm | dsyrk | dpotrf | dgesdd | others* |
|---|---|---|---|---|---|---|---|
| conda forced SkylakeX | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0.3.33.0.0, 0.3.33.112.0 | 27 | 27288 | 0 | 0 | 0 | 0 | 0 |
| 0.3.33.201.0, 0.3.34.0.0–.237.2 | 27 | 27311 | 210 | 21 | 48 | 25254 | 0 |
| 0.3.34.481.3 | 27 | 27311 | 0 | 0 | 0 | 25254 | 0 |

*dnrm2 daxpy dscal dgemv dtrsv dtrsm dgesv dlange. Python suite with the core built
against each build: 0.3.33.0.0 / .112.0 / 0.3.34.481.3: 24 failed; 0.3.33.201.0 and
0.3.34.0.0: 33 failed (adds the 9 `test_large` supernodal cases).
- conda picks core `Cooperlake`, scipy `SkylakeX`; not the cause: conda with
  `OPENBLAS_CORETYPE=SkylakeX` still passes all tests, same kernels.
- Root: `kernel/x86_64/ddot.c` scalar tail (`n & 15` elements) is plain C; scipy's build
  is sequential FMA for every n checked; conda-forge's matches neither for some n.
- Control: core on 0.3.33.0.0 + `ddot_` alone from conda -> 1860 passed (all).
- 0.3.33.0.0 depends on vendored libgfortran/libquadmath (the brief said "glibc only":
  true only for 0.3.34.237+).

Per-test differences on the installed wheel (first failing comparison; `pytest_ulps_report`):

| test | differing / total | max ulps | max rel | max abs |
|---|---|---|---|---|
| test_contr_poly_bitwise_as_R[5] | 3/20 | 2 | 4.2e-16 | 1.1e-16 |
| [6] | 7/30 | 4 | 5.9e-16 | 1.1e-16 |
| [7] | 21/42 | (entry R has ~0) | 0.19 | 3.2e-16 |
| [8] | 36/56 | 26 | 5.3e-15 | 3.9e-16 |
| [9] | 51/72 | (entry ~0) | 0.72 | 3.4e-15 |
| [10] | 58/90 | 176 | 3.4e-14 | 3.6e-15 |
| [11] | 79/110 | (entry ~0) | 3.7 | 2.6e-14 |
| [12] | 85/132 | 628 | 1.1e-13 | 1.7e-14 |
| test_fit_bitwise[ordered_col] | 6/8 | 365 | 5.5e-14 | 3.3e-13 |
| test_fit_bitwise[ordered_fn] | 17/18 | 240 | 3.6e-14 | 8.5e-13 |
| test_reml_fit_bitwise[ordered_col] | 6/8 | 384 | 5.8e-14 | 8.5e-14 |
| test_reml_fit_bitwise[ordered_fn] | 16/18 | 160 | 2.4e-14 | 4.6e-13 |
| test_reml_fit_bitwise[poly_cake] | 7/7 | 71 | 1.1e-14 | 1.7e-13 |
| test_lformula_X_equal_R[ordered_col, ordered_fn, poly_cake], test_categorical_series_duck_typing | X differs (contr.poly / poly columns) | not measured | | |
| test_devfun_trace_bitwise[ordered_col, ordered_fn] | trace differs | not measured | | |
| test_nlminb_equals_R[boxed4], [trace3] | call #11 v[4]: -0.19900673226958754 vs …57 | 1 entry | ~1.4e-16 | |
| [flip_upper] | call #5 v[4] -23.274952053231683 vs …86; then par, objective, **evaluation count** differ | | | |
| [quart6] | call #14 v[6] 44.18747761224234 vs …33; par differs | | | |
| test_lmer_nlminbwrap_equals_R[lmer_crossed_slope_ml] | devfun call #37 differs | not measured | | |

## DESIGN decisions taken (options -> choice)

- X1 build backend: hatchling+hook / scikit-build-core / setuptools+custom build_ext /
  meson-python -> **hatchling + `hatch_build.py`** (pure-Python package plus one
  prebuilt-by-Zig `.so`; no CMake/meson in the tree).
- X2 location of the `.so`: package dir / `lme4python/_lib/` / auditwheel `lme4python.libs`
  -> **`lme4python/_lib/`** with `RUNPATH $ORIGIN`; same layout for wheel and sdist builds.
- X3 BLAS at run time: runtime dependency on scipy-openblas32 (+ preload/rpath) / vendored
  by the hook / vendored by `auditwheel repair` -> **vendored by the hook** (one mechanism
  for wheel and sdist, exact BLAS bytes in the artifact, no new runtime dependency).
  Caveat: the bundled soname is `libscipy_openblas.so`; if a different library with that
  soname is loaded first in the process, the loader reuses it (auditwheel would rename;
  not done).
- X4 BLAS build: **scipy-openblas32 0.3.33.0.0** (the release build; later 0.3.33.N are
  snapshots with more differences). Decided E6 option A; see ESCALATION_X.
- X5 symbol names: `-D` macros on libsuitesparse (build) + `scipy_` fallback in `_CoreLib`
  (Python) / C shim / objcopy -> **macros + fallback** (no C source change).
- X6 sdist: sources + vendor + build files, **no tests** (fixtures 42 MB; tests run from
  the repo via `tools/test_installed.sh`).
- X7 `requires-python >=3.10` (measured); deps unbounded `numpy` (nlopt pins `numpy>=2,<3`).

## Not verified

- Wheel byte-reproducibility across two builds; other CPUs (OpenBLAS picks kernels per
  CPU, so R itself differs there); musllinux, aarch64, macOS (hook raises).
- 3.11/3.13/3.14 not run (3.10 and 3.12 were). Editable installs (hook skips them; dev
  uses `zig build`). The core `.so` keeps debug info (19.6 MB; strip not done).
- License: bundling libgfortran (GPL-3 + GCC runtime exception), libquadmath (LGPL-2.1),
  OpenBLAS (BSD-3) and Zig's static libc++/compiler-rt (Apache-2.0 + LLVM exception) in a
  GPL-2.0-or-later wheel looks compatible (numpy/scipy do the same); owner to confirm.

## Shared-structure changes

- `_capi._lib` is now a `_CoreLib` (subclass of `ctypes.CDLL`): attribute lookup falls back
  to `scipy_<name>`. Readers: `linpack.py`, `rlapack.py`, `diagnostics.py`, `test_large.py`.
  Behaviour unchanged on the conda dev build.
- `_capi._find_library` adds `lme4python/_lib/` before `zig-out/lib/`.

## DESIGN entry

```
## D29 — `DESIGN` Packaging: wheel + sdist (Track X) `DECIDED (BLAS: E6 = A openblas+tolerance)`

hatchling backend + `hatch_build.py`: `python -m ziglang build` (ziglang==0.17.1)
`-Dtarget=x86_64-linux-gnu.2.28 -Dcpu=baseline -Dblas=scipy-openblas -Drpath=$ORIGIN`;
`liblme4core.so` + scipy-openblas32 0.3.33.0.0 (`libscipy_openblas.so`, libgfortran,
libquadmath, their LICENSE.txt) vendored into `lme4python/_lib/`; tag
`py3-none-manylinux_2_28_x86_64` (auditwheel: consistent with manylinux_2_27). Runtime
deps numpy, nlopt==2.11.0; Python >= 3.10 (measured: nlopt 2.11.0 wheels are cp310+).
CHOLMOD's BLAS names are mapped by macros (`dgemm_` -> `scipy_dgemm_`, build option
`-Dblas=scipy-openblas`); Python's ctypes BLAS calls fall back to `scipy_<name>`.
The dev build (conda OpenBLAS) is unchanged and stays the bitwise reference. Installed
wheels are bitwise vs R except the BLAS `ddot` paths; for the 24 measured cases only,
`tests/blas_tolerance.py` compares with rtol+atol when `_capi.blas_kind() ==
"scipy-openblas"` (E6 option A): poly/contr.poly X and the fits built on them, and the
`nlminb` final optimum (`par`/objective, no trace) instead of bits. All other tests and
the whole dev build stay exact. sdist: sources + vendor, no tests. Test installed copies
with `tools/test_installed.sh`.
```

## Pitfalls

```
## 109. Same OpenBLAS version, different build, different bits

conda-forge's and scipy-openblas32's OpenBLAS 0.3.33 run the same SkylakeX kernels but
compile the scalar tail of `ddot` differently (FMA vs not): last bits differ.
Version pins are not enough; compare kernels bitwise on fixed inputs.
**Check:** ddot for n = 1..129 from both libraries, raw bytes.

## 110. A post-release build number is a snapshot

scipy-openblas32 `0.3.33.201.0` is 0.3.33 plus 201 commits, and changes dgemm/dsyrk/
dpotrf bits that `0.3.33.0.0` keeps. Pin the release build (`X.Y.Z.0.0`).

## 111. pytest's `pythonpath = .` hides the installed package

From the repo root, `import lme4python` finds `./lme4python`, not site-packages; a
"test of the wheel" there tests the source tree. Run tests from a copy with their own
config and assert `__file__` and the mapped `.so` paths.
```

## ROADMAP status

```
WP-PKG: Linux x86_64 wheel + sdist done (Track X): pyproject/hatchling + Zig hook,
manylinux_2_28, vendored scipy-openblas32 0.3.33.0.0, clean env -i installs (wheel and
sdist) pass all tests (`1863 passed, 20 skipped`; `-m slow` 33) under E6 option A.
Open: other platforms, PyPI upload (owner).
```
