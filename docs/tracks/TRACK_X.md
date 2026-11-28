# Track X — packaging: a pip-installable wheel (Linux x86_64 first)

Rules: `docs/tracks/COMMON.md` (Escalation, Shared structures, import check).
Owner-approved for this track: `pyproject.toml` (new), a small build hook, `build.zig`
(new options/targets only; the default dev build must stay as is), the library lookup
in `lme4python/_capi.py`, sdist/wheel configuration, packaging tests and notes.
No numerics changes. Do **not** publish anything (PyPI is the owner's step).

## Goal

`pip install <wheel>` on a Linux x86_64 machine without conda, R or Zig gives a working
`lme4python` that reproduces the R fixtures bit for bit; `pip install <sdist>` builds it.

## Facts already established (verify, don't rediscover)

- Python side needs only `numpy` and `nlopt==2.11.0` (D10). The library uses no Python
  C API (ctypes, D6/D10): one wheel per platform, tag `py3-none-<platform>`.
- PyPI `ziglang==0.17.1` exists: use it as the build requirement and run
  `python -m ziglang build ...` (anyzig is only on this machine).
- BLAS/LAPACK: replace conda's OpenBLAS with PyPI `scipy-openblas32`. Its symbols are
  **prefixed** (`scipy_dgemm_`, `scipy_dpotrf_`, ...); our library needs 12:
  `dgemm_ dgemv_ dpotrf_ dsyrk_ dtrsm_ dtrsv_ zgemm_ zgemv_ zherk_ zpotrf_ ztrsm_ ztrsv_`
  (`nm -D --undefined-only`). Map them (build option, e.g. `-Dblas=scipy-openblas`).
  Its `.so` depends only on glibc (no gfortran).
- R here uses OpenBLAS **0.3.33**; scipy-openblas32 has `0.3.33.*` and `0.3.34.*`.
  Pin the 0.3.33 series and prove with the **slow** large-model tests (supernodal/METIS,
  `tests/test_large.py`) that results stay bitwise; also report what 0.3.34 gives. If
  bits change with every available build: ESCALATE (owner decides), never loosen tests.
- glibc: target `x86_64-linux-gnu.2.28` with Zig -> manylinux_2_28; check with
  `auditwheel show` (pip install auditwheel patchelf into a venv).
- Baseline CPU (no FMA) must stay (D28); check 0 FMA instructions in the wheel's `.so`.
- Docker is installed but not usable by this user: test clean installs in a fresh venv
  from the **system** python with a scrubbed environment (`env -i`, no conda on PATH or
  LD_LIBRARY_PATH), and check `ldd` of the installed `.so` shows no conda/home paths.
- **Trap:** `pytest.ini` has `pythonpath = . tests`, so pytest from the repo root
  imports the *repository's* `lme4python`, not the installed one. The clean-install
  test must prove the installed copy is imported (print `lme4python.__file__` and the
  loaded `.so` path).

## Decisions you take (closest to common practice; record as DESIGN with options)

Build backend (e.g. hatchling build hook or scikit-build-like hook calling Zig); where
the `.so` lives in the package; how the runtime finds `libscipy_openblas.so` (runtime
dependency on `scipy-openblas32` + rpath/preload, or vendored by auditwheel); package
metadata: name `lme4python`, version `0.1.0.dev0`, license `GPL-2.0-or-later` with
`LICENSE` and the vendored licenses (`vendor/suitesparse/LICENSES`, `vendor/eigen/LICENSES`)
in the distributions; what the sdist contains (sources + vendor, not the ~8,600 fixture
files unless needed) and the minimum Python version (measure it, don't guess).

## Acceptance (commands + output)

1. Build wheel + sdist; `auditwheel show` result; wheel contents listing.
2. Fresh `env -i` venv from system python: install the wheel; `lme4python.__file__` is in
   site-packages; the `.so` and BLAS paths (ldd) show no conda/home; fit sleepstudy and
   compare with `tests/fixtures/lmer_sleepstudy_ml.yaml` bitwise; run the full pytest
   suite **against the installed package** (incl. `-m slow`).
3. Same from the sdist (builds with `ziglang` from PyPI).
4. Dev workflow unchanged: `zig build`, `zig build test`, pytest in the repo still pass.
5. Controls: e.g. a wheel built without the symbol mapping fails to load/link; a
   native-CPU build is rejected or detected.
