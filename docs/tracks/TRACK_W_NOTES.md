# Track W — Makefile -> build.zig (Zig 0.17.1)

Tests: `rm -rf zig-out .zig-cache build && zig build && zig build test` (7/7 PASS);
`/tmp/lme4venv/bin/python -m pytest -q` (1860 passed, 20 skipped) and
`-m slow` (33 passed).
Repro: no fixture generator; the C/C++ artifacts are self-checking against the
existing `tests/fixtures/` R fixtures (D8) via the test argv.

## What changed

- `build.zig` + `build.zig.zon` replace every Makefile target with the same
  sources, flags and artifact names.
- `Makefile` deleted; `.gitignore` ignores `zig-out/` and `.zig-cache/` (keeps
  `build/`, which `_capi.py` still falls back to while the Makefile output lingers).
- `lme4python/_capi.py` library lookup only: prefers `zig-out/lib/liblme4core.so`,
  falls back to `build/liblme4core.so`, `LME4PYTHON_LIB` still wins. No numerics.

## Acceptance evidence

1. Clean build + all C/C++ tests.

```
$ rm -rf zig-out .zig-cache build
$ zig build            # exit 0
$ ls zig-out/lib
liblme4core.a  liblme4core.so  libsuitesparse.a
$ zig build test       # exit 0; 7 "PASS" lines, 0 "FAIL"
```
Each of the 7 steps runs its Makefile argv:
`test-cholmod`, `test-eigen`, `test-lme4-cholmod`, `test-sleepstudy-cholmod`
(`tests/fixtures/sleepstudy_ml`), `test-sleepstudy-deviance`
(`tests/fixtures/sleepstudy_ml`), `test-metis-rng`, `test-cholmod-handler`
(`tests/fixtures/sleepstudy_ml tests/fixtures/leftovers/cholmod_notposdef`).

2. Python suite against the zig-built `.so` (no `LME4PYTHON_LIB`):

```
$ /tmp/lme4venv/bin/python -m pytest -q
1860 passed, 20 skipped, 11 warnings in 56.93s
$ /tmp/lme4venv/bin/python -m pytest -q -m slow
33 passed, 1847 deselected in 136.09s
```

3. Exports identical to the Makefile build (before deleting it):

```
$ nm -D --defined-only build/liblme4core.so   | awk '{print $3}' | sort | wc -l   # 38
$ nm -D --defined-only zig-out/lib/liblme4core.so | awk '{print $3}' | sort | wc -l   # 38
$ diff <(...make...) <(...zig...)   # empty
$ grep -v '^lme4_' zig-out-nm        # empty (no CHOLMOD symbols)
```
`liblme4core.so` also carries `link_z_defs = true` and the version script
`src/capi/exports.map`, matching `-z defs` + `--version-script`.

4. Header change rebuilds dependents. Zig feeds `-MD -MF ...o.d` depfiles, so
headers are tracked (unlike the old recipe-less pattern rules, Track V E4):

```
$ zig build --verbose-cc            # warm: 0 clang commands
$ printf '\n/* control */\n' >> src/lme4_capi.h
$ zig build --verbose-cc            # 2 commands: compile ./src/capi/lme4_capi.cpp + relink
$ cp /tmp/lme4_capi.h.bak src/lme4_capi.h   # restored, git diff empty
```

## The baseline-CPU trap (control)

Default target is `x86_64` with `cpu_model = .baseline`, because Zig/clang
defaults to the native CPU and this machine has FMA, while R's lme4/Matrix were
built by gcc for generic x86-64. `-Dcpu=native` is the opt-in override and is
the failing control that proves the default matters:

```
$ zig build test                     # default: exit 0, 7 PASS, 0 FAIL
$ zig build test -Dcpu=native        # exit 1
  theta_hat LamtUt   x: 18/342 values differ (bitwise)            FAIL
  fixef (Intercept)  diff=-1.85e-12 rel=7.35e-15 ulps=65          ok
  fixef Days         diff=5.51e-14  rel=5.26e-15 ulps=31          ok
  status 0, deviance NaN (as R)                                    FAIL
  2 warnings, byte-equal to R's                                    FAIL
  Build Summary: 16/19 steps succeeded (2 failed)
```
So `-Dcpu=native` mismatches R bitwise (LamtUt, the warning path), confirming the
trap; the default is the R-faithful one. The clang `-O2` body code is otherwise
identical (no `-Ofast`/fast-math is passed; only the auto-selected `-O2`).

## Findings

- **`-fmacro-prefix-map` must match the spelling clang actually embeds.** R's
  Matrix builds CHOLMOD from inside `CHOLMOD/` and reports
  `Utility/t_cholmod_malloc.c`, `Cholesky/t_cholmod_rowfac_worker.c` (Track V E5).
  Zig's build driver invokes `zig clang` with the source as
  `./vendor/suitesparse/CHOLMOD/...`, so the recorded `__FILE__` starts with
  `./vendor/...`; `-fmacro-prefix-map=vendor/suitesparse/CHOLMOD/=` alone never
  matches. `build.zig` passes both keys (`./`-prefixed first). Verified with
  `strings` on the object and by `test-cholmod-handler` (`R's genuine OOM text is
  among ours (byte-equal) ok`, `2 warnings, byte-equal to R's ok`).
  `-ffile-prefix-map` did *not* remap `__FILE__` under `zig clang` here.
- **libc++ vs libstdc++**: Zig links the C++ core against its bundled libc++,
  the Makefile used g++. No numeric difference in this slice (all bitwise checks
  pass), so the choice is unobservable here; the core includes no libstdc++
  headers beyond the standard ones.
- **`-Dcpu=native` also changes the warning path**: at the ill-conditioned theta
  the native build's CHOLMOD status/deviance diverges from R, so the handler test
  fails. This is the same FMA-order cause as LamtUt.
- **Cold-cache flakiness with several parallel builds** produced transient
  `zig build` failures under heavy concurrent load; every isolated clean run
  (`for i in 1 2 3; do rm -rf .zig-cache; zig build; done`) passed. Not a code
  fault in `build.zig`; noted for reproducibility.

## DESIGN decision (W1): Zig default target is baseline x86-64

Options: (a) Zig's default (native CPU, FMA) — fast but not R's gcc generic
x86-64, so FMA contraction can change last bits; (b) baseline x86-64 default with
`-Dcpu` override. Choice: **(b)**. R is the oracle and its binaries were built
without FMA; bitwise agreement is the project contract, so the default must match
R's target. `-Dcpu=native` stays available for speed, with the failing control
above documenting the risk.

## Shared-structure changes

None. No `Formula`, `ReTrms`, `LFormula`, `LmerMod` or `rformula` semantics
changed; `_capi.py` changed only the `.so` path lookup.

## Escalations

None.

## What I did not verify

- `-Dcpu=native` and default were only checked on this machine/CPU.
- Cross-builds (non-x86_64, non-Linux, musl) were not exercised.
- The Makefile's `make -j8` parallelism and Zig's default scheduler were not
  benchmarked for wall-clock equivalence; only correctness of outputs.
- `_capi.py`'s `build/` fallback is dead once `build/` is gone in CI; kept only
  as a convenience, not exercised by the passing suite.

## Proposed doc changes

`AGENTS.md` "Build and test" replacement block:

```bash
zig build              # zig-out/lib: libsuitesparse.a, liblme4core.a, liblme4core.so
                       # default target is baseline x86-64 (R's gcc target); see TRACK_W
zig build test         # all 7 C/C++ tests (test-cholmod, test-eigen, ...), with argv
zig build test -Dcpu=native   # opt-in native CPU (control: some tests then fail)
zig build -Dblas-dir=/path    # BLAS/LAPACK dir (default /home/psoler/.local/miniconda3/lib)
python3 -m venv /tmp/lme4venv && /tmp/lme4venv/bin/pip install pytest numpy nlopt==2.11.0  # once (D10)
/tmp/lme4venv/bin/python -m pytest -q   # config: pytest.ini; finds zig-out/lib/liblme4core.so
tools/vendor_suitesparse.sh            # re-vendor SuiteSparse (needs network)
tools/vendor_eigen.sh                  # re-vendor Eigen (needs network)
tools/gen_fixture_lmer_sleepstudy.sh   # print R oracle scalars (needs R)
PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_arrays_sleepstudy.R  # binary arrays
```

## DESIGN entry

```
### D12 — Build system: Zig 0.17.1 replaces the Makefile (2025-11-28)

Options: (a) keep GNU make; (b) a Zig `build.zig`. Choice: **(b)**, installed as
a dev-only tool via anyzig (`.minimum_zig_version = "0.17.1"`); the shipped
package has no Zig runtime dependency. Artifacts keep the Makefile's names
(`libsuitesparse.a`, `liblme4core.a`, `liblme4core.so`) and flags; the default
target is baseline x86-64 to match R's gcc build (FMA control in TRACK_W_NOTES).
The `.so` installs to `zig-out/lib/`; `lme4python/_capi.py` looks there first,
then `build/`, with `LME4PYTHON_LIB` still winning. BLAS/LAPACK are a build
option `-Dblas-dir=` (dev default: this machine's conda) to be replaced by
packaging.
```

## Pitfalls

107. **`-fmacro-prefix-map` matches the exact spelling, including a leading `./`.**
   Zig's build driver compiles a CHOLMOD source as `./vendor/suitesparse/CHOLMOD/...`,
   so the `__FILE__` embedded in error messages is `./vendor/...`. A prefix map
   keyed on `vendor/suitesparse/CHOLMOD/` (the gcc spelling) silently does nothing
   under `zig clang`; pass the `./`-prefixed key too. Check with
   `strings <obj> | grep <file>` and a test that compares the message to R's.
   (`-ffile-prefix-map` did not remap `__FILE__` here.)

## ROADMAP status

No numbered ROADMAP item. This is build/tooling: the Makefile's targets
(build/static libs, `shared`, all 7 C/C++ tests, BLAS option) are all provided by
`zig build`/`zig build test`; `WP-PKG` (packaging) remains owner-deferred.