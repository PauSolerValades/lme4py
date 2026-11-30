# AGENTS.md — lme4python

## What this project is

A **standalone Python reimplementation of a subset of R's `lme4`** (mixed-effects
models). The end goal is a pip-installable package with **no runtime R
dependency**. License: GPL-2.0-or-later (D7).

We are **not** writing a Python wrapper around R. We port lme4's C++ core
(statically linked against vendored SuiteSparse/CHOLMOD and Eigen, D4) behind a
C interface that mirrors R's own `.Call` layer (D6), and port R's glue to Python.

**Pinned upstream: lme4 2.1-0** (CRAN) — the version the R oracle runs (Track M1
migrated from 2.0-6, DESIGN D38). Never read GitHub master (2.1-1) for facts: it
differs. All versions: D4 table.

## Source of truth

R's `lme4` is the oracle. We do **not** translate R code into Python as a
correctness signal — a translation of R only tells us the translation matches R,
not that either is right. Porting is fine; *evidence* comes only from fixtures.

The method is:

1. Run R `lme4` on a dataset/model.
2. Record the exact output quantities (to full precision) as a **fixture**.
3. Port the code (C++ core and R glue), as close to R as possible.
4. Grade Python against the fixture with an **explicit numeric tolerance**.

A passing test is: "Python output is within tolerance of a recorded R fixture."
Anything else ("looks the same", "compiles") is not evidence.

## Scope, one step at a time

- **Current slice:** `lmer` only, Gaussian response, formula
  `Reaction ~ Days + (Days|Subject)` on `sleepstudy`, fit by **ML (`REML=FALSE`)**.
- **Status: the slice passes end to end**, ML and REML (R's default):
  `lme4python.lmer(...)` reproduces R's `lmer()` bit for bit (every devfun call,
  fit, `devcomp`), and `ranef`/`VarCorr`/`fitted`/`residuals` match bitwise
  (D10, D11).
- Widen one step at a time, in the order the owner picks (REML, accessors,
  more model shapes, packaging, ...). Do not add `glmer`/`nlmer` without that.

## Verification rules (non-negotiable)

- Every function/branch added gets a real input and a read-back real output.
- Fixtures are stored to **full precision** (`%.17g`, exact double round-trip).
  Never round a fixture.
- Tolerances are explicit and per-quantity. Current contract:
  - `fixef`: relative `1e-4`
  - `theta`: relative `1e-4`
  - `sigma`: relative `1e-4`
  - `logLik`: absolute `1e-4`
  (single source in code: `TOL` in `tests/test_fixture_contract.py`)
- Running against the real R oracle requires R; that is a **development-time**
  step only and must not be a dependency of the shipped package.

## What bit-for-bit means

R's own last bits can depend on its BLAS and CPU: OpenBLAS picks its kernel at
run time, and e.g. `tcrossprod` uses a fused multiply-add on FMA CPUs (D11).
Our fixtures come from this machine's R (conda, OpenBLAS, x86_64 with FMA), and
"bit for bit" means equal to *that* R. Wherever R goes through BLAS, port the
operation order R's BLAS uses here, and record the dependency.

## Required reading for every agent

Before touching code, read **`docs/TRANSLATION_R_TO_PYTHON.md`**. It lists the
R→Python mistakes that are likely to repeat and are easy to miss.

## DESIGN decisions

When an input/output object's representation is ambiguous, do not silently pick
one. Add a dated entry to **`docs/DESIGN.md`** with the options and the choice.
Examples of open questions already recorded there:

- How does an R `matrix` map to Python — `numpy.ndarray`, `pandas.DataFrame`,
  `polars`, or something else? What about R's sparse `Matrix` classes?
- How is an R `formula` (`Reaction ~ Days + (Days|Subject)`) represented — a
  string parsed by us, a small DSL, or a builder object?
- How is an R `list`/named-list (e.g. `VarCorr`) mapped — `dict`, dataclass, or
  a structured result object?

Mark these clearly as `DESIGN` and link the entry from the code that depends on
it, so a later agent can find and revisit the choice.

## Environment notes

- R 4.5.3 (conda) is available for generating fixtures. `Rscript` lives at
  `/home/psoler/.local/miniconda3/lib/R/bin/` and is **not** on PATH by default.
  Use `export PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH`.
- `lme4` 2.1-0 is installed in that R (built from the CRAN source against RcppEigen
  0.3.4.0.2, D38); fixtures are stored in `tests/fixtures/` (format:
  `tests/fixtures/README.md`) so tests do not need R. The old 2.0-6 install is kept as a
  library: `R_LIBS=/home/psoler/.local/R-lme4-2.0-6`.
- Oracle guards (2026-11-30): every `tools/*.R` generator stops unless
  `packageVersion("lme4") == "2.1.0"`; conda records r-lme4 2.0_6 for those files and
  `miniconda3/conda-meta/pinned` pins that record (no version change by conda; a forced
  reinstall would still overwrite the files, which the generator guard then catches).

## Build and test

```bash
zig build             # Zig 0.17.1 (anyzig reads build.zig.zon): zig-out/lib/{libsuitesparse.a,
                      #   liblme4core.a, liblme4core.so}; pytest loads the .so (D10)
zig build test        # all 7 C/C++ tests; single ones: zig build test-cholmod, ... (zig build -l)
zig build -Dblas-dir=/path/to/lib   # BLAS/LAPACK location (default: this machine's conda)
python3 -m venv /tmp/lme4venv && /tmp/lme4venv/bin/pip install pytest numpy nlopt==2.11.0  # once (D10)
/tmp/lme4venv/bin/python -m pytest -q   # config: pytest.ini
tools/vendor_suitesparse.sh            # re-vendor SuiteSparse (needs network)
tools/vendor_eigen.sh                  # re-vendor Eigen (needs network)
tools/regen_fixtures.sh                # run every tools/gen_*.R (needs R); git status = what moved
tools/gen_fixture_lmer_sleepstudy.sh   # print R oracle scalars (needs R)
PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_arrays_sleepstudy.R  # binary arrays
pip wheel --no-deps -w dist .        # wheel: builds with PyPI ziglang, bundles scipy-openblas32 0.3.33
tools/test_installed.sh <venv-python> -q   # full suite against an INSTALLED copy (not the repo)
```

Build modes (owner, 2026-11-30): `zig build -Doptimize=debug|safe|fast` (default
fast) must **all** be bitwise vs R. Check: `for m in debug safe fast; do zig build
-Doptimize=$m && zig build test -Doptimize=$m && /tmp/lme4venv/bin/python -m pytest -q; done`.
Libm calls must resolve to the system libm, as R's: never let Zig's compiler-rt
(musl `exp`/`log`) in. Hence `sanitize_c = .trap` and `bundle_compiler_rt = false`
in `build.zig` (a debug build once differed from R by 1 ulp in `plogis`).

System python is externally managed (PEP 668); use a venv.
Wheel BLAS (scipy-openblas32) differs from dev BLAS (conda OpenBLAS) in last bits for poly/
contr.poly and nlminb paths only: those tests use `tests/blas_tolerance.py` on wheels and stay
bitwise on dev (DESIGN E6, option A). `lme4python._capi.blas_kind()` tells which is loaded.
The build targets **baseline x86-64** on purpose (no FMA: R's gcc build has none; a
native build changes last bits, DESIGN D28). Header changes are tracked (one
`addCSourceFile` per source: Zig 0.17.1's batched `addCSourceFiles` dropped
dependency info here). `/tmp` is shared with other users: use `mktemp -d`.
