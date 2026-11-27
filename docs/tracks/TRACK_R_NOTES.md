Tests: `make test && /tmp/lme4venv/bin/python -m pytest -q` (Track R: `tests/test_large.py` [slow, ~30 s], `tests/test_large_errors.py`, `make test-metis-rng`)

> Integrated into DESIGN, pitfalls and ROADMAP after merge;
> DESIGN entries are authoritative.
Repro: `OPENBLAS_NUM_THREADS=1 PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_large.R`

# Track R notes — WP-HARD: large models, CHOLMOD paths, runtime-error path

Escalated first: **`docs/tracks/ESCALATION_R.md`**. METIS does **not** read R's RNG;
D4's claim is wrong. Our METIS orderings equal R's bitwise. The owner decides
what to do with the shim and the D4 text.

## Results (evidence)

### 1. Large models: bitwise equal to R

Fixtures `tests/fixtures/large/<case>/` (180 KB total). They hold traces, fit,
`L@type`, `L@perm` and md5s of large arrays, not the arrays themselves. Data is in
`tests/data/InstEval.csv.gz` (73421 rows, 315 KB) and `crossed2000.csv.gz`
(40000 rows, 200 KB). The generator re-run gives identical bytes (md5 of every
fixture and data file, checked twice). Each traced fit is `identical()` to an
untraced fit and to a fit on the CSV read-back data.

| case | model | n | q | R's CHOLMOD (`L@type`) | devfun calls | feval |
|---|---|---|---|---|---|---|
| `insteval` | `y ~ service + (1\|s) + (1\|d) + (1\|dept:service)`, ML | 73421 | 4128 | AMD, LL', **supernodal** | 83 | 79 |
| `crossed_metis` | `y ~ 1 + (1\|a) + (1\|b)`, 2000 x 2000 random crossing, ML | 40000 | 4000 | **METIS**, LL', supernodal | 38 | 34 |
| `insteval_slope` | `y ~ service + (1\|s) + (service\|d)`, **REML** | 73421 | 5228 | **METIS**, LL', supernodal | 89 | 85 |

`tests/test_large.py` checks the following, and all of it is bitwise equal to R:

- the lFormula arrays (X, y, Zt x/i/p, Lind, theta0, lower, by md5), the
  column names, `cnms` and `nl`;
- every devfun call (phase, theta, deviance);
- the fit: fixef, theta, sigma, logLik, ML deviance, REMLcrit, and the optinfo
  values/messages;
- R's final `getME(m, "L")`: `type`, `perm`, and every slot including `L@x`
  (md5).

Run: `pytest tests/test_large.py` gives 13 passed. Control: the factor labels as
plain strings (code-point levels) change Zt, `L@perm` and `L@x`, and the trace
differs from call #5 on.

The large cases also cover lme4's `calc.derivs` rule for the first time with R
data: n >= `check.conv.nobsmax` (1e4), so there are no derivatives and
`conv$lme4` is NULL. Ours gives `None`, as R does.

Which ordering CHOLMOD picks: with `nmethods = 0` it tries METIS only if AMD
gives `fl >= 500 lnz` and `lnz >= 5 nnz(tril(A))` (`cholmod_analyze.c:766`).

- InstEval: AMD's `fl/lnz = 234438942/566960 = 413.5`, so METIS is not even
  tried.
- `crossed_metis` (`fl/lnz = 1286`) and `insteval_slope`: METIS is tried and
  wins.

### 2. METIS and R's RNG: no dependency (escalated)

See ESCALATION_R.md for the details. The evidence:

- the source: the only R-RNG user, `gk_RandomPermute`, is never called; METIS
  uses GKlib's MT19937-64, re-seeded 4321 per call;
- the binary: `objdump -dr` finds 0 call sites, against 19 for
  `irandArrayPermute`;
- `make test-metis-rng`: the same ordering after the shim's RNG advanced;
  control: METIS seed 7 gives a different ordering;
- R: `.Random.seed` is untouched by `lmer()`, and the factor is identical under
  `set.seed(1)` and `set.seed(2)`;
- two METIS models match R bitwise.

### 3. Supernodal: equal to R bitwise, at equal OpenBLAS thread counts

All three factors are supernodal, so CHOLMOD calls OpenBLAS
(dsyrk/dgemm/dtrsm/dpotrf). **R's own results depend on OpenBLAS's thread
count**, and so do ours:

- R at 1 thread vs R at 128 threads (this machine's default: OpenBLAS 0.3.33,
  `MAX_THREADS=128`, Cooperlake kernel) gives different `L@x` and, for
  insteval and insteval_slope, different theta.
- R at 4 threads differs from 128 in `L@x`.

At each count I checked (1, 4, 128) our run equals R's run bitwise. Method:
generate the fixtures at N threads, run the tests at N threads, and all 13
pass. Across counts, both R and we fail the same checks.

Decision R1 (below): fixtures and tests pin 1 thread. The generator refuses to
run without `OPENBLAS_NUM_THREADS=1`. `test_large.py` calls
`openblas_set_num_threads(1)` and restores the previous value afterwards.

### 4. `LME4_ERR_RUNTIME`: run and checked against genuine R errors

Test file: `tests/test_large_errors.py`, fast. R facts are in
`tests/fixtures/large/runtime_error/facts.txt`.

- `lmer(Reaction ~ Days + Days2 + (Days|Subject))` with `Days2 = Days` and
  `lmerControl(check.rankX = "ignore")`, under ML and REML:
  - R raises `Rcpp::exception: Downdated VtV is not positive definite`. It does
    so inside `merPredD$initializePtr`, before any devfun call (checked from
    R's call stack).
  - Ours: the C API returns status -2 with the same message, exactly once, and
    `RuntimeError` is raised before any devfun call.
- `merPredDCreate` with an `LamtUt` whose cancelling entries were removed
  (theta = (1, -1, 1); `drop0` takes 342 entries down to 324):
  - R raises `std::runtime_error: logic error in updateLamtUt`.
  - Ours: status -2, the same message, and the output handle comes back NULL
    (it was pre-set to 12345). `merPredDPtr` raises `RuntimeError`.
- Controls:
  - the same pp without `drop0` constructs (status 0);
  - a malformed `Lind` gives -1 (ValueError), not -2;
  - with R's default `check.rankX`, the column is dropped and the fit runs.

### 5. Performance (where time goes; no C change)

Measured with 1 OpenBLAS thread. The machine was shared at load average ~250,
so timings vary by about ±15%. Figures are the best of 3.

| case | R `lmer()` | ours `lmer()` | ours: C devfun total | ours: Python glue | per devfun call R / ours |
|---|---|---|---|---|---|
| insteval | 3.7 s | 5.9 s | 4.6 s (83 calls) | ~1.3 s | 39-43 ms / 52-55 ms |
| crossed_metis | 6.2 s | 7.1 s | 6.3 s (38 calls) | ~0.6 s | 156-158 ms / 160-175 ms |
| insteval_slope | 5.0 s | 5.8 s | 5.0 s (89 calls) | ~0.6 s | 53-54 ms / 58-70 ms |

At the default 128 threads, both are about **2x slower** than at 1 thread:
R takes 7.4-8.8 s and we take 11.1 s on insteval. The CPU time is far larger
(57 CPU-minutes for a 30 s pytest run), because OpenBLAS threads spin on
matrices that are too small to benefit.

Python profile (cProfile, insteval):

- `lmer_Deviance` (C) takes 78% of the time;
- `modular._csc_matmul` (Lambdat %*% Ut) takes 0.5 s;
- `_r_var`/`_r_mean`/`_r_ave` (long-double loops for the start values) take
  0.4 s;
- CSV loading (test only) takes 0.2 s.

C per step:

- `updateXwts` ≈ `updateDecomp` ≈ half of a devfun call each. **Every devfun
  call factorizes L twice**: `lmer_dev` → `updateXwts` → `updateL`, then
  `updateDecomp` → `updateL` again on the same `LamtUt`. This is upstream
  lme4 2.0-6 behaviour; R has the same split.
- On the BLAS-heavy case (crossed_metis) our per-call time equals R's.
- On insteval, where the non-BLAS sparse work is a large share (n = 73421), we
  are about 25% slower per call.
  - It is not the compiler: a rebuild in /tmp with conda's gcc 15 and R's exact
    flags (`-march=nocona -mtune=haswell -ftree-vectorize -O2 ...`) gave the
    same timing and the same bits (19 tests pass).
  - `MALLOC_MMAP_THRESHOLD_`/`MALLOC_TRIM_THRESHOLD_` maybe helped (22 ms vs
    25 ms), but this is within the noise.
  - perf was not available (`perf_event_paranoid = 4`), so the remaining gap is
    unexplained.

Proposed optimizations (not implemented):

1. Skip the first `updateL` in the `lmer_Deviance` path (`updateXwts` with
   unit weights). The second factorization uses the same input, so the bits
   would be unchanged and the C time would roughly halve. This is a C-core logic
   change, so it is the owner's call. Prove it with the large traces.
2. Give a thread-count recommendation (docs): 1 OpenBLAS thread is faster here
   and is the only machine-independent bit pattern. Do not change the default,
   because R does nothing either.
3. Port `_csc_matmul` and the long-double `_r_ave`/`_r_var` loops to vectorised
   numpy where the order is provably the same, or move them to C. This would
   save about 1 s on insteval.
4. Re-measure the per-call gap with perf on a quiet machine. Suspects: glibc
   malloc/mmap churn from Eigen/CHOLMOD temporaries.

## Findings

- **F1** OpenBLAS thread count changes R's own lmer results (theta at 1 vs 128
  threads) on supernodal models. "Bit for bit" therefore needs a fixed
  thread count, not only the same BLAS and CPU.
- **F2** D4's "METIS reads R's RNG" is false (see ESCALATION_R).
- **F3** R's error for a collinear X kept with `check.rankX = "ignore"` comes
  from `merPredD` construction (`initializePtr` → `updateDecomp`), not from a
  devfun call. Our eager `initializePtr` (C8) raises at the same point.
- **F4** `round()` can produce `-0`, `write.csv` drops the sign, and `identical()`
  calls them equal unless `num.eq = FALSE`. The first crossed data set lost 42
  negative zeros this way. Fixed with `+ 0`, and the read-back check is now
  bitwise.
- **F5** InstEval's factor level orders are not code-point order (`dept`:
  `15 5 10 ...`; `d`: numeric order). The tests pass every factor as a
  duck-typed Categorical with R's levels (D14 I2). The stand-in in
  `test_fixed_formula.py` uses int8 codes, which is too small for 2972 levels,
  so `test_large.py` has an int32 one.

## DESIGN decisions taken

- **R1 (OpenBLAS threads in fixtures/tests).**
  - Options: (a) generate at the machine default (128 here; tests fail on any
    machine with another default); (b) pin 1 thread in the generator and the
    tests; (c) a tolerance.
  - **Chosen: (b).** No tolerance is needed, because R and we agree bitwise at
    equal counts. The package itself does not touch the thread count, as R does
    not.
- **R2 (large fixtures).**
  - Options: store full arrays (Zt alone is about 3.5 MB) or md5s.
  - **Chosen: md5 of R's exact bytes** for large arrays, real arrays for small
    ones (trace, fit, `L_type`, `L_perm`); gzip CSV data (R writes mtime 0, so
    the bytes are reproducible).
- **R3 (slow marker).** `slow` is registered in `pytest.ini`. It is **not**
  skipped by default: the whole default suite takes ~38 s (< 60 s).
  `-m "not slow"` gives ~9 s.

## Not verified

- Thread counts other than 1, 4 and 128. Other CPUs/kernels (OpenBLAS picks its
  kernel at run time).
- The cause of the ~25% per-call gap on insteval (no profiler).
- Whether the two-factorization saving (proposal 1) is really bit-neutral.
  This follows from the code, but was not run.
- CHOLMOD error-handler parity (D6 open: `M_cholmod_start`). No CHOLMOD failure
  was triggered; both runtime errors come from lme4's C++.
- Thread-safety of the trace hook (ROADMAP WP-HARD item). Not in this brief.
- Simplicial vs supernodal switching on the same model across theta: not
  possible, because the analysis is done once.

## Shared-structure changes

None. Shared files touched:

- `pytest.ini`: `markers = slow` appended;
- `Makefile`: target `test-metis-rng` appended and added to `test`.

No `lme4python/` change.

## Proposed doc changes

- **AGENTS.md "What bit-for-bit means"**: add "...and OpenBLAS's thread count:
  supernodal CHOLMOD goes through threaded BLAS; fixtures of supernodal models
  are made and tested at `OPENBLAS_NUM_THREADS=1`."
- **D4**: replace the METIS/RNG paragraph and the `R_ext/Random.h` bullet per
  ESCALATION_R option A. Record that supernodal (BLAS) and METIS are now
  verified bitwise.
- **D6**: "The `LME4_ERR_RUNTIME` path has never run" → run, vs 2 genuine R
  errors (`tests/test_large_errors.py`).

## DESIGN entry

```
## D20 — `DESIGN` Large models, CHOLMOD paths (Track R, WP-HARD) `DECIDED`

InstEval `y ~ service + (1|s) + (1|d) + (1|dept:service)` (ML; AMD, supernodal),
a 2000x2000 random crossing `y ~ 1 + (1|a) + (1|b)` (ML; METIS, supernodal) and
InstEval `y ~ service + (1|s) + (service|d)` (REML; METIS, supernodal): lFormula
arrays, every devfun call, fit and R's final CHOLMOD factor (type, perm, every
slot incl. L@x) bitwise equal to genuine R (`tests/test_large.py`, fixtures
`large/`, data `tests/data/*.csv.gz`).
- **R1** OpenBLAS's thread count changes R's own bits on supernodal models (L@x;
  theta at 1 vs 128 threads); R and we agree at 1, 4, 128. Fixtures and tests pin
  1 thread (generator requires OPENBLAS_NUM_THREADS=1; test sets it at run time).
  The package does not set threads (R does not).
- **R2** large arrays as md5 of R's bytes; data as gzip CSV (mtime 0, reproducible).
- **R3** pytest marker `slow` (registered, not skipped: default suite ~38 s).
- METIS does not use R's RNG (GKlib MT seeded 4321 per call; `gk_RandomPermute`,
  the only shim user, has no call site): `make test-metis-rng`; ESCALATION_R.
- C API `LME4_ERR_RUNTIME` run vs genuine R errors ("Downdated VtV is not positive
  definite" from lmer with a duplicated X column kept; "logic error in
  updateLamtUt" from merPredDCreate): `tests/test_large_errors.py`.
- Performance (1 thread): InstEval R 3.7 s, ours 5.9 s (78% in the C devfun, which
  factorizes L twice per call as upstream); 128 threads ~2x slower for both.
```

## Pitfalls

```
## 77. A multithreaded BLAS changes the bits with its thread count

Supernodal CHOLMOD calls dsyrk/dgemm/dtrsm/dpotrf; OpenBLAS's results differ
between 1, 4 and 128 threads, in R too (InstEval: theta differs, 1 vs 128).
**Check:** pin `OPENBLAS_NUM_THREADS` when generating a fixture and when testing.

## 78. `round()` makes -0, CSV drops it, `identical()` hides it

`round(-0.3)` is `-0`; `write.csv` writes `0`; `identical(-0, 0)` is TRUE.
**Check:** `identical(x, back, num.eq = FALSE)` for a bitwise round trip.

## 79. A comment saying "uses R's RNG" may describe dead code

METIS's only R-RNG call site (`gk_RandomPermute`) is never called.
**Check:** find call sites in the built object (`objdump -dr` relocations), then
test behaviour (advance the RNG between two calls).

## 80. lme4 errors can come from building `pp`, not from devfun

A rank-deficient X kept with `check.rankX = "ignore"` fails in
`merPredD$initializePtr` (updateDecomp), before any devfun call.
**Check:** the R call stack at the error (`withCallingHandlers` + `sys.calls()`).
```

## ROADMAP status

WP-HARD (Track R):

- done: `LME4_ERR_RUNTIME` path; METIS RNG (analysed, matches R, escalated for
  text/shim); large-model timing vs R; supernodal + METIS bitwise.
- not done: CHOLMOD error-handler parity (D6 open), thread-safety of the trace
  hook.
