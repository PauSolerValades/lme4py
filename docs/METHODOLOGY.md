# How this port was made, and the rules that made it work

This is the method, not the changelog. It is here so that (a) anyone can check our claims,
(b) anyone extending the port does it the same way, and (c) the judgement calls are visible
instead of buried in commits.

Design decisions are logged as `D<n>` in [`DESIGN.md`](DESIGN.md); owner-side questions that
stopped the work are `E<n>` in [`ESCALATIONS.md`](ESCALATIONS.md). Both are referenced below.

---

## 1. One rule: R is the oracle

R's `lme4` is the source of truth. We never treat "our code matches the R code" as evidence:
a faithful translation of a bug is still a bug, and a translation error looks exactly like a
translation success. **Evidence means a fixture recorded from a genuine R run, compared with
an explicit tolerance.**

That has three consequences we enforced everywhere:

1. **Fixtures are recorded, never derived.** Every number in `tests/fixtures/` came out of R
   (`tools/gen_fixture_*.R`). We do not compute an expected value "the same way R would".
   Where R's own panel functions compute something at draw time (e.g. the spline curves in
   `xyplot(profile)`), the generator instruments R's drawing primitives and records what R
   actually drew, rather than re-deriving it.
2. **Full precision, byte-reproducible.** Doubles are written with `%.17g` (exact round-trip);
   arrays as raw little-endian doubles/integers (D8). Running a generator twice must give
   identical bytes, and that is checked.
3. **The oracle is pinned.** `lme4 2.1-0` on `R 4.5.3`, with the dependency versions in the
   README. Every generator starts with `stopifnot(packageVersion("lme4") == "2.1.0")`, so a
   stale library can fail loudly instead of quietly producing different fixtures. (We learned
   this the hard way: the project started on 2.0-6 and migrated with Track M1, after which
   conda's record for `r-lme4` was pinned so an update cannot silently overwrite the oracle.)

## 2. Grade in bits; tolerate only with a demonstrated external cause

* The default comparison is **exact bit equality**, in text (byte equality) as well as numbers.
* A tolerance is allowed only when the difference is caused by something *outside* the port —
  a different BLAS binary, a different CPU kernel — and only after **measuring** the maximum
  and setting the tolerance at least 10× above it. `tests/blas_tolerance.py` is the single
  place where this is allowed, and it applies **only** when the loaded BLAS is the wheel's
  scipy-openblas32 (E6, E9). The development build, which uses the same OpenBLAS as R, must
  stay bitwise, so every tolerance is paired with a bitwise check on that build.
* **Every mechanism gets a control**: a deliberate perturbation that must make its test fail.
  Controls are compared **strictly** (bits), because their whole point is to prove the test
  can see a 1-ulp change. When we first added wheel tolerances for plot coordinates, three
  controls silently stopped detecting their perturbation — the controls caught our own fix.
* A passing test that asserts nothing, a `try` that swallows, or a comparison against an
  empty array all look like success. We treated those as failures to be fixed.

## 3. Port verbatim, and record every deviation

* Ported C++ and R files keep upstream's structure, names and operation order. Where we must
  change something (drop an R API call, replace `SEXP` with a struct), the change is listed at
  the top of the file, in a numbered list, so the next reader can diff it mentally.
* Operation order is not cosmetic: `crossprod` vs `tcrossprod`, `Eigen`'s `squaredNorm` vs a
  numpy sum, `plogis` vs `exp(x)/(1+exp(x))` — each of these produced a 1-ulp difference that
  then propagated through an optimiser. The rule is: **where R goes through a library, go
  through the same library the same way.** Two real bugs came from breaking it: Zig's bundled
  musl `exp`/`log` displacing glibc's in a debug build (fixed by never bundling compiler-rt and
  letting UB checks trap), and a numpy sum standing in for the core's stored `d_wrss` (E11-era
  fix in the Gamma path).
* No "improvements": no reordering for speed, no extra options, no reformatting. Speed comes
  only where it is provably bit-identical (e.g. vectorising R's `pow`/`sqrt` inside the
  closure ports, checked first for identical bits).

## 4. One step at a time, verified by running it

* A step is one thing that works on its own, with a real input and a read-back real output.
  Build it, run it, then start the next one.
* "It compiles" and "it looks right" are not a run. Neither is a test suite that only proves
  the process started: feed the shape of input the real caller sends.
* Never build step 2 on an unverified step 1. When three things are in flight, a failure has
  three possible causes.
* Claims about the environment get measured, not assumed. Two examples: `vendor_eigen.sh` was
  reported "broken" and was in fact fine (the 404 was elsewhere), and a "stale `.so`" once made
  a run look wrong when the build was simply not the one being loaded.

## 5. Workers propose; the orchestrator re-derives

Most of the code was written by parallel worker agents against a written brief
(`docs/tracks/TRACK_*.md`) with strict rules: `src/`, `vendor/`, `build.zig`, `DESIGN.md` and
existing fixtures are **read-only** unless the brief grants an exception; every deviation goes
through `ESCALATION_<X>.md` instead of being decided silently; notes end with ready-to-paste
DESIGN/pitfall/ROADMAP blocks; pyflakes and the import check must be clean.

Nothing a worker says is taken on trust. For every track the orchestrator:

1. re-runs the C tests and the whole Python suite (all three build modes: debug, safe, fast);
2. **re-generates the fixtures** and requires zero changed bytes;
3. greps for unauthorised tolerances, `xfail`s and weakened assertions, and diffs the
   read-only paths;
4. **re-creates evidence independently**, on a model the track never saw (e.g. a link that
   had just been added, an intercept-only GLMM, a self-starting model outside its fixtures),
   against a live R run;
5. checks a fresh clone (`git clone` → `zig build` → pytest), so nothing depends on local
   untracked state.

Three of those passes found real problems: a 1e-12 tolerance quietly covering a genuinely
wrong root cause (the Gamma `sigma`), a bitwise claim whose evidence was never committed (the
`plogis` comparison), and a fatal error being swallowed because our exception taxonomy had been
flattened.

## 6. Where the work stopped for a human

These are the points where the port hit something that a rule, a licence, or a user-visible
consequence made an owner decision — not something an agent should have decided quietly.

| id | question | outcome |
|---|---|---|
| D1–D3 | How do R `matrix`, `formula` and named `list` map to Python? | `ndarray`, formula string, dataclass/dict (D1–D3) |
| D4 | Vendored Eigen/SuiteSparse, versions | pinned to what R's build used |
| D6 | Interprocess shape | a C ABI mirroring R's `.Call` layer, optimiser in Python |
| D7 | Licence | GPL-2.0-or-later, as lme4 |
| E1 | `y ~ 0 + (1\|g)` reads an uninitialised member **in R itself** | initialised to 0; reported upstream (draft in `docs/upstream/`) |
| E2 | `subset=` integer indices: R 1-based or Python 0-based | Python 0-based |
| E3 | Should accessors add R's names to arrays? | keep `ndarray` (names would reverse D11) |
| E4 | Unused R-RNG shim: delete or trap? | tripwire that aborts if ever called |
| E5 | CHOLMOD has no error handler under our ABI | we install R's, errors become `LME4_ERR_RUNTIME` |
| E6 | Wheels can't use R's OpenBLAS | measured tolerances on wheels only; dev stays bitwise |
| **E7** | R's `profile()` silently corrupts the fit's `Lambdat` (`ranef` then returns 0) | **we keep the values, not the corruption**; every profile/confint number is R's; upstream draft written |
| E8 | Ship lme4's 326k-number `GQN` quadrature table? | ship it (0.6 MB compressed); build-time regeneration attempted, failed bitwise, documented |
| E9 | `lmList` on wheels | E6's rule extended, measured |
| **E10** | R evaluates `cloglog`/`sqrt`/`1/mu²` links through R closures our C core cannot call | **family/link callbacks** in the C ABI, the same mechanism R uses, rather than 3 bespoke C++ link classes |
| **E11** | We had flattened lme4's three error classes into one | **restore R's taxonomy** (fatal `Rcpp::stop`, `invalid_argument`, retryable `runtime_error`), so fatal errors stop being retried and become the right Python exception |
| D34 | Should the library ship plots, and how? | plot **data** functions (bitwise) + thin optional matplotlib renderers; matplotlib is not a dependency |
| D39 | `nlmer` needs R's `deriv()`/closures for models | **callback** into Python + the 10 self-starting models ported; `deriv()` not ported |
| build modes | Do debug/safe/fast all have to be bitwise? | yes — which exposed a 1-ulp `exp` from Zig's compiler-rt |

Two of these (E7, E11) are the kind that matter most: they are places where being *faithful*
and being *correct* pull in opposite directions, or where a shortcut taken early (flatten the
error types; copy R's aliasing bug) would have been invisible without a decision record.

## 7. Lessons that cost us time (and are now rules)

* **A documented cause can still be wrong.** A 1–2 ulp `sigma` drift on the Gamma fit was
  attributed to R's BLAS and covered by a 1e-4 tolerance. It was our own numpy summation order
  standing in for the core's stored `wrss`. The fix made it bitwise; the tolerance went away.
  Rule: a tolerance is a last resort, and its stated cause must be *demonstrated*, not
  plausible.
* **Evidence must be rerunnable.** The `plogis` fix rested on a 60,001-point comparison that
  lived only in a worker's head. We turned it into a 4,493-value R fixture and a C test
  (`zig build test-nmath`), which then immediately caught the next suspicious port.
* **Filters hide things.** A test helper stripped R's `Data: <name>` line before comparing, so
  for many tracks nobody noticed the line was never implemented. It is now a documented
  decision (H6) rather than an accidental gap.
* **A passing run is not a correct run.** We check against live R on models outside the
  fixtures precisely because fixture-shaped success is the easiest kind to fake.
* **Parallelism has a cost.** Measured twice: a single worker on a heavily throttled
  deployment was productive for **21%** of its wall clock (29 of 37 minutes lost to
  rate-limit waits), and three workers run in parallel against one Claude plan each hit
  **44** rate-limit waits. The same kind of track finished in ~40 minutes unthrottled.
  Tracks are now run one at a time, and the tool reports a worker's productive share so the
  problem is visible instead of looking like slow work.
* **Sequence your file writes and commits.** Writing a brief and committing it in the same
  breath raced twice; it silently committed nothing.

## 8. What we deliberately did not do

* **No R at runtime.** R is a development-time oracle only.
* **No `deriv()` port.** R's symbolic differentiator is ~1000 lines of C that also generates
  code. Custom models are Python callables returning (value, gradient) (D39).
* **No R-broken features.** R's own `nlmer` rejects `nAGQ > 1`, `predict(newdata=)`,
  `simulate`, `profile` and `bootMer`; we reproduce the error message, we do not invent
  behaviour R does not have.
* **No pixel comparisons.** R's plots are lattice; matplotlib's pixels are not portable.
  Plots are graded on the data R's plot objects hold, at draw time.
* **No native `-mcpu`/FMA build.** It would be faster and would stop being bitwise with R's
  gcc build (D28).

## 9. Adding a feature

1. Decide the R behaviour you are matching; if the representation is ambiguous, write a
   DESIGN entry with the options before writing code.
2. Write a generator that records R's output for it, at full precision, and add the version
   guard. Run it twice; bytes must match.
3. Port the code as close to upstream as possible; log deviations at the top of the file.
4. Compare bits. If a tolerance seems necessary, stop and find the cause first; if the cause is
   external and measurable, add it to `tests/blas_tolerance.py` with the measurement.
5. Add a control that makes the test fail.
6. Re-generate every fixture (nothing may move), run all three build modes, and check a fresh
   clone.
7. If a human decision was involved, it belongs in `ESCALATIONS.md`, with its evidence.
