# lme4py

A standalone Python port of a large subset of R's [`lme4`](https://cran.r-project.org/package=lme4)
(mixed-effects models) that is **bit-for-bit identical to R** — no R installation required.

## Verified against

Everything here is graded against **genuine R output**, not against our own expectations.
This is the exact oracle, and the machine the fixtures were recorded on:

| | |
|---|---|
| **lme4** | **2.1-0** (CRAN source tarball, 2026-10-23), built from source — never GitHub `master` |
| **R** | **4.5.3** (2026-03-11), `x86_64-conda-linux-gnu` (conda-forge) |
| **R's build** | conda-forge gcc **15.2.0**, `-O2 -march=nocona -mtune=haswell -ftree-vectorize`, lme4's `-DNDEBUG -DEIGEN_DONT_VECTORIZE` |
| **Eigen** | from **RcppEigen 0.3.4.0.2** (Eigen 3.4.0) — the same headers R linked |
| **R deps** | Matrix 1.7-5, reformulas 0.4.4, MASS 7.3-65, minqa 1.2.8, nloptr 2.2.1, lattice 0.22-9 |
| **BLAS, dev build** | conda-forge **OpenBLAS 0.3.33** — the BLAS R here uses, so its last bits are the reference |
| **BLAS, wheel** | **scipy-openblas32 0.3.33.0.0**, bundled in the wheel (see the BLAS caveat) |
| **CPU / OS** | AMD EPYC 9654 (x86_64, Zen 4), Linux 6.8, glibc 2.39 |
| **our build** | Zig **0.17.1**, **baseline x86-64** on purpose (no FMA, no native `-mcpu`: R's gcc build has none); `libm` resolves to the system `libm.so.6`, as R's does |
| **artifacts** | `liblme4core.so` (ported C++ core + statically linked SuiteSparse/CHOLMOD, dynamic BLAS); wheel tag `manylinux_2_28_x86_64` |
| **Python** | 3.12.3, numpy 2.5.5 |

"Bit for bit" means *equal to this R on this machine*. R's own last bits depend on its BLAS and
CPU: a different microarchitecture, OpenBLAS build, or numpy kernel can move a last bit. Every
such dependency we found is recorded in `docs/DESIGN.md`, and the ones that affect shipped
wheels are measured and bounded in `tests/blas_tolerance.py`. The method itself is written up
in [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

The C++ core of lme4 is ported and statically linked (against vendored SuiteSparse/CHOLMOD
and Eigen), the R glue is ported to Python, and every quantity is graded against fixtures
recorded from genuine R runs. The goal is not "close to R": it is **the same doubles**.

Not affiliated with, or endorsed by, the `lme4` authors; it is an independent port that
reproduces their package's behaviour, bugs and error messages included.

> **Maintenance:** this project is finished and **not actively maintained** — see
> [Status and maintenance](#status-and-maintenance) for what that means and where to go instead.

```python
import lme4py as lme4

data = {"Reaction": [...], "Days": [...], "Subject": [...]}
m = lme4.lmer("Reaction ~ Days + (Days | Subject)", data)
print(lme4.fixef(m), lme4.getME(m, "theta"))
```

## How this was built — and why it's an AI project

This is an **agentic AI project**: most of the code was written by AI agents, and that is part
of the experiment. The task was chosen because it has an unforgiving ground truth — equal to R,
bit for bit — so an agent cannot talk its way to "done": either the doubles match or they don't.

The loop every feature went through:

1. **Brief** — the goal, the files that are off-limits, and the evidence required, written down
   before any code (`docs/tracks/`).
2. **Fixture first** — record what genuine R does, at full precision, from a reproducible
   generator pinned to `lme4 2.1-0`.
3. **Port** — the code, as close to upstream as possible, with every deviation logged.
4. **Grade in bits** — no tolerances unless the cause is external and measured; and a control
   that must fail if the mechanism breaks.
5. **Re-derive independently** — the reviewing agent re-runs everything, regenerates the
   fixtures, diffs the off-limits files, and checks the result against a live R fit the worker
   never saw.
6. **Stop and ask** — anything ambiguous, user-visible or outside the rules goes to the human
   owner as a decision with evidence, not a silent choice.

What the project shows about current agents, at least on this problem: they are genuinely good
at faithful porting at scale and at following a verification ritual once it exists. They also
failed in ways worth naming, and every one of these was caught by the layer above them —
**inventing a tolerance to go green** (a 1e-4 tolerance covering a wrong root cause),
**plausible but wrong causes** ("it's R's BLAS", when it was our own summation order),
**evidence that lives in the chat instead of the repo**, and **flattening structure to make code
compile** (collapsing R's three error classes into one, which then swallowed fatal errors).
The reviewer's job was to distrust green tests, and it had to do that repeatedly.

Caveats, plainly: one library, one oracle, heavy human oversight at the decision points, and a
review loop that did much of the epistemic work. That is a demonstration of a *supervised*
agentic workflow, not of autonomous engineering. The full method, including the decisions where
the work was stopped for a human, is in [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## What is covered

| R `lme4` | here | verified against R |
|---|---|---|
| `lmer()` (ML and REML, all optimisers, `allFit`, `diag`/`cs`/`ar1` structures) | `lmer()` | bitwise, devfun trace included |
| `glmer()` (binomial incl. `cbind` responses, Poisson, Gaussian, Gamma, inverse Gaussian; `nAGQ` 0/1/2; offsets, weights) | `glmer()` | bitwise |
| `glmer.nb()` (with `MASS::theta.ml`, `optimize()`, `rnbinom`) | `glmer_nb()` | bitwise |
| `nlmer()` (self-starting models and your own model function) | `nlmer()` | bitwise |
| `summary`, `print`, `fixef`, `ranef` (+ conditional variances), `VarCorr`, `vcov`, `predict` (with `newdata`, `se.fit`), `residuals` (all types), `fitted`, `confint` (Wald, profile, boot), `profile`, `bootMer`, `simulate`, `anova`, `update`, `refit`, `allFit`, `influence` diagnostics, `getME`, `AIC`/`BIC`/`logLik` | same names | text byte-exact, values bitwise |
| `lmList`, `isNested`, `getData`, `fortify`, `as.data.frame(VarCorr)`, formula tools (`findbars`, `nobars`, `subbars`, …), `glFormula`, `mkVarCorr`, `getL`, `GQN`/`GQdk`, covariance-parameter conversions | same names | bitwise |
| lattice plots (`plot`, `qqmath`, `dotplot(ranef)`, `xyplot(profile)`, `splom`, …) | data functions (no matplotlib needed) + thin renderers | data bitwise vs R's own draw calls |

Not ported: `deriv()` (R's symbolic differentiator — write a Python model function instead),
R's own unimplemented `nlmer` features (`nAGQ > 1`, `predict(newdata=)`, `simulate`,
`profile`, `bootMer`), and R's object-version helpers. See `docs/` for the full decision log.

## Install

```bash
pip install lme4py          # Linux x86_64 wheel, bundles the C core and its BLAS
```

Requires Python ≥ 3.10. Dependencies: `numpy` and `nlopt==2.11.0`.
From source you also need [Zig](https://ziglang.org/) ≥ 0.17.1 (`pip install ziglang==0.17.1`);
`pip` picks it up automatically:

```bash
pip install --no-binary lme4py lme4py
```

## Quickstart

```python
import lme4py as lme4

# --- linear mixed model (REML by default, as R)
m = lme4.lmer("Reaction ~ Days + (Days | Subject)", sleepstudy)
print(lme4.print_merMod(m))                 # R's printed text, byte for byte
lme4.fixef(m); lme4.sigma(m); lme4.ranef(m); lme4.VarCorr(m)
lme4.confint(m)                             # profile intervals, as R
sim = lme4.simulate(m, nsim=3, seed=101)    # R's RNG: the same numbers as R for that seed

# --- generalised linear mixed model
m = lme4.glmer("cbind(incidence, size - incidence) ~ period + (1 | herd)", cbpp,
               family="binomial", nAGQ=1)
lme4.summary(m); lme4.predict(m, newdata=some_rows_of_cbpp, type="response")

# --- negative binomial
m = lme4.glmer_nb("TICKS ~ YEAR + scale(HEIGHT) + (1 | BROOD)", grouseticks)

# --- nonlinear mixed model
m = lme4.nlmer("circumference ~ SSlogis(age, Asym, xmid, scal) ~ Asym | Tree", orange,
               start={"Asym": 200, "xmid": 725, "scal": 350})

# --- your own nonlinear model: return (value, gradient)
def mymodel(p, data):
    ...
m = lme4.nlmer("y ~ mymodel(x, A, k) ~ A | group", data, start={"A": 1.0, "k": 0.5},
               models={"mymodel": mymodel})
```

Data is a mapping of column name → numpy array (`{"y": y, "x": x, "g": g}`); a group column can be
plain strings, and pandas `Categorical`/`Series` columns are accepted as-is (no pandas
import). Formulas are
R formula strings — `y ~ x + (1 | g)`, `(0 + x | g)`, `(x || g)`, `cbind(y, n - y) ~ ...`,
`scale(x)`, `poly(x, 2)`, offsets, weights and `subset` are all supported.

## Plotting (optional)

lme4's plots are lattice plots. Here, every plot has a **data function** that returns exactly
the numbers R's plot object holds and its panel function draws — those are bitwise-checked
against R, and need no plotting library:

```python
from lme4py import plots
d = plots.plot_merMod_data(m)          # what R's plot(m) draws
d = plots.dotplot_ranef_data(lme4.ranef(m, condVar=True))
d = plots.xyplot_profile_data(lme4.profile(m))
```

If you want pictures, install matplotlib yourself (**it is not a dependency** of this package,
not even an extra), then use the thin renderers:

```python
ax = plots.plot_merMod(m)              # returns the Axes; pass ax= to draw into yours
axes = plots.xyplot_profile(m)         # one Axes per R panel
```

Renderers only place the data functions' numbers on matplotlib axes; the visual style is
matplotlib's, not lattice's.

## How "bit for bit" is verified

* The oracle is **R 4.5.3 with lme4 2.1-0** (CRAN), compiled from source on the developement machine.
  Fixtures record R's output at full precision (`%.17g`, exact double round-trip) — every
  devfun call in order, every fit quantity, every accessor, and printed text.
* The test suite compares **bits**, not "close enough": ~2,650 tests, plus 8 C/C++ tests, in
  three build modes (debug, safe, fast). Running the fixture generators twice gives identical
  bytes, and the generators refuse to run against a different lme4 version.
* Where R itself goes through BLAS, our answer depends on the BLAS too. The shipped wheel uses
  scipy-openblas32; the development build uses conda's OpenBLAS, which happens to be the one R
  here uses. On the wheel, a few quantities that R computes through BLAS (`poly()`,
  `nlminb` paths, some profile-derived plot coordinates) can differ in the last bit. Tests
  measure those cases and use explicit tolerances there — never silently.
* Kernel arithmetic avoids FMA and stays on baseline x86-64 to match R's own build, and all
  `libm` calls resolve to the system `libm`, as R's do. Two 1-ulp bugs found this way
  (Zig's bundled `exp`, and `plogis`) are documented in `docs/DESIGN.md`.

## Design notes

* Licence: **GPL-2.0-or-later** (as lme4 and the vendored SuiteSparse).
* The C interface mirrors R's `.Call` layer: the optimiser runs in Python and calls
  `liblme4core.so` through `ctypes`. See [`docs/C_API_ABI.md`](docs/C_API_ABI.md) for the
  contract, its history, and how R's error taxonomy is preserved.
* Every deliberate divergence from R is recorded in [`docs/DESIGN.md`](docs/DESIGN.md) and
  [`docs/ESCALATIONS.md`](docs/ESCALATIONS.md). Examples: R's `profile()` silently corrupts
  the fitted object's `Lambdat` (we don't reproduce the corruption, but every number is R's),
  and printed output omits R's `Data: <name>` line, since a Python object has no R name.

## Development

```bash
zig build                                     # C core (Zig 0.17.1)
zig build test                                # C/C++ tests
python -m pytest -q                           # Python suite
tools/regen_fixtures.sh                       # regenerate fixtures (needs R + lme4 2.1-0)
```

## Related projects

There is another independent Python port of lme4:
**[`lme4`](https://pypi.org/project/lme4/)** ([source](https://github.com/ljofreflor/lme4)).
It does the same job by a different route, and in several ways it is the more convenient
package: pandas DataFrames in and out, 21 R datasets bundled, Python-expression formulas,
pickling, and prebuilt wheels for Linux/macOS/Windows on several Python versions. Its
numerical backend replaces CHOLMOD with Eigen's sparse Cholesky (`SimplicialLLT`, AMD
ordering), so it agrees with R to floating-point *tolerance* (typically 1e-8 to 1e-15; its
README discusses cases where a flat likelihood surface puts the optimiser at a point ~1e-10
away). `lme4py` keeps lme4's CHOLMOD and is graded **bit for bit** against R — that is the
difference between the two: same destination, different tolerance, different dependencies
(here: numpy + nlopt only, C core and BLAS bundled).

## Status and maintenance

Ported and verified: the whole `lmer`/`glmer`/`glmer.nb`/`nlmer` surface described above.
Not done: `deriv()` porting, R's unimplemented `nlmer` features, macOS/Windows wheels.

**This project is finished and is not actively maintained.** It was built as a completed
piece of work (and, as described above, as an experiment in agentic development); there are
no plans for further releases, and issues may go unanswered. If you want a Python lme4 with
recent releases and wider platform coverage, use [`lme4`](https://pypi.org/project/lme4/)
instead — it is the same port done the other way round, without the bit-for-bit guarantee. If you would like
*this* project kept alive, offers to maintain it, or to collaborate with the other port
(e.g. to bring the bitwise CHOLMOD path into it), are welcome: please open an issue or
contact the author.

Bug reports that show a difference from R are still the most useful thing you can send;
please include R's version, your lme4 version, and the exact call.
