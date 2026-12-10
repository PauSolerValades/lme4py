# lme4python

A standalone Python port of a large subset of R's [`lme4`](https://cran.r-project.org/package=lme4)
(mixed-effects models) that is **bit-for-bit identical to R** — no R installation required.

The C++ core of lme4 is ported and statically linked (against vendored SuiteSparse/CHOLMOD
and Eigen), the R glue is ported to Python, and every quantity is graded against fixtures
recorded from genuine R runs. The goal is not "close to R": it is **the same doubles**.

```python
import lme4python as lme4

data = {"Reaction": [...], "Days": [...], "Subject": [...]}
m = lme4.lmer("Reaction ~ Days + (Days | Subject)", data)
print(lme4.fixef(m), lme4.getME(m, "theta"))
```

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
pip install lme4python          # Linux x86_64 wheel, bundles the C core and its BLAS
```

Requires Python ≥ 3.10. Dependencies: `numpy` and `nlopt==2.11.0`.
From source you also need [Zig](https://ziglang.org/) ≥ 0.17.1 (`pip install ziglang==0.17.1`);
`pip` picks it up automatically:

```bash
pip install --no-binary lme4python lme4python
```

## Quickstart

```python
import lme4python as lme4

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
from lme4python import plots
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

## Status

Ported and verified: the whole `lmer`/`glmer`/`glmer.nb`/`nlmer` surface described above.
Not planned unless asked for: `deriv()` porting, R's unimplemented `nlmer` features,
macOS/Windows wheels. Bug reports that show a difference from R are the most useful thing you
can send; please include R's version, your lme4 version, and the exact call.
