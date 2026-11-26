# AGENTS.md — lme4python

## What this project is

A **standalone Python reimplementation of a subset of R's `lme4`** (mixed-effects
models). The end goal is a pip-installable package with **no runtime R
dependency**. It may depend on any Python/C++ libraries we choose (numpy is
already present; Eigen/SuiteSparse are candidates — see DESIGN decisions).

We are **not** writing a Python wrapper around R. We are porting the numerics and
reimplementing the surrounding glue in Python.

## Source of truth

R's `lme4` is the oracle. We do **not** translate R code into Python as a
correctness signal — a translation of R only tells us the translation matches R,
not that either is right.

The method is:

1. Run R `lme4` on a dataset/model.
2. Record the exact output quantities (to full precision) as a **fixture**.
3. Implement the Python side independently.
4. Grade Python against the fixture with an **explicit numeric tolerance**.

A passing test is: "Python output is within tolerance of a recorded R fixture."
Anything else ("looks the same", "compiles") is not evidence.

## Scope, one step at a time

- **Current slice:** `lmer` only, Gaussian response, formula
  `Reaction ~ Days + (Days|Subject)` on `sleepstudy`, fit by **ML (`REML=FALSE`)**.
- Do not add `glmer`, `nlmer`, REML, or weightings until the current slice passes.
  Build one vertical slice, verify it end-to-end, then widen.

## Verification rules (non-negotiable)

- Every function/branch added gets a real input and a read-back real output.
- Fixtures are stored to **full precision** (`%.15g`). Never round a fixture.
- Tolerances are explicit and per-quantity. Current contract:
  - `fixef`: relative `1e-4`
  - `theta`: relative `1e-4`
  - `sigma`: relative `1e-4`
  - `logLik`: absolute `1e-4`
- Running against the real R oracle requires R; that is a **development-time**
  step only and must not be a dependency of the shipped package.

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
- `lme4` 2.0.6 is installed in that R; `sleepstudy` fixture is stored in
  `tests/fixtures/` so tests do not need R.