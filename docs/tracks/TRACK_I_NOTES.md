Tests: `/tmp/lme4venv/bin/python -m pytest -q tests/test_fixed_formula.py` (all suites: `/tmp/lme4venv/bin/python -m pytest -q`, `make test`)

> Integrated into DESIGN (D12-D14), pitfalls 36+ and ROADMAP after merge;
> DESIGN entries are authoritative.
Repro: `PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_fixed.R`

# Track I notes — WP-FIX: fixed-effects formula breadth

**First: one escalation.** `docs/tracks/ESCALATION_I.md` — models with no fixed
effects (`y ~ 0 + (1|g)`, p = 0): lme4's C++ leaves `ldRX2` uninitialized (R's
own `devcomp` shows ~1e-310 garbage; ours showed `7e-292` and once ASCII text).
The ML trace/fit match R bitwise when allowed; we raise `NotImplementedError`
until the owner picks an option (recommended: initialize `d_ldRX2 = 0` in the core).

## Results (evidence)

All WP-FIX items 1–7 are done. 39 genuine-R cases (`tests/fixtures/fixed/<case>/`,
table in its README), each checked by `tests/test_fixed_formula.py`:

- `lFormula`: `X` bitwise (values, column names, order), `y` bitwise + R's type
  (integer vs double), `offset` bitwise, `theta0`, and the `lFormula` warnings
  (`checkScaleX`) as R's.
- ML `lmer()`: every devfun call (theta, deviance, phase) bitwise, fit bitwise
  (fixef + names, theta, sigma, logLik, deviance, optinfo incl. derivs).
- REML `lmer()` (default): fixef, theta, sigma, REMLcrit bitwise.
- `terms.txt`: R's `terms()` for 40 formulas (labels, intercept, response,
  variables, factor matrix, order, offsets); `deparse.txt`: 17 expressions;
  `contr_poly/`: `contr.poly(n)`, n = 2..12, bitwise.

Run: `/tmp/lme4venv/bin/python -m pytest -q` -> `445 passed`; `make test` -> `PASS`;
the generator run twice gives identical bytes (md5 of all 616+ files compared).

Features (case names in parentheses):
1. interactions `*`, `:`, `^`, `/`, `%in%`, numeric x factor, factor x factor
   (`interact_*`, `nest_slash`, `nest_in`); R's term ordering by degree, variable
   order by first appearance, TermCode (indicator coding when a margin is absent).
2. `0 +`, `- 1`, term subtraction (`zero_plus`, `minus_one`, `subtract`,
   `ordered_nointercept`: first factor coded by indicators, as model.c).
3. `I()`, `+ - * / ^`, unary `-`, comparisons, `&`, `!`, factor/character `==`/`!=`,
   R integer arithmetic, `log` (1–2 args, `base =`), `log10`, `log2`, `log1p`, `exp`,
   `expm1`, `sqrt`, `abs`, `pi`, `T`/`F`, `factor()`, `as.factor()`, `ordered()`;
   transformed responses (`log_response`, `sqrt_response_int`, `int_arith`).
4. `poly(x, k)` orthogonal (LINPACK QR, R's BLAS), `poly(x, k, raw = TRUE)`,
   `poly(x, degree = k)`, `scale(x)` (`poly2`, `poly3_raw`, `poly_cake`, `scale`).
5. ordered factors -> `contr.poly`; `contrasts=` argument (`lmer`, `lFormula`):
   `contr.treatment/sum/helmert/SAS/poly` or a numeric matrix; explicit levels via
   a duck-typed Categorical, unused levels dropped (`ordered_*`, `contr_*`,
   `explicit_levels`, `factor_fn`).
6. `.` (`dot`), `offset()` terms passed to the response module (`offset`).
7. logical columns and logical expressions, coded as R's `factor(x, levels =
   c(FALSE, TRUE))` -> `xTRUE` (`logical_col`, `logical_expr`, `logic_ops`,
   `factor_compare`, `misc_fns`).

Controls (each passes only because the check fails when the mechanism is wrong):
default instead of `contr.sum` contrasts; ordered factor given as strings;
`temp:recipe` vs `recipe:temp` (names); TermCode forced to 1; terms not sorted by
degree (labels differ; `^2` case becomes rank deficient); numpy `dot` / `norm`
instead of R's BLAS in the QR (poly, contr.poly differ); `2L` kept in labels;
offset dropped (call 0 differs); explicit levels dropped (baseline moves); logical
labels; plus Track F's `test_control_treatment_contrasts` still passes.
Unsupported features raise `NotImplementedError` naming them (unknown functions,
`%%`, multi-variable `poly`, `scale(center=)`, backquotes, `[`, `.` with `||`,
matrix responses, bars not joined by `+`, unknown contrast names, p = 0).

## Findings

- **F-I1 R's QR depends on its BLAS.** `qr(LAPACK = FALSE)` (dqrdc2) and `qr.qy`
  (dqrsl) call `dnrm2`/`ddot`/`daxpy`/`dscal` from OpenBLAS; with numpy's norm
  or dot, `poly()`/`contr.poly` differ in the last bits (controls). We call the
  same OpenBLAS through ctypes (`linpack.py`); the Fortran's scalar code has no
  FMA in R's `libR.so` (objdump). The port also replaces Track F's numpy-based
  `dqrdc2_rank` shortcut (F6): rank is now R's to the bit.
- **F-I2 lme4 reads every `|` as a bar**, even inside `I(a | b)`: R stops in
  mkReTrms ("couldn't evaluate grouping factor ..."). Our `nobars` port would
  have dropped such a term silently; we raise a `ValueError` saying why. A bar
  not joined by top-level `+` (`x + (1|g) - 1`) is invisible to
  `parse_formula`'s split and would have been lost: now `NotImplementedError`.
- **F-I3 term labels drop `L`:** model.c names variables with `deparse1line`
  (SIMPLEDEPARSE), so `I(n * 2L)` is the column `I(n * 2)`; model-frame names
  (deparse2) keep `2L`.
- **F-I4 p = 0:** see the escalation; lme4 bug (uninitialized `d_ldRX2`).
- **F-I5** `.` expands to the *model frame's* columns minus the response: with
  bars, the grouping factor becomes a fixed effect too (`Reaction ~ . + (1|Subject)`
  has 17 `Subject` columns), as R.
- numpy's vectorised `log`/`exp` and `np.mean` happened to agree with libm /
  R's long-double mean on these data (no control possible); we use libm per
  element (`math`) and R's long-double accumulations, as R does.

## DESIGN decisions taken (options -> choice)

- **I1 module layout.** Options: grow `modular.py`; new modules. Choice: new
  `lme4python/rformula.py` (R grammar subset parser, deparse, `terms.formula`,
  model-frame evaluation, `model.matrix`, contrasts, poly/scale, nobars/subbars/
  noSpecials) and `lme4python/linpack.py`; `modular.lFormula` calls
  `rformula.fixed_part` (keeps Track J's bar code untouched).
- **I2 explicit / ordered levels (D9 B2 "later").** Options: pandas dependency;
  duck typing; own Factor type. Choice: duck typing — a column with `categories`
  + `codes` (+ `ordered`) (pandas Categorical) or with `.cat` (pandas Series of
  category dtype) is R's factor with those levels (as.character'd), unused levels
  dropped as `model.frame(drop.unused.levels = TRUE)`; negative codes = NA ->
  `NotImplementedError`. Plain strings keep code-point order. Fixed part only:
  grouping factors in bars still use `np.asarray` (Track J / WP-DATA).
- **I3 BLAS from Python.** Options: numpy (not R's bits); C API entries (core
  change); ctypes into the OpenBLAS the core already links (dlsym through
  `liblme4core.so`'s dependencies). Choice: the last; no new dependency, but it
  ties the Python LINPACK to whatever BLAS the core links (packaging: BLAS discovery).
- **I4 `contrasts=`.** R's named list -> `dict` variable -> `"contr.*"` name or
  numeric matrix (`lmer(..., contrasts=)`, `lFormula(..., contrasts=)`, keyword
  at the end). Function objects not accepted; a matrix with < nlevels-1 columns
  (R completes it by QR) raises.
- **I5 `Formula`.** `response` = LHS text, `fixed` = text of the top-level
  non-bar `+` chunks; `parse_formula` no longer validates fixed terms (rformula
  does). `lFormula` runs the fixed part first (it also rejects hidden bars).
- **I6 offset.** `LFormula.offset` (None = R's NULL) -> `mkRespMod(offset=)`
  (`rep.int(0, N)` when None).
- **I7 values.** Model-frame values: numpy float64/int64/bool/object arrays,
  `RFactor(levels, codes, ordered, contrasts)`, `RMatrix(x, colnames)`; only
  scalar recycling; R integer overflow (NA) raises.

## Changed existing tests (why)

- `tests/test_glue_sleepstudy.py::test_wrong_shapes_raise`: removed
  `log(Days)`, `Days*Subject`, `0 + Days` (now supported); `log(Days)` now
  checked to raise R's `NA/NaN/Inf in foreign function call (arg 1)`.
- `tests/test_shapes.py::test_unsupported_shapes_raise`: removed the five
  fixed-part entries (`- 1`, `0 +`, `Days:Subject`, `log(Reaction)`, `offset()`).

## Not verified

- Real pandas objects (only duck-typed stand-ins; pandas is not installed).
- Categorical/logical columns as grouping factors or in random terms.
- `fitted`/`residuals` of a model with an offset vs R.
- `R_POW` with infinite/NaN/negative-base operands; integer `abs` in a case
  (collinear in our data); `%%`, `%/%` (not implemented).
- Character levels under a non-C locale (D9 B2 unchanged).
- Deparse line breaking (width.cutoff 500) and numbers with > 15 digits in labels.
- Speed: math functions and `poly` loop per element in Python; QR makes O(p^2)
  ctypes calls. Not timed on large data.

## Proposed doc changes

- AGENTS.md "Status": fixed part follows R's terms/model.matrix (Track I).
- `tests/fixtures/README.md`: add "`fixed/` (Track I): 39 fixed-part cases +
  terms/deparse/contr.poly facts; generator `tools/gen_fixture_fixed.R`; details in
  `fixed/README.md`".
- DESIGN D9 F4: logicals are supported in the fixed part (R's coding), still
  raise in random terms. D9 F6: shortcut removed (exact dqrdc2 with R's BLAS).

## DESIGN entry

### D9 update: fixed-effects formulas (Track I, WP-FIX)

`lme4python/rformula.py` ports what lme4 2.0-6 `mkFormula` does for the fixed
part: R grammar subset + `deparse`, `terms.formula` (model.c termsform),
model-frame evaluation (R arithmetic, libm, R's long-double sums),
`model.matrix` (model.c modelmatrix), contrasts (`contr.treatment/sum/helmert/
SAS/poly`, matrices), `poly`, `scale`, `offset()`, `.`, reformulas `nobars`/
`subbars`/`noSpecials`. `lme4python/linpack.py` ports LINPACK dqrdc2/dqrsl and
calls R's BLAS (OpenBLAS, via the core library's dependencies): needed for
bitwise `poly`/`contr.poly`; replaces F6. 39 R cases bitwise (X, trace, ML and
REML fits; `tests/test_fixed_formula.py`).
- **I2** explicit/ordered levels: duck-typed Categorical (`categories`, `codes`,
  `ordered`, or `.cat`), no pandas dependency; fixed part only.
- **I4** `contrasts=` on `lmer`/`lFormula`: dict variable -> `"contr.*"` or matrix.
- **I5/I6** `Formula.response`/`fixed` are text; `LFormula.offset` -> `mkRespMod`.
- p = 0 escalated (lme4 leaves `ldRX2` uninitialized; ESCALATION_I).

## Pitfalls

36. **R's LINPACK QR depends on the BLAS.** `qr()`/`qr.qy` call `dnrm2`/`ddot`;
    numpy's norm/dot give other last bits of `poly()` and `contr.poly`.
    **Check:** a numpy-BLAS control on a `poly` case must fail.
37. **Term labels drop the `L`.** `I(x * 2L)` names the column `I(x * 2)`
    (deparse1line), while the model frame calls it `I(x * 2L)`.
38. **Every `|` is an lme4 bar**, even inside `I()`; R then stops. A port of
    `nobars` alone silently drops such a term.
39. **A term's variable order is the formula's order of first appearance**
    (response included), not the order written in the term: `y ~ b:a + a`
    labels `b:a`, `y ~ a + a:b + b:a` has the one term `a:b`. **Check:** `terms()`
    labels vs R (`tests/fixtures/fixed/terms.txt`).
40. **A factor in an interaction is coded by indicators when its margin is
    absent** (`recipe:temp` -> 3 columns), and without an intercept the first
    factor gets all its levels (`contrasts = FALSE` is the identity, also for
    ordered factors). **Check:** column names vs R's `model.matrix`.
41. **Uninitialized memory in the oracle.** lme4's `ldRX2` for p = 0 is garbage
    in R too; never fixture it as a target.

## ROADMAP status

WP-FIX: items 1–7 ✅ (Track I). Also done from WP-DATA: item 5 (`contrasts=`
argument) ✅ and item 6 (explicit factor levels) ✅ for the fixed part only
(grouping factors still code-point). New: p = 0 models ⛔ (ESCALATION_I).
