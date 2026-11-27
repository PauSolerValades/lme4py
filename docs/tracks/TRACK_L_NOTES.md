Tests: `/tmp/lme4venv/bin/python -m pytest -q tests/test_predict.py` (all: `/tmp/lme4venv/bin/python -m pytest -q`, `make test`)

> Integrated into DESIGN, pitfalls and ROADMAP after merge;
> DESIGN entries are authoritative.
Repro: `PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_predict.R`

# Track L notes — WP-PRED: predict / simulate (incl. R's RNG)

No escalations.

## Results (evidence)

All three WP-PRED items are done; every check is bitwise (0 ulps) against a genuine
R call (lme4 2.0-6, Matrix 1.7-5, R 4.5.3). Fixtures `tests/fixtures/predict/`
(README there), generator reproducible (re-run: identical md5 of every file).

1. **predict** (`lme4python/prediction.py`): 29 `predict()` calls on 7 REML fits —
   sleepstudy `(Days|Subject)`, cake (fixed factor `recipe`), cake_ftemp
   (`factor(temp)`, an expression factor), penicillin (crossed), pastes (nested
   `batch/cask`), three_terms (`(Days|Subject) + (1|Subject:Half)`, 3 entries per
   observation), structured (`(1|Subject:Half) + cs(Days|Subject) + diag(1|Phase)`,
   singular fit). Covered: `re.form` NULL / NA / `~0` / sub-formulas incl. specials,
   `random.only`, `newdata` with factor levels missing from newdata (xlev kept),
   unseen levels with `allow.new.levels = TRUE` (incl. new nested combinations and
   new levels of every term), and 9 R error messages (new levels, `X %*% fixef`
   non-conformable for an unseen fixed level, `factor(temp)` new levels, simulate).
   Each fit is first checked bitwise (fixef, theta, sigma).
2. **simulate + R's RNG** (`lme4python/rrng.py`): `set.seed` state, `runif`, `rnorm`
   on 40 seeds x 700 values (crossing two MT regenerations), mixed call sequences
   of 11 different lengths with the final `.Random.seed`, `qnorm` on 1357 p values;
   21 `simulate()` calls on the 7 fits (nsim 1..5, `use.u` TRUE/FALSE, `re.form`,
   `newdata` with new levels), values + `attr(, "seed")` + row names.
3. **simulate(formula), mkDataTemplate, mkParsTemplate**: two de novo simulations
   (one-sided `~ Days + (Days|Subject)`; two-sided crossed with 12 levels per factor,
   theta given by name in another order), templates incl. `rfunc = rnorm` with
   arguments and `mkParsTemplate` without data; 3 setParams errors.

Controls (each shown to fail): one uniform per normal; a different LCG in
`set.seed`; a column-by-column sum instead of BLAS `dgemv` (differs from R on most
entries for p >= 3); `b %*% Zt` summed in reverse order (three_terms); sorted levels
instead of R's xlev order in `simulate(newdata=)` with new levels; theta not
reordered by name in `simulate(<formula>)`.

Run at the end: `pytest -q` -> `754 passed`; `make test` -> `PASS`;
`pyflakes lme4python/` -> no undefined names (only pre-existing unused-variable
notes in driver/rformat/rformula).

## Findings

- **`X %*% beta` is BLAS `dgemv`** (R 4.5.3 array.c `matprod`, matrix x vector without
  NaN), OpenBLAS kernel; called through the core library's BLAS as linpack.py does.
  A plain column sum differs in ~35% of entries (p = 5). numpy's `@` happened to
  agree here (same OpenBLAS) but is not R's documented path; we call dgemv.
- **Matrix products go to CHOLMOD**: `b %*% Zt` -> `R_sparse_matmult` ->
  `cholmod_sdmult(Zt, transpose = 1)` (per column `yj = 0; yj += a*x`, then
  `0 + 1*yj`); `t(Lambdat %*% Zt) %*% u` -> `cholmod_ssmult` (symbolic pattern kept,
  sums from 0 in B's row order; `modular._csc_matmul` already does this) then
  `cholmod_sdmult` non-transposed (sums over U's columns in order). No FMA (R's
  Matrix/CHOLMOD are generic x86-64 builds).
- **Level order with new levels**: R's `get.orig.levs` appends unseen levels after
  the fit's, in order of appearance; `mkBlist` drops unused; `%i%` orders
  interaction levels by (first factor's level, second's). This decides which
  normal draw goes to which level in `simulate(newdata=)`; for `predict` only the
  term order matters (per-observation sums). Ported in `_r_term_levels`; the Zt
  rows from `modular.mkReTrms` (sorted levels) are permuted to it.
- **Term order in newdata** follows `nl` *in newdata* (`rev(order(nl))`, ties
  reversed, pitfall 30): e.g. `diag(1|Phase)` comes first in `structured`; this
  decides R's error message (first factor with new levels) and sum order.
- **qnorm**: `norm_rand` (Inversion) only reaches p >= 2^-60, i.e. the AS 241
  branches r <= 27; the r > 27 asymptotic tail (R >= 4.3) is not ported (raises).
- `simulate(re.form = ~(1|Subject))` on `(Days|Subject)` conditions on the
  intercepts **and** simulates the whole `(Days|Subject)` term again (R's
  `update(. ~ . - (1|Subject))` removes nothing): ported as R does it.
- R's `character` newdata columns of a factor in the fit: `model.frame` keeps
  character columns as character, so `get.orig.levs` does not see them as factors
  and `model.matrix` takes the levels of *newdata* (silently wrong columns when
  newdata lacks a level). Our `str` columns are factors (D9/F4), so we keep the
  fit's levels — R's behaviour for factor columns (DESIGN L5).

## DESIGN decisions (options + choice)

- **L1 `re_form`**: R NULL / NA / `~0` / formula. Options: a sentinel `NA`
  object; `math.nan`; strings only. Choice: `None` = NULL, `math.nan` = NA (as
  TD2 maps R NA to nan), `"~0"`, or a formula string `"~(1|Subject)"`.
  `simulate`'s "missing" `use.u`/`re.form` = `use_u=None` / an internal sentinel.
- **L2 results**: `predict` returns a plain ndarray (as `fitted`, E2; R's names
  "1".."n" dropped).
- **L3 RNG state**: global, as R's `.Random.seed` (`rrng.set_seed`,
  `get_random_seed()` -> R's int32 vector, `set_random_seed`). Options: global vs
  a Generator object passed around. Global matches R (`simulate(seed=)` then
  `rnorm()` continues R's stream). Unseeded first use: OS entropy (R: time + pid;
  cannot match anyway). Only R's default kinds (MT / Inversion / Rejection).
- **L4 `simulate` result**: `SimFrame(columns: dict "sim_k" -> ndarray,
  row_names, seed)` = R's data.frame + `attr(, "seed")` (as RanefFrame, E1).
- **L5** a `str` column that was a factor in the fit keeps the fit's levels
  (xlev) in newdata; R's genuine `character` columns differ (see Findings).
- **L6 `mkDataTemplate`** returns grouping columns as int labels 1..nGrps (R:
  `gl()` factors). A str column would sort "1","10","2" (code-point, D9 B2) and
  reorder the random effects for nGrps >= 10. R's unused `data` argument dropped.
- **L7** `simulate(<formula string>, ...)` dispatches to `simulate_formula` (R's
  S3 dispatch on a formula object); also exported directly.
- **L8 module name** `lme4python/prediction.py` (brief said predict.py): exporting
  `predict` from a `predict` module would shadow it (pitfall 22).
- Not implemented (NotImplementedError naming the feature): `newparams` for a
  fitted model (setParams), `se.fit`, `terms`, NA in newdata (Track K), `poly()`/
  `scale()` in the fixed part with newdata (predvars), `.` formulas with newdata,
  fits with `contrasts=` / ordered or explicitly levelled factors with newdata
  (detected: the fit's X is rebuilt from `m.frame` and must equal `pp$X`), a
  random-term factor whose newdata levels differ from the fit's, a fixed part with
  p = 0, newparams without beta+theta or with `par` in simulate(<formula>),
  glmer families.

## Shared-structure changes

None. Read-only use of `modular` (`mkReTrms`, `parse_formula`, `_csc_matmul`,
`makeFac`, ...), `rformula` (terms/model-matrix internals), `accessors` (`ranef`,
`fitted`), `linpack._b` (BLAS handle), `LmerMod` fields `call`, `frame`, `lf`,
`pp`, `fixef`, `theta`, `sigma`, `y`. Only `__init__.py` gained exports.
If Track K changes `m.frame` (NA rows) or Track M adds `contrasts` to `m.call`,
`prediction._newdata_X`'s check (rebuilt X == `pp$X`) keeps unsupported fits safe.

## Not verified

- `predict`/`simulate` on ML fits (only REML; the code does not branch on REML
  except via `sigma`).
- `rnorm` with mean/sd vectors, other RNG kinds, `sample()`, Box-Muller.
- `type = "response"` is identical to "link" for lmer (no check needed beyond R's
  code); `random.only` with `newdata` checked once (sleepstudy).
- Large models where CHOLMOD/OpenBLAS might change kernels (dgemv probes are
  300 x p only).

## Proposed doc changes

- ROADMAP WP-PRED: ✅ (items 1-3), leftovers listed above under "Not implemented".
- AGENTS.md "What bit-for-bit means": add `X %*% beta` (dgemv) and Matrix's
  CHOLMOD products as further BLAS/CHOLMOD-order dependencies.

## DESIGN entry

```
## D15 — `DESIGN` predict / simulate / R's RNG (Track L, WP-PRED) `DECIDED`

`lme4python/prediction.py` ports lme4 2.0-6 predict.R (`predict.merMod`,
`mkNewReTrms`, `levelfun`, `.simulateFun` for LMMs, `isRE`) and utilities.R
(`mkDataTemplate`, `mkParsTemplate`); `lme4python/rrng.py` ports R 4.5.3's
default RNG (`set.seed` scrambling, Mersenne-Twister, `unif_rand` fixup,
Inversion `norm_rand` with 2^27 refinement, `qnorm` AS 241 r <= 27). Bitwise vs R:
29 predict and 21 simulate calls on 7 fits (crossed, nested, 3 terms, cs/diag,
fixed factors, newdata with unseen levels), 9 error messages, the RNG on 40 seeds,
de novo simulation (`tests/test_predict.py`, fixtures `predict/`).
R's arithmetic order is kept: `X %*% beta` = BLAS dgemv; `b %*% Zt`,
`t(Lambdat %*% Zt) %*% u` = CHOLMOD sdmult/ssmult order; new levels ordered as
R's xlev (fit's levels, then unseen ones by appearance).
- **L1** `re_form`: None = NULL (all), `math.nan` / `"~0"` = NA (none), formula string.
- **L2** `predict` -> ndarray (names dropped, as E2).
- **L3** RNG state global like `.Random.seed` (`rrng.set_seed`, `get_random_seed`,
  `set_random_seed`); only R's default kinds.
- **L4** `simulate` -> `SimFrame(columns, row_names, seed)`.
- **L5** a str column that was a factor keeps the fit's levels in newdata (R's
  `character` columns would take newdata's levels).
- **L6** `mkDataTemplate` grouping columns: int labels (gl() level order).
- **L7** `simulate("<formula>", newdata=, newparams=)` = R's simulate.formula.
- **L8** module `prediction.py` (pitfall 22).
Not ported: setParams for fits (`newparams`), `se.fit`, NA in newdata, predvars
(`poly`/`scale` with newdata), fits with `contrasts=` with newdata (guarded).
```

## Pitfalls

```
## 52. `X %*% beta` is BLAS dgemv, not a column-by-column sum

R's matprod sends a matrix times a vector to dgemv (OpenBLAS kernel); summing
`X[, j] * beta[j]` column by column differs in the last bit for most rows when p >= 3.

**Check:** random X (p = 2..6) against R's `X %*% b` (`predict/matprod/`).

## 53. New factor levels go after the old ones, not into sorted order

predict/simulate with newdata: R's xlev is the fit's levels followed by unseen
levels in order of appearance; it decides which random draw a new level gets.

**Check:** `simulate(newdata=)` with a new level that sorts before old ones.

## 54. mkReTrms orders terms by levels present in *newdata*

So the term order (and which factor's new levels R reports first) can differ
from the fit's.

**Check:** a newdata where a small factor has the most present levels.

## 55. A `character` column is not a factor to `model.frame`

R keeps it character, so predict(newdata=) does not apply the fit's levels to it.
Our str columns are factors (R's behaviour for factor columns).

## 56. `rnorm()` uses two uniforms per draw

Inversion: `u = (int)(2^27 * unif_rand()) + unif_rand(); qnorm(u / 2^27)`; and
`set.seed(s)` runs 50 LCG steps before filling the 625-word state (mti = 624).

**Check:** `.Random.seed` and `rnorm(700)` for many seeds vs R.
```

## ROADMAP status

```
| WP-PRED | 3 | predict / simulate (incl. R's RNG) | ✅ items 1-3 (Track L); not ported: newparams for fits, se.fit, NA newdata, predvars |
```
