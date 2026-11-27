# Track H notes — WP-INF: inference & summary

> Integrated into DESIGN (D12-D14), pitfalls 36+ and ROADMAP after merge;
> DESIGN entries are authoritative.

Tests: `/tmp/lme4venv/bin/python -m pytest -q tests/test_inference.py` (whole suite: `/tmp/lme4venv/bin/python -m pytest -q`; `make test`)
Repro: `PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_inference.R`

Brief: `docs/tracks/TRACK_H.md`. Upstream read: lme4 2.0-6 (CRAN tarball),
reformulas 0.4.4 (CRAN), Matrix 1.7-5 methods (printed from the installed R),
R 4.5.3 sources (GitHub tag `R-4-5-3`: `nmath/fround.c`, `main/format.c`,
`printutils.c`, `paste.c` do_format, `printvector.c`, `printarray.c`,
`character.c` stripchars, base `character.R`, stats `anova.R` printCoefmat,
`quantile.R`).

## Result

All 7 WP-INF items are done for single-term models; every value is checked
**bitwise** (0 ulps) and every text **exactly** against genuine R calls on 7
fits: sleepstudy ML and REML, the singular case, Dyestuff (`(1|Batch)`, p = 1),
cake (`(1|replicate)`, factor fixed effects, p = 4), `(1|Subject)` on sleepstudy,
and a non-converged fit (maxeval = 40: convergence code 5 + lme4 message).
`tests/test_inference.py`: 81 tests, all pass; whole suite 243 passed; `make test` PASS.

| item | Python (`lme4python.`) | checked against R |
|---|---|---|
| 1 vcov | `vcov(m)` (C API v4 `merPredDunsc`); correlation = `summary(m).vcov_correlation` | `unsc`, `as.matrix(vcov)`, dpoMatrix `@x`, corMatrix `@x`: bitwise, 7 cases |
| 2 summary | `summary(m) -> SummaryMerMod` (R's element names), `str(s)` = R's printed text | coefficients, sigma, logLik, AICtab, scaled residuals (+ quantiles), vcov(+corr), names/flags; text of `print(summary(m))`, `summary(m, correlation=FALSE)`, `print(s, ranef.comp="Std.Dev.", digits=3)` |
| 3 print | `print_merMod(m) -> str` | text of `print(m)` |
| 4 | `coef`, `nobs`, `ngrps`, `df_residual`, `logLik -> LogLik` (float + df/nobs/nall, prints as R), `AIC`, `BIC`, `extractAIC` (ML), `llikAIC` | bitwise / exact |
| 5 | `isSingular(m, tol)`, `isREML`, `isLMM`, `isGLMM`, `isNLMM` | exact (incl. tol = 0.5) |
| 6 | `getME(m, name)` for X Z Zt y mu u b Lambda Lambdat Lind A RX (C API v4 `merPredDRX`) RZX sigma Gp Tp flist fixef beta theta par lower REML is_REML n_rtrms n_rfacs N n p q npar p_i l_i q_i m_i k m cnms devcomp offset; `formula` (+fixed/random only), `model_matrix`, `model_frame` (+fixed only), `weights` (prior/working), `family`, `na_action` | bitwise / exact (sparse: x, i, p) |
| 7 | `methTitle`, `formatVC` (-> `CharMatrix`), `cov2sdcor`, `sdcor2cov` | exact / bitwise, 3 `comp` settings + digits 3 |

Printed text differs from R only by two documented lines (DESIGN H6): R's
`   Data: <name>` (always) and `Control: lmerControl(...)` (summary of a fit with a
non-default control). The tests remove exactly these lines (and assert they are there).

R's formatting machinery is ported in `lme4python/rformat.py` (round, formatReal /
scientific with x87 long double, EncodeReal, format, zapsmall, quantile type 7,
printNamedVector, printMatrix, abbreviate/stripchars, printCoefmat in
inference.py). Beyond the summary texts it is checked on random input from R:
`round` 3010 cases, `format(x, digits, nsmall)` 1500 vectors, `zapsmall` 300,
`quantile` 200, `abbreviate` 20 names x 6 minlengths — all equal.

Controls (each check can fail): 1-ulp sigma changes vcov bits; reversed coef
columns; `digits = 5`/`3`, `correlation = FALSE` change the texts; an unnormalised
formula string must be deparsed; Python's `round` (15 cases) and numpy's (10)
differ from R's on the round fixture; multi-term models raise naming WP-RE.

## Findings

1. **R's `round(x, d)` is neither Python's nor numpy's** (R >= 4.0 `fround`):
   it computes the two candidates `floor(x*10^d)/10^d` and `ceil(..)/10^d` in
   double and returns the closer one (ties to even `i10`). `round(0.05, 1)` is 0
   in R (both candidates 0.05 away in double), 0.1 in Python; numpy rounds
   0.15 to 0.2, R to 0.1. Ported literally; 3010 random cases equal.
2. **`paste("maximum likelihood", NULL)` keeps the separator**: R's ML title is
   `"Linear mixed model fit by maximum likelihood "` (trailing space), hence the
   double space before `['lmerMod']`. Ported as R prints it.
3. **printCoefmat formats Estimate and Std. Error jointly** (`format()` of a
   2-column matrix: one width, one number of decimals) and rounds them to
   `max(1, digits - digmin)` where `digmin` is a length-2 vector (range), i.e.
   the max over both.
4. **The printed fixed-effect correlations come from the dpoMatrix's raw `@x`**
   (`corF@x`, both triangles stored, `uplo = "U"`), not from `as.matrix()`. Same
   bits here because `unsc()` is symmetric by construction (Eigen
   `selfadjointView<Lower>().rankUpdate`, then a full copy); recorded in case a
   future vcov is not.
5. `vcov` for lmer never uses the Hessian: lmer's `derivs$Hessian` covers theta
   only (`nrow(h) == ntheta`), so `use.hessian = TRUE` is R's `stop()`.
6. `getME(m, "b")` = `crossprod(Lambdat, u)` (Matrix) equals `pp$b(1)` here;
   both are sums of at most 2 products per entry (1-2 terms per column of
   Lambdat): order cannot matter. For nc >= 3 R's sparse product order is unchecked.
7. `quantile()`'s default `probs = seq(0, 1, 0.25)` and type 7 with `fuzz = 0`.
8. `isSingular` reads `par` of the reCovs (`upReCovs(.., pp$theta)`), i.e. the
   final `pp$theta`, not `optinfo$val` (differs only with `use.last.params`).

## DESIGN decisions taken

- **H1 `vcov(m)` returns a plain `ndarray`** (D1), rows/columns in
  `list(m.fixef)` order. Options: ndarray; a VcMat-like dataclass (matrix + names +
  correlation, like R's dpoMatrix); an ndarray subclass. Chosen: ndarray (users do
  algebra with it); R's attached correlation (`@factors$correlation`) is
  `summary(m).vcov_correlation`. `full=TRUE` raises NotImplementedError.
- **H2 `logLik(m)` returns `LogLik(float)`** carrying R's attributes `df`,
  `nobs`, `nall`, printing as R's `print.logLik`. Options: float + separate
  `npar`; a dataclass; a float subclass. Chosen: float subclass (arithmetic works,
  attributes as R). `m.logLik` stays the plain float (C1).
- **H3 `getME` types**: dense matrix -> ndarray, sparse -> `CSC` (B3), R named
  vector -> `dict` (theta, lower, par, fixef, p_i, l_i, q_i, m_i, Tp), unnamed ->
  ndarray, counts -> int. `L`, `Ztlist`, `mmList`, `ST`, `Tlist`, `devfun`,
  `devarg`, `glmer.nb.theta`, `ALL` raise NotImplementedError (L needs a CHMfactor
  representation: open).
- **H4 R character matrices** (`formatVC`) -> `CharMatrix(values, rownames,
  colnames)`; `str()` prints as R's `print(x, quote = FALSE)`.
- **H5 printing returns strings**: `print_merMod(m)`, `print_summary(s, ...)`,
  `str(summary(m))`. R writes to the console; returning text lets users print,
  log or compare it. `LmerMod`'s dataclass repr is unchanged (shared class).
- **H6 two text differences from R**: no `   Data: <name>` line (Python cannot
  know the data object's name; R omits the line when `data` is not given, which is
  the closest R behaviour), no `Control:` line (would need a deparser for
  `LmerControl`). Everything else is R's text, byte for byte.
- **H7 the fitted model keeps R's live objects**: `LmerMod.pp`/`.resp` (the C
  handles + buffers, as R's `m@pp`/`m@resp`), `.lf` (lFormula result),
  `.frame` (the formula's columns as given, D9 B1: string grouping columns stay
  strings, R would show factors), `.call` (formula string, REML). New marked
  block in `LmerMod`; set in `mkMerMod`/`lmer`.
- **H8 `model_matrix(m)`** returns `X` only; R's `assign`/`contrasts`
  attributes are not carried (in the fixture for later: `model_matrix_assign`,
  `model_matrix_contrasts`).
- **H9 C API v4** (additive, CALLDEF names): `lme4_merPredDRX`,
  `lme4_merPredDunsc` (p x p, column-major). `LME4_CAPI_VERSION` 3 -> 4.
- One-term limit (brief): `summary`, `print_merMod`, `coef`, theta names and the
  per-term `getME` names raise NotImplementedError naming WP-RE for several
  terms; `ngrps`, `isSingular`, `vcov`, `logLik`/AIC/BIC and the structural
  `getME` names work for any model (vcov/logLik/ngrps verified only on single-term
  fits plus Penicillin's `ngrps`).

## Not verified

- vcov's non-positive-definite path (warning + NA matrix; uses numpy Cholesky
  for Matrix's `.dsy2dpo` check) — never reached.
- Wrapping: `print_matrix` past width 80, `cat(fill = TRUE)` past 80 (shortcut:
  no wrapping), `strwrap` of a long title (raises; cannot happen for lmerMod).
- The "Correlation matrix not shown by default, as p > 20" message (p > 20 needs
  WP-FIX models); `p = 0` (no fixed effects; needs `0 +`, WP-FIX); NA/Inf in
  printCoefmat.
- `getME` structural names on multi-term models (code is generic; no fixture).
- `abbreviate` of non-ASCII names (raises), `formatVC(maxdim)` truncation.
- `terms(m)` and `str()` of the summary: not implemented.
- `extractAIC` of REML fits (needs `refitML` with bobyqa: WP-CMP, WP-OPT).

Merge risk with WP-FIX (Track I): `inference._model_frame` (variable list via
`parse_formula`: response, fixed names, bar vars/groups) and
`formula(fixed_only/random_only)` (top-level `+` split, bar terms = `(... | ...)`)
assume today's plain-name formula subset; transformed terms (`log(x)`, `I()`,
interactions) need R's variable extraction there.

## Proposed doc changes (read-only files)

- `tests/fixtures/README.md`: add "## inference/ (Track H)" pointing to
  `tests/fixtures/inference/README.md` (generator `tools/gen_fixture_inference.R`).
- `docs/DESIGN.md` D6: C API v4 entries (below).
- `AGENTS.md` status: inference/summary accessors bitwise/exact vs R.

## DESIGN entry

```
## D12 — `DESIGN` Inference & summary (Track H, WP-INF) `DECIDED`

`lme4python/inference.py` + `lme4python/rformat.py` (R's round/format/print
primitives). Everything bitwise (values) or byte-exact (text) vs genuine R on 7
single-term fits (`tests/test_inference.py`, fixtures `tests/fixtures/inference/`):
vcov, summary (object + text), print, coef, nobs, ngrps, df_residual, logLik
(+df), AIC, BIC, extractAIC (ML), llikAIC, isSingular/isREML/isLMM/isGLMM/isNLMM,
getME (common names), formula, model_matrix, model_frame, weights, family,
na_action, methTitle, formatVC, cov2sdcor/sdcor2cov. rformat checked on random
R input (round 3010, format 1500, zapsmall, quantile, abbreviate).
- **H1** `vcov(m)` -> ndarray (`list(m.fixef)` order); R's attached correlation is
  `summary(m).vcov_correlation`.
- **H2** `logLik(m)` -> `LogLik(float)` with `df`, `nobs`, `nall`; prints as R.
- **H3** getME: dense -> ndarray, sparse -> CSC, named vector -> dict; L, Ztlist,
  mmList, ST, Tlist, devfun, devarg raise (L: CHMfactor representation open).
- **H4** R character matrix -> `CharMatrix(values, rownames, colnames)`.
- **H5** printing returns strings: `print_merMod(m)`, `print_summary(s)`, `str(summary(m))`.
- **H6** text = R's except: no `   Data: <name>` line (name unknowable in Python;
  R omits it without `data`), no `Control:` line.
- **H7** `LmerMod` keeps R's live `pp`/`resp` (C handles), `lf`, `frame` (columns
  as given), `call` (formula, REML).
- **H8** `model_matrix` without R's assign/contrasts attributes.
- **H9** C API v4: `merPredDRX`, `merPredDunsc`.
Several random-effects terms: summary/print/coef/theta names raise (WP-RE).
```

## Pitfalls

```
## 36. R's `round()` is neither Python's `round()` nor numpy's

R >= 4.0 takes the closer of floor/ceil(x*10^d)/10^d computed in double:
`round(0.05, 1)` is 0 in R, 0.1 in Python; numpy rounds 0.15 to 0.2, R to 0.1.

**Check:** a few thousand random (x, digits) pairs against R (`rformat.fround`).

## 37. `paste(x, NULL)` keeps the separator

`paste("maximum likelihood", NULL)` is `"maximum likelihood "`: R's ML title has
a trailing space, so print shows two spaces before `['lmerMod']`.

**Check:** compare printed text byte for byte, including spaces.

## 38. `format()` of a matrix formats all its entries together

printCoefmat formats Estimate and Std. Error as one matrix (shared width and
decimals), and `max(1L, digits - digmin)` takes the max over a length-2 vector.

**Check:** a fit whose estimates and standard errors differ in magnitude (cake).

## 39. R's number formatting is its own algorithm

`format`/`print` choose significant digits with x87 long-double scaling, drop
trailing zeros per value, then use one width and one decimal count for the
vector, and pick fixed vs scientific by width. `%g` or `f"{x:.4g}"` differ.

**Check:** hundreds of random vectors with several `digits`/`nsmall` vs R.
```

## ROADMAP status

WP-INF: items 1–7 ✅ for single-term models (Track H; multi-term summary/print/coef
wait for WP-RE multi-term VarCorr/ranef). Left in WP-INF: `terms(m)`, `str()`,
`getME` L/ST/Tlist/Ztlist/mmList/devfun/devarg, `vcov(full=TRUE)`,
`model.matrix` attributes, `extractAIC` for REML (WP-CMP refitML + WP-OPT bobyqa),
the `Data:`/`Control:` print lines (DESIGN H6).
