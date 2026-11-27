Tests: `make -j8 && make shared && make test && /tmp/lme4venv/bin/python -m pytest -q` (Track M files: `tests/test_compare*.py`, 127 tests; whole suite 801 passed)

> Integrated into DESIGN, pitfalls and ROADMAP after merge;
> DESIGN entries are authoritative.
Repro: `PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_compare.R` (re-run: identical bytes, checked with md5sum over `tests/fixtures/compare/`)

# Track M notes — WP-CMP (anova, update, refit, refitML, drop1) + WP-INF multi-term

No escalation. Every item of the brief is done and checked against genuine R
calls (fixtures `tests/fixtures/compare/`, README there).

## Results (evidence)

| item | what | evidence (R fixture -> test) |
|---|---|---|
| 0 | `summary`/`print`/`coef`/theta, par and lower names, `getME(p_i, l_i, q_i, m_i, Tp)` for several terms and for `cs`/`ar1`/`diag` structures | 14 fits (`multi_*`): text byte-exact, coef + getME bitwise (`test_compare_multiterm.py`) |
| 1 | `anova(m1, m2, ...)`: LRT table, REML refits, `refit=False` warnings, print text | 8 cases (`anova_*`), columns bitwise, heading, text, messages/warnings (`test_compare_anova.py`) |
| 1 | R's `pchisq` (port of nmath `pgamma`) | 4307 random (x, df), 4 tail/log variants, all bitwise, every `pgamma_raw` branch hit (`test_compare_pchisq.py`) |
| 2 | `refitML(m)` with minqa's `bobyqa` | minqa port: 9 problems, every objective call bitwise (`test_compare_bobyqa.py`); 5 traced refits: every devfun call (phase, theta, deviance), fit, devcomp, optinfo, text bitwise (`test_compare_refit.py`) |
| 2 | `refit(m, newresp)` | 5 traced refits incl. singular and a bobyqa-optimizer fit (refit of a refitML'd model), bitwise (`test_compare_refit.py`) |
| 2 | `update(m, formula, ...)`, `update_formula` | 11 `update.formula` cases; 5 model updates (fit, devcomp, optinfo, text) (`test_compare_update.py`) |
| 3 | `drop1(m, scope, test)`, `anova(m)` (single model) | 7 cases incl. REML (refitML per model), interaction marginality, scope, no-intercept (`test_compare_drop1.py`) |

Controls (each check can fail): CPython `math.lgamma` instead of glibc's breaks
pchisq; a 1-ulp objective change breaks the bobyqa trace; theta 1 ulp off breaks the
refitML trace; newresp + 1e-9 breaks the refit trace; digits change the anova /
drop1 text; a nudged Pr / AIC value breaks the table bits; structured VarCorr typed
as `us` changes formatVC; the one-line formula is not R's wrapped text; the
non-updated fit fails the update checks.

Checked once by hand (not a fixture): `refit(m, y, control=lmerControl())`
(R takes the object's optimizer control) = R's theta and feval.

## Findings

1. **refitML uses minqa's bobyqa, not NLopt.** `refitML.merMod(x, optimizer =
   "bobyqa")` -> `minqa::bobyqa` (Powell's Fortran, `npt = n + 2`), which NLopt's
   BOBYQA (`npt = 2n + 1`, rescaling) cannot reproduce. Ported to Python
   (`lme4python/minqa.py`, ~900 lines, 1-based arrays, one flat work array as the
   Fortran's `W` slices). anova of REML fits, `extractAIC` of REML fits and drop1
   all go through it. A gfortran harness (`-O2 -march=nocona`, R's flags) reproduced
   R bit for bit and located the one porting bug (pitfall 52).
2. **minqa's wrapper calls the objective twice outside BOBYQA**: `fn1(par)` before
   (type check) and `rval()`'s `fn(par)` after (that value is `fval`); `feval`
   counts neither. Then optwrap's deriv12 re-evaluates at the optimum (minqa
   returns `fval`, not `value`: pitfall 18) and the reset call.
3. **minqa's `rescue.f` calls `CALFUN(N, X, IPRINT)` with `X` undeclared** in that
   routine (implicit, uninitialised); Powell's original passes `W`. R's behaviour on
   that path is undefined, so RESCUE is not ported: reaching it raises
   NotImplementedError (never reached in any fixture).
4. **Track H's `npar` was wrong for cs/ar1** (used `length(theta)`; R uses
   `getParLength`, the `par` length): logLik df, AIC/BIC, df.resid, summary text were
   off for those fits. Fixed; found by the multi_ar1_het summary.
5. **The printed formula is lFormula's** (`expandDoubleVerts`): R prints
   `((1 | Subject) + (0 + Days | Subject))` for `(Days || Subject)`; and `deparse()`
   breaks lines past 60 chars, `cat(fill = TRUE)` wraps at 80 with the separator
   left before the newline. Ported (`inference.deparse_lines`, `rformat.cat_fill`).
6. **`getME(m, "p_i")` is not in cnms order**: mmList orders by
   `order(nl, decreasing = TRUE)` (stable) while mkReTrms uses `rev(order(nl))` (ties
   reversed); `q_i = p_i * l_i` recycles `l_i` (one per factor) with R's warning.
7. **`refitML()`'s object differs from `mkMerMod`'s**: `devcomp$dims` has no `npar`,
   `cmp` order `... drsum, dev, REML ...`, `sigmaREML = sqrt(pwrss/(n-p))`,
   `beta = pp$delb`, no convergence check (`optinfo$conv$lme4` NULL). Kept as R.
8. **refit() is not lmer() again**: no restart_edge, no boundary check, derivatives
   only if the original fit had them, the original optimizer (bobyqa after
   refitML), convergence checks with `lmerControl()` defaults.
9. **anova's `Pr(>Chisq)` needs R's pchisq bits** -> nmath `pgamma.c` + `dpois_raw`,
   `ebd0` (128-row float table), `stirlerr`, `lgammafn`, `gammafn`, `lgammacor`,
   `pnorm_both`, `dnorm` ported (`lme4python/pchisq.py`); `stirlerr` calls C99
   `lgamma` (glibc), which CPython's `math.lgamma` does not reproduce (pitfall 53).
10. `anova(m)` (one model) multiplies `RX %*% beta` with BLAS dgemv (R's matprod);
    called through the OpenBLAS the core links, like Track I's linpack.
11. `update.formula`'s parentheses in ExpandDots only matter for deparse/re-parse;
    on the AST they are unobservable (kept anyway, as model.c).

## DESIGN decisions (options + choice)

- **M1 R named vectors with repeated names** (`getME(m, "Tp")` for `(x || g)`):
  dict loses entries. Options: dict always (lossy) / list of pairs always (changes
  H3) / pairs only when names repeat. Chosen: dict, or a list of `(name, value)`
  when R's names repeat (precedent: `cnms`, F2). Revisit if a NamedVector type is
  introduced.
- **M2 anova row names**: R deparses the argument expressions (`fm1`), unknowable
  in Python. Options: require keyword models / variable-name introspection / R's
  own fallback. Chosen: `model_names=` (R's `model.names`), default R's fallback
  `MODEL1, MODEL2, ...` without R's "failed to find model names" warning (it would
  fire on every call). Generic-name case checked against R's `do.call(anova, ...)`.
- **M3 sQuote in the significance legend**: R's UTF-8 locale gives curly quotes
  (‘***’); chosen R's UTF-8 output (fixtures' locale). Track G kept straight quotes
  for sQuote in messages: harmonise later if needed.
- **M4 `AnovaTable(columns, row_names, heading)`** for R's anova data frame (D3
  dataclass, D1 ndarray columns, NA -> nan); `str()` is R's print.
- **M5 `LmerMod.call` carries the data and the explicit lmer arguments**
  (`data` always; `control`, `contrasts` when given), as R's `m@call`: anova's
  "same data object" check is `is` identity; `update` re-evaluates `lmer(**call)`.
- **M6 refit frame**: for a response expression (`log(y)`) `m.frame` keeps the raw
  column (H7), so `refit` replaces the frame column only for a bare response name
  (shortcut, in code).
- **M7 drop1 `scope`**: list of term labels (R's character scope) or a formula
  string (update.formula, then fixed terms); `test = "user"`/`sumFun` and
  `trace` not implemented (raise).
- **M8 `fixed_part(..., assign_out=dict)` / `model_matrix(..., assign_out=list)`**:
  additive keyword to get R's `attr(X, "assign")` and term labels (H8 left assign
  out) without changing return types.

## Shared-structure changes

- `LmerMod.call`: new keys `data` (reference to the user's mapping), `control`,
  `contrasts` (only when given). Readers: `compare.anova`, `compare.update`.
  **Track K**: arguments added to `lmer()` (weights, subset, na_action, offset)
  should also go into `m.call`, or `update()` drops them.
- `driver.optwrap`: accepts `optimizer="bobyqa"` (minqa port); sets phase
  "optimizer" before bobyqa. Readers: `compare.refitML`, `compare.refit`.
- `inference`: `npar` = fixef + par length (+useSc) (fix, affects logLik df/AIC/BIC
  of cs/ar1 fits); `getME` `par`/`lower` names are getParNames (theta keeps
  getThetaNames); `p_i/q_i/m_i` in mmList order; `Tp` may be a list of pairs (M1);
  `getME(m, "npar")` falls back to `len(lower)` (refitML devcomp has no npar);
  `extractAIC` of a REML fit now refits (was NotImplementedError);
  `summary/print/coef` accept any number of terms; `formula(m)` returns the
  expandDoubleVerts form (R's).
- `rformat.cat_fill`: real `cat(fill = TRUE)` wrapping (was a one-line shortcut).
- `rformula.model_matrix` / `fixed_part`: optional `assign_out` (M8).
- `tests/test_inference.py`: two multi-term NotImplementedError assertions and the
  REML `extractAIC` NotImplementedError assertion replaced (brief item 0 lifts the
  guards; the R comparisons live in the Track M tests).

## Not verified

- update() fits are compared by result (fixef, theta, sigma, logLik, devcomp,
  optinfo incl. feval, gradient/Hessian, text), not by a devfun trace (they are
  plain `lmer()` fits; traces of lmer are Tracks C/F/J's evidence).
- refit/refitML with prior weights, NA handling, `newweights`, `rename.response`,
  verbose; refit with a user control (only the default-control path by hand).
- minqa RESCUE path (not ported, finding 3); bobyqa `iprint > 0`, start
  adjustment for finite bounds narrower than rhobeg.
- anova with `lm` objects, GLMMs, a `Subset:` heading (no subset yet).
- drop1 for formulas with `.` or specials in the fixed part; anova(m) for
  `poly()`/matrix terms.
- Non-UTF-8 locales (straight quotes in the legend).

## Proposed doc changes

- `tests/fixtures/README.md`: add a line `compare/<case> (Track M)` pointing to
  `tests/fixtures/compare/README.md` (not edited: shared file).
- AGENTS.md runtime note: `lme4python.pchisq` calls glibc `lgamma` via ctypes
  (no new dependency; the C library R itself uses).

## DESIGN entry

```
## D15 — `DESIGN` Model comparison (Track M, WP-CMP) `DECIDED`

`lme4python/compare.py`: `anova` (several models: LRT table with REML refits;
one model: sequential F table), `drop1`, `update` / `update_formula`, `refit`,
`refitML`, `AnovaTable` + `print_anova` (print.anova/printCoefmat/format.pval).
`lme4python/minqa.py`: minqa 1.2.8 bobyqa (Powell's Fortran) — refitML's optimizer,
also `optwrap(optimizer="bobyqa")`. `lme4python/pchisq.py`: nmath pgamma for
anova/drop1 p-values. All bitwise vs genuine R (tests/test_compare*.py, fixtures
compare/): every devfun call of 10 traced refits, 9 bobyqa problems, 4307 pchisq
values, 15 anova/drop1 tables and texts; multi-term summary/print/coef (D12 left
them out) on 14 fits.
- **M1** R named vector with repeated names (getME Tp of `||`): list of pairs.
- **M2** anova row names: `model_names=`, default R's fallback MODEL1.. (no warning).
- **M3** significance legend with UTF-8 curly quotes (R's UTF-8 output).
- **M4** `AnovaTable(columns, row_names, heading)`, NA -> nan.
- **M5** `m.call` = formula, REML, data (identity for anova), control/contrasts if given.
- **M6** refit replaces the frame column only for a bare response name.
- **M7** drop1 scope: term labels or a formula; sumFun/trace not implemented.
- **M8** `fixed_part(assign_out=)` gives R's assign + term labels.
minqa's RESCUE is not ported (minqa passes an uninitialised X; NotImplementedError).
```

## Pitfalls

```
## 52. `A*B**2` in Fortran is `A*(B*B)`

Porting `x**2` as `x*x` must keep the grouping: `HALF*PQ(K)*W(K)**2` is
`(HALF*PQ(K))*(W(K)*W(K))`; `half*pq*w*w` differs in the last bit and changes
BOBYQA's path after a few steps.
**Check:** grep the Fortran for `*X**2` and compare against a gfortran build.

## 53. CPython's `math.lgamma` is not C's `lgamma`

CPython has its own implementation; R's nmath (stirlerr) calls glibc's. Call libm
through ctypes when the C you port calls a libm function CPython re-implements.
**Check:** a control with `math.lgamma` must fail (test_compare_pchisq.py).

## 54. A wrapper evaluates the objective outside the optimizer

minqa's R `bobyqa` calls `fn(par)` before (type check) and `rval()` calls it after
(that is `fval`); `feval` counts neither.
**Check:** trace every call, not `feval`.

## 55. Two orderings of the same random terms

mkReTrms orders terms by `rev(order(nl))` (ties reversed), mmList by
`order(nl, decreasing = TRUE)` (ties kept): `getME(m, "p_i")` names are not in
`cnms` order.

## 56. lmer's call holds the expanded formula

`(x || g)` is printed (summary, print, anova, formula(m)) as
`((1 | g) + (0 + x | g))`; deparse breaks lines past 60 chars and
`cat(fill = TRUE)` wraps at 80 leaving the separator before the newline.

## 57. R's NA_real_ is a NaN with a payload

Bytes differ from numpy's nan: compare NA positions with `isnan`, the rest by bits.

## 58. One ulp of input can round away

A 1-ulp change of one response value left a whole refit trace bitwise unchanged;
a control needs a perturbation the output can see.

## 59. format(): NA widens a column to 2, NaN to 3

`format(c(NA, 1, 2))` is `"NA" " 1" " 2"`: format with NA width 2 when the value
is R's NA, not "NaN".
```

## ROADMAP status

```
| WP-CMP | 3 | model comparison (anova, update, refit, refitML, drop1) | ✅ items 1–3 (Track M) |
| WP-INF | 1 | inference & summary | ✅ items 1–7, multi-term summary/print/coef/theta names (Track M) |
WP-OPT item 1: optimizer="bobyqa" (minqa) ported for refitML/optwrap (Track M); lmerControl(optimizer="bobyqa") for lmer() itself not wired yet.
```
