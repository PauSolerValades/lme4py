# Track F notes — more model shapes

> Integrated into DESIGN D2/D9 (Track F update), pitfalls 28-32 after merge. Kept as the track's original record;
> the DESIGN entries are authoritative.

Code: `lme4python/modular.py` (parser, `mkBlist`/`mkReTrms`/upReTrms, `dqrdc2_rank`,
`lFormula`), `lme4python/driver.py` (`mkLmerDevfun` start-value branch + R's
`mean`/`var`/`sum`/`ave`). Tests: `tests/test_shapes.py`. Generator:
`tools/gen_fixture_shapes.R` -> `tests/fixtures/shapes/<case>/` (README there),
`tests/data/{Dyestuff,Penicillin,Pastes,cake}.csv`.
Sources: lme4 2.0-6, reformulas 0.4.4 (CRAN tarballs), R 4.5.3 sources
(`src/main/summary.c`, `src/library/stats/src/cov.c`, `src/appl/dqrdc2.f`, `ave.R`).

## Status: all six cases pass, bitwise

| # | case | formula | lFormula arrays | devfun trace (calls) | fit (fixef, theta, sigma, logLik, deviance, optinfo) |
|---|---|---|---|---|---|
| 1 | `intercept` | `Reaction ~ Days + (1\|Subject)` | exact | bitwise (24) | bitwise |
| 2 | `dyestuff` | `Yield ~ 1 + (1\|Batch)` | exact | bitwise (27) | bitwise |
| 3 | `penicillin` | `diameter ~ 1 + (1\|plate) + (1\|sample)` | exact | bitwise (46) | bitwise |
| 4 | `pastes` | `strength ~ 1 + (1\|batch/cask)` | exact | bitwise (48) | bitwise |
| 5 | `doublebar` | `Reaction ~ Days + (Days\|\|Subject)` | exact | bitwise (42) | bitwise |
| 6 | `cake` | `angle ~ recipe + temp + (1\|replicate)` | exact | bitwise (21) | bitwise |

"exact" = `X`, `y`, `Zt`, `Lambdat`, `Lind`, `theta0`, `lower` equal R's
(dtype, shape, values; sparse `x`/`i`/`p`), plus `X_colnames`, `cnms`, `flist`,
`nl` and each grouping factor's levels equal R's (facts.txt).
"bitwise trace" = same number of devfun calls, same phase, theta and deviance
bits per call (Track C's `first_trace_diff`). Cases 1–3 and 6 run the
`(1|f)` start-value branch (call 1 at `sqrt(v.rel)`, e.g. 0.88868212 for case 1).

Evidence commands (outputs at the end of the track):
- `Rscript --vanilla tools/gen_fixture_shapes.R` twice -> `md5sum` identical
  (fixtures and CSVs); it also checks the CSV round trip, that `lFormula`/`lmer`
  on the read-back CSV are `identical()` to those on the dataset, that the
  traced fit is `identical()` to an untraced one, and the R facts below.
- `/tmp/lme4venv/bin/python -m pytest -q tests/test_shapes.py` -> 50 passed.

### Controls (each must fail when the mechanism is wrong; all do)

| mechanism | control | detected as |
|---|---|---|
| start values (`v.rel`) | skip the branch (var -> NA) | trace differs at call 0 (cases 1, 2, 3, 6) |
| start values, `v.e > 0` guard | force the branch on Pastes (sum(v) -> 0) | call 0 differs |
| R's long-double `mean`/`var` | numpy `np.mean`/`np.var(ddof=1)` | call 0 differs (cases 1, 3, 6; dyestuff happens to agree, so not used) |
| level order (D9 B2) | cake `replicate` as strings (`1 10 11 ...`) | `Zt`, levels; trace differs |
| treatment contrasts | recipe `A` relabelled `D` (other baseline) | `X`, `X_colnames` |
| `/` expansion | `(1\|cask:batch)` only (missing nested term); `(1\|batch:cask)+(1\|batch)` (swapped interaction); `(1\|cask/batch)` | arrays/levels differ (lists in the test) |
| `\|\|` split | `(Days\|Subject)` vs the doublebar fixture | `Lambdat`, `Lind`, `Zt`, `cnms`, `lower`, `nl`, `theta0` |
| term order `rev(order(nl))` | ties: nl 5,10,5 -> b, c, a (R) | a stable decreasing sort would give b, a, c |
| rank (dqrdc2) | five matrices vs R's `qr(X, tol=1e-7, LAPACK=FALSE)$rank`, incl. near-collinear ones | equal ranks |

Still unsupported shapes raise `NotImplementedError` naming the feature
(`test_unsupported_shapes_raise`: specials `diag()`, `g1*g2` grouping, factor in a
random-effects lhs, interactions in lhs or fixed part, `0`/`-1`, functions,
`offset()`; plus Track B's list). Track B's `test_wrong_shapes_raise` lost the
five shapes that became supported (comment in the test): `(Days||Subject)`,
`(1|Subject)`, a second term `(1|Days)`, a factor fixed effect `+ Subject`, and
`(Days|Subject:Days)` (now R's `ValueError` "number of levels ... (problems:
Subject:Days)", same message as R — checked in the generator and
`test_interaction_with_too_many_levels_as_R`).

## Findings

1. **Pastes takes no start values in R.** `var(y) - sum(v) = -3.85 < 0`
   (`v` = 10.14 for `cask:batch`, 4.19 for `batch`), so `mkLmerDevfun` keeps
   theta = 1; R's first devfun call is at (1, 1). A branch guarded by data can be
   silently skipped; only the trace showed which way R went.
2. **R's `mean`/`var` must be ported, not approximated.** R accumulates in
   80-bit `long double` with a second correction pass (`real_mean`, cov.c
   `MEAN_`), and var's products are `(LDOUBLE)(x-m)*(x-m)`. numpy's pairwise
   double sums change the start theta in 3 of 4 cases. `numpy.longdouble` is
   the same x87 80-bit type on x86-64 Linux, so a sequential loop reproduces R.
3. **`/` reverses the factors.** reformulas' `expandGrpVar` turns `batch/cask`
   into `(1|cask:batch) + (1|batch)`; the interaction is `cask %i% batch`, whose
   levels are the observed combinations ordered by (cask level, batch level):
   `a:A a:B ... c:J`. `batch:cask` gives another order (control above).
4. **`rev(order(nl))` is not a stable decreasing sort**: tied terms come out in
   reverse formula order (checked in R).
5. **`||` (lme4 2.0-6 default `lme4.doublevert.default = "split"`)** expands to
   `(1|g) + (0 + x|g)`, two `Covariance.us` terms with nc = 1, so `mkPar`/`mkTheta`
   stay the identity (`mkMkPar` checks "all Covariance.us"); nothing to port there.
   With option `"diag_special"` it would be `diag(x|g)` (not ported).
6. `write.csv` writes integral doubles without a decimal point (Dyestuff
   `Yield` 1545), and `read.csv` would read them back as integer: the column type
   must travel separately (facts `col_class_*`).
7. Integer response: `mean()` of an integer vector is R's `integer_mean` (one
   pass, no correction). Ported, but cake's start values are the same with
   `angle` as double, so no fixture distinguishes the two paths.
8. R's lazy initialisation order differs from ours and does not matter: in R,
   `pp$setTheta(start)` initialises pp (via `ptr()`), then resp is initialised in
   the first devfun call; we initialise pp and resp eagerly (C8), then setTheta.
   `lmerResp` construction does not read pp; trace bitwise.

## DESIGN decisions taken

- **F1 formula parser (D2).** Options: (a) port R's `terms.formula` grammar in
  full; (b) depend on patsy/formulaic (not R's semantics, dependency); (c) a
  small parser for the supported subset, porting reformulas' expansions
  (`expandDoubleVerts`, `findbars_x`, `expandGrpVar`, `%i%`) and raising
  `NotImplementedError` naming the feature for the rest. **Chosen: (c).**
  `parse_formula` now returns a `Formula(response, fixed, bars)` (was a 4-tuple).
- **F2 `ReTrms.cnms`.** R's `cnms` is a named list whose names can repeat
  (`(Days||Subject)` -> two `Subject` entries), which a dict cannot hold.
  Options: dict (loses an entry), dict of lists of lists, list of pairs.
  **Chosen: `list[tuple[str, list[str]]]`** in R's term order. Added
  `flist: dict[str, Factor]` (repeated factors once, as R), `nl`, `term_names`.
  *Merge risk:* `cnms` was a dict; Track E (accessors) may read it.
- **F3 cake's `replicate` (D9 B2).** Its R levels `1..15` are not in code-point
  order. Options: implement explicit levels (D9 B2 "later"); pick another case;
  write the column as the integer it labels. **Chosen: integer column** — zero
  code, and R's `factor()` of the integer has the same levels (the generator
  checks the read-back fit is identical). Explicit levels still not implemented.
- **F4 column types (D9 B1).** numpy `float` = R double, `int` = R integer,
  `str`/object = R character/factor (code-point levels, D9 B2), `bool` raises
  `NotImplementedError` (R codes a logical covariate like a factor, `xTRUE`).
  Test data are typed from the R classes recorded in facts.txt.
- **F5 `LFormula.y` keeps R's type** (`model.response`): int stays int, since
  it selects R's `mean()` path; `mkRespMod` converts to double as before.
- **F6 rank check.** Replaced Track B's `[1, x]` shortcut with a port of
  `dqrdc2.f` (rank only; rank-deficient X still raises `NotImplementedError`,
  R drops columns). Shortcut kept: numpy `norm`/`dot` instead of reference BLAS
  `dnrm2`/`ddot`, so a column within rounding of the 1e-7 tolerance may decide
  differently.
- **F7 grouping factor labels** for numeric columns: `format(v, ".15g")` (R's
  `as.character`); used for names only.

## Not verified

- `integer_mean` vs `real_mean` (no case distinguishes them), `mean()` with an
  overflowing sum (raises `NotImplementedError`).
- dqrdc2 rank against R only on 5 small matrices; pivoting/dropping not ported.
- 3-level nesting `a/b/c`, `g1:g2` grouping written by hand, multi-column
  random terms in models with several terms (other than `||`), factor fixed
  effects with several factors or non-ASCII labels, `(x||g)` with several x:
  ported from the R source, never compared with R.
- `(Days|Subject) + (1|Days)` (numeric grouping column in a second term): runs,
  not compared with R.
- `numpy.longdouble` is R's 80-bit x87 `LDOUBLE` on x86-64 Linux (checked:
  `np.finfo(np.longdouble).nmant == 63`). Elsewhere (numpy on Windows: double;
  ARM: double or 128-bit) it may not match R's `LDOUBLE` there; untested.

## Proposed doc changes

- DESIGN D2/D5: the parser is no longer one fixed shape; link F1 and the
  supported subset (module docstring of `modular.py`).
- DESIGN D9: B2 example (cake), B1 types (F4), `cnms` as list of pairs (F2),
  rank check now dqrdc2 (F6, replaces the shortcut line).
- AGENTS.md "Current slice": add the six shapes of `tests/fixtures/shapes/`.
- `tests/fixtures/README.md`: one line pointing to `shapes/README.md`.

## New translation pitfalls (proposed)

23. **R's `mean()`/`var()`/`sum()` accumulate in long double**, mean and var with
    a second correction pass. `np.mean`/`np.var` give other last bits (here: a
    different optimizer start). Check: compare call 1 of a traced fit.
24. **`a/b` in a grouping term means `b:a` and `a`**, and `b:a`'s levels are
    ordered by `b` first. Check: compare `levels(flist[[1]])` with R.
25. **`rev(order(x))` is not a stable decreasing sort** (ties reversed). Check:
    a tied input.
26. **`write.csv` loses the double/integer distinction** for integral doubles.
    Carry column types explicitly.
27. **A data-dependent guard can skip a branch in R** (Pastes: `v.e < 0`). Know
    which branch R took for each fixture before claiming it covers the code.
