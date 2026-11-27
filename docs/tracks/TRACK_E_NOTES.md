# Track E notes — accessors: ranef, VarCorr, fitted, residuals

> Integrated into DESIGN D11, AGENTS.md (bit-for-bit), pitfalls 26-27 after merge. Kept as the track's original record;
> the DESIGN entries are authoritative.

Port of lme4 2.0-6 `ranef.merMod` (condVar = FALSE), `mkVarCorr`/`VarCorr.merMod`,
`fitted.merMod`, `residuals.merMod`/`residuals.lmResp` (default type) for
`LmerMod`, in `lme4python/accessors.py`. Sources: `R/lmer.R` 935-947,
1245-1316, 1618-1649; `R/VarCorr.R` 1-86; `R/covariance.R` 772-780
(`getLambda`, Covariance.us).

## Results (evidence)

Fixture `tests/fixtures/sleepstudy_accessors/` from `tools/gen_fixture_accessors.R`
(genuine `lmer(..., REML = FALSE)` then the accessors, same session; each fit is
first checked `identical()` to Track C's `sleepstudy_ml_opt` fixef/theta, and the
singular `y` to Track C's `y.f8`). Re-running the generator gives identical bytes
(md5 of every file compared over two runs).

`tests/test_accessors.py` (21 tests):

| check | sleepstudy | singular (Track C) |
|---|---|---|
| `ranef`: group names, row names (levels `308`..`372`), column names (`(Intercept)`, `Days`), values | bitwise | bitwise |
| `VarCorr`: group names, `useSc`, `sc`, cov, stddev (+ names), correlation, dimnames | bitwise | bitwise |
| `fitted`, `residuals` values; R's names = `"1".."180"` = index + 1 | bitwise | bitwise |
| control: each fixture array, one value one ulp off -> exactly that quantity fails | 7/7 caught | 7/7 caught |
| control: two names swapped (rownames, colnames, fitted names) | caught | — |
| `_tcrossprod` vs R `tcrossprod` on 2000 random 2x2 `Li` | 2000/2000 bitwise | |
| control: plain sum `t2*t2 + t3*t3` instead of FMA | 326/2000 differ from R | |

Acceptance commands, final run:
`make test` -> `PASS` (exit 0); `/tmp/lme4venv/bin/python -m pytest -q` -> `75 passed` (21 in `tests/test_accessors.py`).

## Findings

- **F1 (E5) VarCorr's `tcrossprod` uses an FMA in R.** `mkVarCorr` computes
  `sc * sc * tcrossprod(Li)`. R 4.5.3 sends `tcrossprod(x)` to BLAS `dsyrk` (matprod
  "default", no NaN), here OpenBLAS 0.3.33. On 20000 random 2x2 `Li`, R's
  `T[2,2]` equals `fma(t3, t3, t2*t2)` every time. The plain sum `t2*t2 + t3*t3`
  gives different bits in 3240 cases (16%), and `fma(t2, t2, t3*t3)` in 4443.
  That is the reference `dsyrk` loop (column l = 1, 2 accumulated in order) with
  FMA contraction. Ported as such (`_tcrossprod`). The sleepstudy and singular fits
  give equal bits either way, so a fixture of random cases (`tcrossprod/`) is the
  evidence. Python 3.12 has no `math.fma`: emulated exactly with `Fraction`
  (correctly rounded); `math.fma` is used when present (3.13+).
  Caveat: OpenBLAS chooses its kernel by CPU at run time. On a CPU without FMA,
  R would give the plain sum and we would differ from that R by 1 ulp at most
  in `cov[2,2]` (and in `stddev`/`correlation`, which are derived from it).
  Not verified for nc >= 3. The chain order is a guess there because OpenBLAS
  may block the work differently (shortcut comment in the code).
- **F2** `ranef` values are exactly `pp$b(1)` reshaped (`matrix(.., byrow = TRUE)`),
  `fitted` exactly `resp$mu`, `residuals` exactly `y - mu` (one IEEE subtraction
  on both sides): no operation-order question.
- **F3** `mkMerMod` only calls getters (`sqrL`, `wrss`, `beta`, `ldL2`, `ldRX2`, `u`),
  so the C++ state at the end of `lmer()` is that of the last devfun call. Since
  our devfun trace equals R's (Track C), `pp.b(1.0)` in `mkMerMod` equals R's
  later `ranef()` read.

## DESIGN decisions (options + choice)

- **E1 `ranef` shape.** R: named list (class `ranef.mer`) of `data.frame`s
  (rows = levels, columns = terms). Options: (a) dict of numpy matrices plus
  separate names; (b) dict of a small frame dataclass; (c) pandas (excluded,
  D9 B1). **Choice (b):** `ranef(m) -> dict[str, RanefFrame]`, keyed by grouping
  factor (a dict, not a dataclass, because the keys are data-dependent);
  `RanefFrame(columns: dict[term -> ndarray], row_names: list[str])`, i.e. a
  data.frame's list of columns plus `row.names`.
  `pandas.DataFrame(f.columns, index=f.row_names)` rebuilds R's frame. Row names
  are the levels as R prints them (`str()`; exact for strings and integers;
  shortcut for floats, where R prints `1` and we print `1.0`).
- **E2 `fitted`/`residuals` shape.** R: named numeric vector, names = model-frame
  row names. **Choice:** plain `np.ndarray` (D1). The names are always
  `"1".."n"` = index + 1 because there is no `na.action`/subset yet. The test
  checks this mapping against R's names. Revisit when `na.action` is ported:
  then R's names skip dropped rows and they must be carried.
- **E3 grouping-factor levels.** R keeps `reTrms$flist` (factors) and `ranef`
  reads `levels()`. Nothing in our `LFormula` kept the level labels, so I added
  `ReTrms.flist: dict[str, ndarray] | None = None` (levels only, not the per-row
  codes), set in `mkReTrms` (`{gname: levels}`). This is **outside my lane**
  (`modular.py` construction region belongs to Track F): 2 lines, trailing field
  with a default so other `ReTrms(...)` constructions keep working. It is the
  R-faithful route; the alternative was to recompute `np.unique(data[g])` in
  `lmer()`, which duplicates the level rule and also falls outside my region.
  Track F: keep `flist` when rewriting `mkReTrms`. Multi-term shapes need it.
- **E4 accessor state on `LmerMod`** (one marked block in `driver.py`): `cnms`,
  `flist` (levels), `b` (`pp$b(1)`), `y`, `mu`, as **copies taken in
  `mkMerMod`**. R reads `pp`/`resp` live from the reference objects, so in R a
  later devfun call on the same `pp` changes `ranef`/`fitted`; ours does not.
  This is the same bits for any normal use.
- **E6 `VarCorr` shape.** R: named list of `vcmat_us` matrices with attributes
  `stddev`, `correlation`; list attributes `sc`, `useSc`. **Choice (D3):**
  `VarCorrMerMod(groups: dict[str, VcMat], sc, useSc)`,
  `VcMat(cov, stddev, correlation, names)`. `cov`/`correlation` are ndarrays
  with `names` = their dimnames. `stddev` is a dict (named numeric vector ->
  dict, as `fixef`, C1). Class named `VarCorrMerMod` (R's `VarCorr.merMod`) so
  that `VarCorr` stays the function. Only `Covariance.us` is ported. `VarCorr`'s
  `sigma=` argument is not ported.
- `residuals(type=)`: "response" (default) and "working" (same branch in R);
  others raise `NotImplementedError`. `ranef(condVar=True)` raises
  `NotImplementedError`. `drop`, `whichel`, `scaled` are not ported.

## Not verified

- nc >= 3 `tcrossprod` order (F1); float grouping-factor labels (E1); more than one
  term, or two terms on one factor (`||`: `cnms` is a dict, so duplicate names
  cannot be represented; shortcut comment in `_terms`); `na.action` names (E2);
  R on a non-FMA CPU (F1); REML fits (Track D: `sigma` changes, the accessors
  read `m.sigma`, so should follow).

## Proposed doc changes

- `tests/fixtures/README.md`: add a `sleepstudy_accessors (Track E)` section
  pointing to its README (not edited: shared file).
- DESIGN D10 status / C1: list the new `LmerMod` fields (E4) and the accessor
  result types (E1, E2, E6).
- D9: `ReTrms.flist` (E3).

## New translation pitfalls (proposed for TRANSLATION_R_TO_PYTHON.md)

23. **R's matrix products go through BLAS, and BLAS may fuse multiply-add.**
    `tcrossprod(L)` for a 2x2 lower `L` gives `fma(t3, t3, t2*t2)` for `[2,2]`
    under OpenBLAS, not `t2*t2 + t3*t3` (16% of random inputs differ by 1 ulp).
    numpy's `L @ L.T` uses its own BLAS and kernel. **Check:** compare a few
    thousand random small cases with R bit for bit before trusting a product. A
    single model fit may not tell the two apart.
24. **`ans[lower.tri(ans, diag = TRUE)] <- v` fills column-major.**
    `np.tril_indices` is row-major: same order for 2x2, different from 3x3 on.
    **Check:** fill `1:6` into a 3x3 in both languages.
