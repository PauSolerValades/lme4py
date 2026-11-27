# leftovers/ (Track U)

Generator: `OPENBLAS_NUM_THREADS=1 Rscript --vanilla tools/gen_fixture_leftovers.R`
(re-running gives identical bytes). Test: `tests/test_leftovers.py`.

Per case `<case>/`: a genuine `lmer()` fit (data `tests/data/<facts data>`, column
classes `col_class_*`), `vcov_full` = `as.matrix(vcov(m, full = TRUE))` with its
dimnames (`vcov_full_names`), and genuine `predict(m, ..., se.fit = TRUE)` calls
`se_<call>` (arguments as text; `newdata=<name>` = `<name>.csv`, classes
`ndclass_<name>`): `fit_<call>` / `sefit_<call>` (R's NA kept), or R's error
message `err_<call>`.

WP-INF leftovers per case: `terms(m)` (`terms_*`), `terms(m, fixed.only = FALSE)`
(`termsfr_*`), `terms(m, random.only = TRUE)` (`termsre_*`): variables, labels,
order, intercept, response, offset (text) and `factors` (i4); `model.matrix(m)`
(`mm_X`, colnames, assign, contrasts); `getME` `L` (x, perm), `ST_k`, `Tlist_k`,
`Ztlist_k` (csc), `mmList_k` (+ colnames, assign, contrasts), `devarg`,
`devfun_at` = devfun(devarg), devfun(1.1 devarg + 0.01) and, after those calls
(they move the fit's own C objects), `u`, `b`, `mu`, `RX`, `Lambdat@x`;
`glmer.nb.theta` and the names of `getME(m, "ALL")`.
