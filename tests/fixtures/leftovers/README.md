# leftovers/ (Track U)

Generator: `OPENBLAS_NUM_THREADS=1 Rscript --vanilla tools/gen_fixture_leftovers.R`
(re-running gives identical bytes). Test: `tests/test_leftovers.py`.

Per case `<case>/`: a genuine `lmer()` fit (data `tests/data/<facts data>`, column
classes `col_class_*`), `vcov_full` = `as.matrix(vcov(m, full = TRUE))` with its
dimnames (`vcov_full_names`), and genuine `predict(m, ..., se.fit = TRUE)` calls
`se_<call>` (arguments as text; `newdata=<name>` = `<name>.csv`, classes
`ndclass_<name>`): `fit_<call>` / `sefit_<call>` (R's NA kept), or R's error
message `err_<call>`.
