# diagnostics/<case> (Track N, WP-DIAG)

Generator: `tools/gen_fixture_diagnostics.R` (reproducible: two runs give identical
bytes). Each case is a genuine `lmer()` on a `tests/data` CSV read with the column
classes in `facts.txt` (`col_class_*`; `arg_*` = extra R arguments, e.g.
`weights = w`, `na.action = na.exclude`). For lme4's own datasets the fit equals the
one on the package data (checked in R).

- `fixef`, `theta`, `sigma`: the fit (the Python fit must equal it first).
- `solveA_Lambdat`: `as.matrix(solve(getME(m, "L"), getME(m, "Lambdat"), system = "A"))`
  (Matrix's cholmod_spsolve).
- `postVar_<i>` = `attr(ranef(m)[[i]], "postVar")` (nc x nc x nlevels), or, for a factor
  with several terms, `postVar_<i>_<k>` per list element with names `postVar_<i>_names`;
  `postVardrop_<i>` = postVar of `ranef(m, drop = TRUE)[[i]]` (one-column factors).
- `resid_<type>[_scaled]` for response, working, pearson, deviance; `resid_names`;
  `resid_partial_error` (R's message).
- `hatvalues`, `cooks`, `rstudent` (+ `*_names`), `rankX` = `Matrix::rankMatrix(X)`.
- `rePCA_<i>_sdev|rotation|importance` (`summary()`'s matrix, its dimnames in facts).
