# random — random-effects breadth (Track J, WP-RE)

Generator: `tools/gen_fixture_random.R` (lme4 2.0-6, reformulas 0.4.4, nloptr
2.2.1 / NLopt 2.11.0, R 4.5.3, OpenBLAS). Re-running it gives identical bytes
(fixtures and `tests/data/sleepstudy_x.csv`). All fits ML (`REML = FALSE`).
Test: `tests/test_random_terms.py`.

`tests/data/sleepstudy_x.csv` = sleepstudy + `Half` (`"a"` for Days < 5, else
`"b"`), `x2 = (Days - 4.5)^2 / 10`, `Phase = paste0("p", Days %/% 3)`,
`fDays = paste0("d", Days)`; read back and checked identical.

| dir | formula | data | devfun calls |
|---|---|---|---|
| `acc_cake` | `angle ~ recipe + temp + (1 \| replicate)` | cake.csv | — |
| `acc_doublebar` | `Reaction ~ Days + (Days \|\| Subject)` | sleepstudy.csv | — |
| `acc_dyestuff` | `Yield ~ 1 + (1 \| Batch)` | Dyestuff.csv | — |
| `acc_intercept` | `Reaction ~ Days + (1 \| Subject)` | sleepstudy.csv | — |
| `acc_pastes` | `strength ~ 1 + (1 \| batch/cask)` | Pastes.csv | — |
| `acc_penicillin` | `diameter ~ 1 + (1 \| plate) + (1 \| sample)` | Penicillin.csv | — |
| `ar1_het` | `Reaction ~ Days + ar1(0 + Phase \| Subject, hom = FALSE)` | sleepstudy_x.csv | 186 |
| `ar1_hom` | `Reaction ~ Days + ar1(0 + Phase \| Subject)` | sleepstudy_x.csv | 55 |
| `crossed_slope` | `Reaction ~ Days + (Days \| Subject) + (1 \| Days)` | sleepstudy.csv | 90 |
| `cs_factor` | `angle ~ temp + cs(0 + recipe \| replicate)` | cake.csv | 124 |
| `cs_hom` | `angle ~ temp + cs(0 + recipe \| replicate, hom = TRUE)` | cake.csv | 64 |
| `cs_slope` | `Reaction ~ Days + cs(Days \| Subject)` | sleepstudy.csv | 115 |
| `diag_hom` | `Reaction ~ Days + diag(Days \| Subject, hom = TRUE)` | sleepstudy.csv | 24 |
| `diag_slope` | `Reaction ~ Days + diag(Days \| Subject)` | sleepstudy.csv | 42 |
| `dummy_default` | `angle ~ temp + (dummy(recipe) \| replicate)` | cake.csv | 202 |
| `dummy_one` | `angle ~ temp + (1 \| replicate) + (0 + dummy(recipe, "B") \| replicate)` | cake.csv | 43 |
| `dummy_two` | `angle ~ temp + (0 + dummy(recipe, c("C", "A")) \| replicate)` | cake.csv | 69 |
| `edge_structured` | `Reaction ~ Days + diag(1 \| Half) + (Days \| Subject)` | sleepstudy_x.csv | 81 |
| `factor_double` | `angle ~ temp + (recipe \|\| replicate)` | cake.csv | 154 |
| `factor_full` | `angle ~ temp + (0 + recipe \| replicate)` | cake.csv | 243 |
| `factor_numeric` | `Reaction ~ Days + (0 + Days + Half \| Subject)` | sleepstudy_x.csv | 242 |
| `factor_slope` | `angle ~ temp + (recipe \| replicate)` | cake.csv | 202 |
| `mixed_structs` | `Reaction ~ Days + (1 \| Subject:Half) + cs(Days \| Subject) + diag(1 \| Phase)` | sleepstudy_x.csv | 194 |
| `repeated_names` | `Reaction ~ Days + (Days \|\| Subject) + (1 \| Subject:Half)` | sleepstudy_x.csv | 87 |
| `three_cols` | `Reaction ~ Days + (Days + x2 \| Subject)` | sleepstudy_x.csv | 230 |
| `transform_dbl` | `Reaction ~ Days + (I(Days^2/10) + sqrt(Days) \|\| Subject)` | sleepstudy.csv | 79 |
| `transform_log` | `Reaction ~ Days + (log(Days + 1) \| Subject)` | sleepstudy.csv | 65 |
| `zero_slope` | `Reaction ~ Days + (0 + Days \| Subject)` | sleepstudy.csv | 21 |

`acc_<shape>`: accessors only, for the fits of `../shapes/<shape>` (lFormula and
trace are there). Other dirs (format D8, `manifest.txt`):

- lFormula: `X`, `y`, `Zt`, `Lambdat` (placeholder values = Lind), `Lind`,
  `theta0`, `par0` (lme4 2.x `reTrms$par`), `lower`, `upper` (par-length).
- `trace_theta`, `trace_deviance`, `trace_phase`: every devfun call of a genuine
  `lmer()`, traced as `../sleepstudy_ml_opt/`. The tracer records
  `rho$pp$theta + 0`, which turns `-0` into `+0` (cs with sd 0 and rho < 0
  gives `0 * rho = -0`): compare `theta + 0.0`.
- `optinfo_*`, `fixef`, `theta`, `sigma`, `logLik`, `deviance`.

Accessors (every dir): `ranef_<i>` (i = position in `names(ranef(m))`,
levels x terms), `VarCorr_sc`, `VarCorr_<i>_cov|stddev|correlation`,
`vcdf_<order>_vcov|sdcor` (`as.data.frame(VarCorr(m), order = "cov.last" |
"lower.tri")`), `fitted`, `residuals`.

`facts.txt`: `key<TAB>item<TAB>item...` (list items TAB-separated; the literal
`NA` is R's `NA`): `formula`, `data`, `col_class_<column>`, `X_colnames`,
`cnms_names`, `cnms_<i>`, `term_names`, `flist`, `flist_assign`, `nl`,
`levels_<i>`, `reCovs_class`, optinfo facts; accessor names: `ranef_names`,
`ranef_<i>_rownames|colnames`, `ranefdrop_<i>_kind|names` (`ranef(drop = TRUE)`),
`ranef_whichel_last`, `VarCorr_names`, `VarCorr_useSc`, `VarCorr_<i>_class|dimnames`,
`vcdf_<order>_grp|var1|var2`, `fitted_names`, `residuals_names`.

Other files:
- `covariance/`: lme4's `Covariance.{us,diag,cs,ar1}` methods (`hom` FALSE/TRUE,
  nc 1..4) on 40 random `par` each (`set.seed(3)`): initial par, bounds,
  thetaIndex, Lambdat dp/i, `getTheta`, `setTheta` (theta -> par; the last 3
  draws of cs/ar1 het nc >= 3 take its fallback branch), `getLambda`;
  `keys.txt` lists the keys.
- `tcrossprod/`: `c(tcrossprod(Li))` for 3000 random 3x3 and 4x4 `Li` (`set.seed(2)`).
- `deparse.txt`: `<source>\t<deparse(str2lang(source))>` for transform calls.
