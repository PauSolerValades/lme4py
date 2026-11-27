# fixed — fixed-effects formula breadth (Track I, WP-FIX)

Generator: `tools/gen_fixture_fixed.R` (lme4 2.0-6, reformulas 0.4.4, nloptr
2.2.1 / NLopt 2.11.0, R 4.5.3, OpenBLAS 0.3.33). Re-running it gives identical
bytes (fixtures and the new `tests/data/fixed_*.csv`). Tests:
`tests/test_fixed_formula.py`.

Per case dir (format D8, `manifest.txt`): `X` (lFormula, column-major), `y`
(`model.response`, as double; R class in facts `y_class`), `offset`
(`model.offset(fr)`, only if the formula has `offset()`), `theta0`;
`trace_theta`/`trace_deviance`/`trace_phase` (every devfun call of a genuine ML
`lmer()`, phase codes as `sleepstudy_ml_opt/`), `optinfo_*` (derivs absent on a
singular fit), `fixef`, `theta`, `sigma`, `logLik`, `deviance` (ML) and
`reml_fixef`, `reml_theta`, `reml_sigma`, `reml_REMLcrit` (untraced default REML fit).
`facts.txt`: `formula`, `data`, `col_class_<col>` (`numeric`, `integer`,
`factor`, `ordered`, `logical`), `col_levels_<col>` (R levels of factor columns,
`\x1f`-separated), `contrasts_<var>` (a `contr.*` name or `matrix nrow ncol
values...` column-major), `y_class`, `lFormula_warnings`, `X_colnames`
(`\x1f`-separated: names contain spaces), optinfo text facts.

| dir | formula, contrasts | data (`tests/data/`) | devfun calls, feval |
|---|---|---|---|
| `contr_helmert` | `angle ~ recipe + temperature + (1 \| replicate)` recipe=contr.helmert temperature=contr.treatment | fixed_cake.csv | 19, 12 |
| `contr_matrix` | `angle ~ recipe + temp + (1 \| replicate)` recipe=matrix 3 2 1 0 -1 0.5 1 -1.5 | fixed_cake.csv | 21, 14 |
| `contr_poly_unordered` | `angle ~ recipe + temp + (1 \| replicate)` recipe=contr.poly | fixed_cake.csv | 21, 14 |
| `contr_SAS` | `total.fruits ~ amd * status + (1 \| gen)` status=contr.SAS | fixed_arabidopsis.csv | 26, 19 |
| `contr_sum` | `angle ~ recipe * temp + (1 \| replicate)` recipe=contr.sum | fixed_cake.csv | 21, 14 |
| `dot` | `Reaction ~ . + (1 \| Subject)` | sleepstudy.csv | 17, 10 |
| `explicit_levels` | `angle ~ recipe * temp + (1 \| replicate)` | fixed_cake_relevel.csv | 21, 14 |
| `factor_compare` | `total.fruits ~ I(status == "Normal") + I(amd != "clipped") + nutrient + (1 \| gen)` | fixed_arabidopsis.csv | 23, 16 |
| `factor_fn` | `angle ~ recipe + factor(temp) + (1 \| replicate)` | fixed_cake.csv | 20, 13 |
| `I_arith` | `Reaction ~ I(Days/2 - 1) + I(-Days^3/10) + (1 \| Subject)` | sleepstudy.csv | 21, 14 |
| `int_arith` | `I(total.fruits + 1L) ~ I(nutrient * 2L - 1L) + amd + (1 \| gen)` | fixed_arabidopsis.csv | 23, 16 |
| `interact_colon` | `angle ~ recipe:temp + (1 \| replicate)` | fixed_cake.csv | 21, 14 |
| `interact_fac_fac` | `total.fruits ~ amd * status + (1 \| gen)` | fixed_arabidopsis.csv | 26, 19 |
| `interact_num_fac` | `angle ~ recipe * temp + (1 \| replicate)` | fixed_cake.csv | 21, 14 |
| `interact_power` | `total.fruits ~ (amd + status + nutrient)^2 + (1 \| gen)` | fixed_arabidopsis.csv | 26, 19 |
| `I_square` | `Reaction ~ Days + I(Days^2) + (Days \| Subject)` | sleepstudy.csv | 69, 46 |
| `logical_col` | `total.fruits ~ clipped * nutrient + (1 \| gen)` | fixed_arabidopsis.csv | 23, 16 |
| `logical_expr` | `Reaction ~ Days + I(Days > 4) + (Days \| Subject)` | sleepstudy.csv | 73, 50 |
| `logic_ops` | `Reaction ~ I(Days > 2 & Days < 7) + I(!(Days > 4) & Days != 1) + (1 \| Subject)` | sleepstudy.csv | 22, 15 |
| `log_response` | `log(Reaction) ~ Days + (Days \| Subject)` | sleepstudy.csv | 80, 57 |
| `math_exp_sqrt_abs` | `Reaction ~ exp(Days/10) + sqrt(Days) + abs(Days - 4.5) + (1 \| Subject)` | sleepstudy.csv | 21, 14 |
| `math_log` | `Reaction ~ log(Days + 1) + (1 \| Subject)` | sleepstudy.csv | 23, 16 |
| `math_more` | `Reaction ~ log10(Days + 1) + log2(Days + 3) + log1p(Days^2) + expm1(Days/7) + log(Days + 2, base = 3) + (1 \| Subject)` | sleepstudy.csv | 23, 16 |
| `minus_one` | `Reaction ~ Days - 1 + (Days \| Subject)` | sleepstudy.csv | 187, 164 |
| `misc_fns` | `Reaction ~ log(Days + 1, 2) + I(Days * pi) + as.factor(Days > 4) + (1 \| Subject)` | sleepstudy.csv | 22, 15 |
| `nest_in` | `angle ~ temp %in% recipe + (1 \| replicate)` | fixed_cake.csv | 21, 14 |
| `nest_slash` | `angle ~ recipe/temp + (1 \| replicate)` | fixed_cake.csv | 21, 14 |
| `no_fixed` | `Reaction ~ 0 + (1 \| Subject)` | sleepstudy.csv | 52, 45 |
| `offset` | `Reaction ~ Days + offset(Days * 2) + (Days \| Subject)` | sleepstudy.csv | 76, 53 |
| `ordered_col` | `angle ~ recipe + temperature + (1 \| replicate)` | fixed_cake.csv | 20, 13 |
| `ordered_fn` | `angle ~ recipe * ordered(temp) + (1 \| replicate)` | fixed_cake.csv | 20, 13 |
| `ordered_nointercept` | `angle ~ 0 + temperature + recipe + (1 \| replicate)` | fixed_cake.csv | 20, 13 |
| `poly2` | `Reaction ~ poly(Days, 2) + (Days \| Subject)` | sleepstudy.csv | 69, 46 |
| `poly3_raw` | `Reaction ~ poly(Days, 3, raw = TRUE) + (1 \| Subject)` | sleepstudy.csv | 22, 15 |
| `poly_cake` | `angle ~ recipe + poly(temp, degree = 4) + (1 \| replicate)` | fixed_cake.csv | 23, 16 |
| `scale` | `Reaction ~ scale(Days) + (Days \| Subject)` | sleepstudy.csv | 76, 53 |
| `scaleX_warning` | `angle ~ recipe + I(temp^3) + (1 \| replicate)` | fixed_cake.csv | 21, 14 |
| `sqrt_response_int` | `sqrt(angle) ~ recipe + temp + (1 \| replicate)` | fixed_cake.csv | 22, 15 |
| `subtract` | `angle ~ recipe * temp - recipe + (1 \| replicate)` | fixed_cake.csv | 21, 14 |
| `zero_plus` | `angle ~ 0 + recipe + temp + (1 \| replicate)` | fixed_cake.csv | 21, 14 |

`no_fixed` (p = 0) is escalated (`docs/tracks/ESCALATION_I.md`): R's own
`ldRX2` is uninitialized memory there; its `reml_REMLcrit` holds R's value
(garbage ~1e-310 added to 1985.68, so the bytes have been stable).

Text/binary facts at this level:
- `terms.txt`: `terms(formula)` for 40 formulas (term.labels, intercept,
  response, variables as model.c's deparse1line, factors column-major, order,
  offset).
- `deparse.txt`: `deparse1(str2lang(text))` for 17 expressions.
- `contr_poly/`: `contr.poly(n)` for n = 2..12.

Data files: `fixed_cake.csv` (cake, `replicate` as the integer it labels, as
`shapes/cake`; `temperature` ordered: levels in facts), `fixed_cake_relevel.csv`
(recipe levels `C A D B`, D unused), `fixed_arabidopsis.csv` (Arabidopsis
`total.fruits amd status nutrient gen` + logical `clipped = amd == "clipped"`).
Written with `write.csv`, read back with explicit `colClasses` and checked
`identical()`; every fit is also checked identical on the read-back data.
