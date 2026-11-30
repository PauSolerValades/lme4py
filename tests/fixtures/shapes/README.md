# shapes — more lmer model shapes (Track F)

Generator: `tools/gen_fixture_shapes.R` (lme4 2.1-0, reformulas 0.4.4, nloptr
2.2.1 / NLopt 2.11.0, R 4.5.3). Re-running it gives identical bytes (fixtures
and `tests/data/*.csv`). All fits ML (`REML = FALSE`) on the lme4 dataset itself.

| dir | formula | dataset (`tests/data/`) | devfun calls | feval |
|---|---|---|---|---|
| `intercept` | `Reaction ~ Days + (1\|Subject)` | sleepstudy.csv | 24 | 17 |
| `dyestuff` | `Yield ~ 1 + (1\|Batch)` | Dyestuff.csv | 27 | 20 |
| `penicillin` | `diameter ~ 1 + (1\|plate) + (1\|sample)` | Penicillin.csv | 46 | 33 |
| `pastes` | `strength ~ 1 + (1\|batch/cask)` | Pastes.csv | 48 | 35 |
| `doublebar` | `Reaction ~ Days + (Days\|\|Subject)` | sleepstudy.csv | 42 | 29 |
| `cake` | `angle ~ recipe + temp + (1\|replicate)` | cake.csv | 21 | 14 |

Per dir (format D8, `manifest.txt`):

- lFormula: `X`, `y` (as double), `Zt`, `Lambdat` (placeholder values = Lind),
  `Lind`, `theta0`, `lower`.
- `trace_theta`, `trace_deviance`, `trace_phase`: every devfun call of a genuine
  `lmer()`, traced as in `sleepstudy_ml_opt/` (same phase codes; README there).
  Call 1 (`init`) shows the start theta: for all-`(1|f)` models it is
  `sqrt(v.rel)` from `mkLmerDevfun` (R/modular.R:690-701), except `pastes`,
  where `var(y) - sum(v) < 0` keeps theta = 1.
- `optinfo_*`, `fixef`, `theta`, `sigma`, `logLik`, `deviance`.

`facts.txt` (`key<TAB>value`): `formula`, `data` (CSV file), `col_class_<column>`
(R class of each CSV column: `numeric` -> float64, `integer` -> int64, `factor`
-> str), `X_colnames`, `cnms`, `flist`, `nl`, `levels_<grouping factor>`, and the
optinfo text facts.

Data files: the formula's columns, `write.csv`, read back with explicit
`colClasses` and checked identical (factors as labels). `cake$replicate` (a
factor with levels `1`..`15` in numeric order) is written as the integer it
labels: R's `factor()` of that integer has the same levels, while the labels as
strings would sort `1 10 11 ...` (DESIGN D9 B2). The generator checks that
`lFormula`/`lmer` on the read-back data equal those on the dataset (identical).
