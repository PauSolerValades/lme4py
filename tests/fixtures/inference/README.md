# inference — what users read after an lmer() fit (Track H, WP-INF)

Generator: `PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla
tools/gen_fixture_inference.R` (lme4 2.0-6, reformulas 0.4.4, Matrix 1.7-5,
R 4.5.3, options width 80 / digits 7). Re-running gives identical bytes.

| dir | R call |
|---|---|
| `sleepstudy_ml` | `lmer(Reaction ~ Days + (Days \| Subject), sleepstudy, REML = FALSE)` |
| `sleepstudy_reml` | `lmer(Reaction ~ Days + (Days \| Subject), sleepstudy)` |
| `singular_ml` | `lmer(y ~ Days + (Days \| Subject), sing, REML = FALSE)` (y of `sleepstudy_ml_opt/singular`) |
| `dyestuff_reml` | `lmer(Yield ~ 1 + (1 \| Batch), Dyestuff)` |
| `cake_reml` | `lmer(angle ~ recipe + temp + (1 \| replicate), cake)` |
| `intercept_ml` | `lmer(Reaction ~ Days + (1 \| Subject), sleepstudy, REML = FALSE)` |
| `maxeval_ml` | sleepstudy ML with `lmerControl(optCtrl = list(maxeval = 40))` (code 5 + lme4 message) |

Per case (D8): `manifest.txt` + `.f8`/`.i4` arrays (vcov and its raw dpoMatrix /
corMatrix slots, `unsc`, summary coefficients/residuals/AICtab, coef per group,
logLik/AIC/BIC/extractAIC/llikAIC, getME arrays incl. sparse `Zt`, `Z`,
`Lambdat`, `Lambda`, `A`, cov2sdcor/sdcor2cov); `facts.txt` (`key<TAB>v1<TAB>v2...`:
names, counts, predicates, formula deparse, formatVC character matrices column-major);
`summary.txt`, `summary_nocor.txt`, `summary_sd_digits3.txt`, `print.txt` =
`capture.output()` of `print(summary(m))`, `print(summary(m, correlation = FALSE))`,
`print(summary(m), ranef.comp = "Std.Dev.", digits = 3)`, `print(m)`.

`deparse.txt`: formula strings and R's `deparse(as.formula(.))`.
`rformat/`: R's `round`, `format(x, digits, nsmall)` (1500 random vectors,
`format.txt`, one line per vector, tab-separated), `zapsmall`, `quantile`,
`abbreviate` on random/selected input (`set.seed(20240601)`).
