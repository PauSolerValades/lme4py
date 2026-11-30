# compare — model comparison and multi-term summaries (Track M, WP-CMP)

Generator: `PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla
tools/gen_fixture_compare.R` (lme4 2.1-0, reformulas 0.4.4, Matrix 1.7-5, nloptr
2.2.1, minqa 1.2.8, R 4.5.3, width 80 / digits 7, UTF-8 locale). Re-running gives
identical bytes. Data: `tests/data/*.csv` read with the column classes Track J
recorded in `tests/fixtures/random/<src>/facts.txt` (the input the tests load).
Format D8 (`manifest.txt` + `.f8`/`.i4`); `facts.txt` = `key<TAB>v1<TAB>...`,
doubles `%.17g`, R `NA` written `NA`; `*.txt` = `capture.output()` of R's print.

| dirs | R calls | Python test |
|---|---|---|
| `multi_<case>` (14) | `summary`, `print`, `coef`, `getME(theta/par/lower/p_i/l_i/q_i/m_i/Tp)` of multi-term and structured-covariance fits | `test_compare_multiterm.py` |
| `pchisq` | `pchisq(x, df, lower.tail, log.p)`, 4307 random (x, df), every pgamma branch | `test_compare_pchisq.py` |
| `anova_<case>` (8) | `anova(m1, m2, ...)`: columns, heading, text, conditions (incl. REML refits) | `test_compare_anova.py` |
| `bobyqa` | `minqa::bobyqa` on 9 problems: every objective call, result, warnings | `test_compare_bobyqa.py` |
| `refitml_<case>` (5) | traced `refitML(lmer(...))`: every devfun call (phase, theta, deviance), fit, devcomp, optinfo, text | `test_compare_refit.py` |
| `refit_<case>` (5) | traced `refit(m, newresp)` (newresp stored) | `test_compare_refit.py` |
| `update_formula.txt`, `update_<case>` (5) | `update.formula(old, new)`; `update(m, ...)` fits and text | `test_compare_update.py` |
| `drop1_<case>` (4), `anova1_<case>` (3) | `drop1(m, ...)`, `anova(m)` tables and text | `test_compare_drop1.py` |

Trace phases (as `driver.PHASES`): 2 nloptr's x0 checks, 3 optimizer (for bobyqa
incl. minqa's check call `fn1(par)` and rval's final call), 4 deriv12, 5 optwrap's
reset call. refit/refitML build devfun with `mkdevfun` (no init call). The traced
refits are `identical()` to untraced ones (checked in the generator).
