# confint — confidence intervals (Track O, WP-CI)

Generator: `PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla
tools/gen_fixture_confint.R` (lme4 2.0-6, reformulas 0.4.4, Matrix 1.7-5, nloptr
2.2.1, minqa 1.2.8, boot 1.3-32, R 4.5.3; ~2 min). Re-running gives identical bytes.
Format D8 (`manifest.txt` + `.f8`/`.i4`); `facts.txt` = `key<TAB>v1<TAB>...`, doubles
`%.17g`, R `NA` as `NA`, condition texts with newlines written as `\n`.
Data: `tests/data/*.csv` with Track J's column classes (`tests/fixtures/random/<src>/`);
`Dyestuff2.csv` = lme4's Dyestuff2 (singular fit), written by the generator.

| dir | R calls | Python test |
|---|---|---|
| `sleep_ml`, `sleep_reml`, `dyestuff`, `penicillin`, `dyestuff2`, `diag_ml` (`diag(Days | Subject)`, ML) | `confint(m, "Wald")` x 5 parm/level variants (`wald<k>`); `profile(m)`: table `prof` (+ `.par`, colnames, lower/upper), forward `fk/fc<i>` and backward `bk/bc<i>` splines, conditions; `confint(<profile>)` 95/90 %, `confint(m)`, `confint(m, parm=c(".sigma","(Intercept)"), level=0.9)`; `varianceProf`/`logProf` (`var_*`, `log_*`, or R's error); `bootMer(m, c(fixef, sigma), nsim=40, seed=101)` (`boot_t0/t/seed`, message tables), `confint(<bootMer>)` perc/norm/basic x 95/90 %, `confint(m, "boot", nsim=40, seed=202)` + conditions | `test_confint.py` |
| `qchisq` | `qchisq(p, df)`, 3014 random values (every qgamma branch) | `test_qchisq` |
| `splines` | `interpSpline`, `backSpline`, `predict` on 40 random monotone data sets | `test_splines` |
| `semichol` | `lme4:::semichol` on 16 correlation matrices (PD and singular) | `test_semichol` |
