# predict / simulate / RNG fixtures (Track L, WP-PRED)

Generator: `PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_predict.R`
(lme4 2.1-0, Matrix 1.7-5, R 4.5.3, `LC_COLLATE=C`; re-running gives identical bytes).
Format: DESIGN D8 (binary arrays + `manifest.txt`; text facts in `facts.txt`).
Test: `tests/test_predict.py`.

- `rng/`: 40 seeds (8 chosen incl. 0, -1, +-(2^31-1); 32 random): `.Random.seed`
  after `set.seed` (`state0`, 626 x 40), `runif(700)`, `rnorm(700)`, a mixed call
  sequence `rnorm/runif/rnorm` of per-seed lengths (`mixlen`, `mixed`) and the
  final state (`stateEnd`); `qnorm` on 1357 p values (both AS 241 tail branches).
- `matprod/`: R's `X %*% beta` (BLAS `dgemv`) on random X (300 x p, p = 2..6).
- `denovo/`: `mkDataTemplate` (rfunc = rnorm after set.seed), `mkParsTemplate`
  (names, values; also without data), `simulate(<formula>, newdata, newparams)`
  and its setParams errors.
- `<model>/` (sleepstudy, cake, cake_ftemp, penicillin, pastes, three_terms,
  structured): a genuine REML `lmer()` on `tests/data/<dataset>.csv` (classes in
  `col_class_*`), `fixef`/`theta`/`sigma`, then `pred_<name>` = `predict(m, ...)`
  and `sim_<name>` (n x nsim) + `simseed_<name>` (attr "seed") = `simulate(m, ...)`;
  the R arguments of each call are the fact of the same name; `newdata.csv`
  (`nd_class_*`), `newdata_bad.csv`; `err_*` = R's error messages.
