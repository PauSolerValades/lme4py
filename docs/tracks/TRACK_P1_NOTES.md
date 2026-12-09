Tests: `/tmp/lme4venv/bin/python -m pytest -q tests/test_plots_splom.py tests/test_plots_lmlist.py tests/test_p1_predict.py tests/test_p1_plots_audit.py` (full suite: `/tmp/lme4venv/bin/python -m pytest -q`)

> Integrated into DESIGN, pitfalls and ROADMAP after merge;
> DESIGN entries are authoritative.
Repro: `tools/regen_fixtures.sh gen_fixture_plots.R gen_fixture_p1.R` (or `PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_{plots,p1}.R`); GQN attempt: `tools/gqn_regen_attempt.R` (header: needs SparseGrid 0.8.2 in a temp lib)

# Track P1 — polish: splom, lmList plots, re-audit vs lme4 2.1-0, GQN at build time

**Escalated first:** `docs/tracks/ESCALATION_P1.md` — glmer fits with links lme4 evaluates
through R closures (`binomial(link = "cloglog")`, `poisson(link = "sqrt")`,
`inverse.gaussian`): R 2.1-0 fits them, we refuse; supporting them changes the C core.

## Results (evidence)

Every new value is bitwise equal to a genuine R 2.1-0 call, text byte-equal, R's warnings and
errors reproduced; each mechanism has a control that fails. New fixtures: 9 `plots/` case
directories added by `tools/gen_fixture_plots.R` (its older fixtures did not move: `git
status` clean after every re-run), new generator `tools/gen_fixture_p1.R` (`p1/`). Both are
byte-reproducible (re-run through `tools/regen_fixtures.sh`, `OPENBLAS_NUM_THREADS=1`).

| item | what | evidence |
|---|---|---|
| 1 | `splom_profile_data(pr, levels, conf, which, draw_lower, draw_upper)` = splom.thpr: na.omit, singular-fit warning, `get.which`, dropped failed splines (warning), R's single-variable error, `pfr` ranges, zeta-scale traces (`interpSpline` both ways), `cont()` contours (`periodicSpline` with LINPACK `qr.coef`, `predict(nseg = 101)`, `tauij` with libm cos), lower panels (traces, tau ticks of length `diff(current.panel.limits())/50` in the panel's own ±1.07·mlev viewport, contours), upper panels (the same curves through the backward splines) | `tests/test_plots_splom.py`: sleepstudy (6 params, 15 pairs), Penicillin (default, `which` + `draw.lower = FALSE`, `draw.upper = FALSE`, `logProf`), Dyestuff2 (singular warning), R's error; every drawing call of every cell + the cell's limits at the call, bitwise. Controls: other `conf`, a 1e-7 change of the lower viewport, `nseg` off by one, identity instead of the backward map |
| 1+ | `plot_ranef_data` / `plot_coef_data` with 3+ terms (lattice's default `splom(~ x)`) | `splom_ranef3`: `(Days + I(Days^2) | Subject)` ranef and coef, bitwise; control: column order |
| 2 | `plot_lmList4_data(x, form, abline, id, idLabels, grid)` (nlme's plot.lmList as lme4 registers it) and `plot_lmList4_confint_data(ci, order)` | `tests/test_plots_lmlist.py`: sleepstudy (default, id, idLabels, abline/grid; confint, `order`, `pool = TRUE`), sleepstudy reversed rows (origOrder blocks), grouseticks with 42 failed groups (NA residuals, R's NA-index quirk in the labels; R's confint error), cbpp binomial (R's panel error). Controls: row order instead of blocks, label order, NA entries dropped, `order` |
| 3 | re-audit (table below) | `tests/test_p1_predict.py` (9 GLMM fits, 4 newdata calls each + R's new-level error; restart_edge error; closure links), `tests/test_p1_plots_audit.py` (na.exclude / nested ids, two-term ranef, ties, conditioned forms, densityplot upper-bound search, NULL forward spline, varianceProf plots) |
| 4 | GQN at build time: **not possible** (time-boxed, finding 6); the data file stays | `tools/gqn_regen_attempt.R`: 0 of 4 hypotheses x 2 variants reproduce lme4's weights (best: 2,685 of 41,806 rows for d <= 3); `tests/test_helpers_gqdk.py` still bitwise |

Acceptance (end of track, this branch): for each of `debug`, `safe`, `fast`: `zig build
-Doptimize=$m` ok, `zig build test -Doptimize=$m` → PASS, `/tmp/lme4venv/bin/python -m
pytest -q` → `2562 passed, 22 skipped` (before the track: 2511 passed). `pyflakes
lme4python/` → only the 4 old notices (driver/rformat/rformula unused names); import check of
every module → ok.

### Item 3: re-audit against R 2.1-0

| candidate (source) | R 2.1-0 does | before | now |
|---|---|---|---|
| `predict(newdata)` of GLMMs, non-default links, Gamma/gaussian (Y3 notes) | works | link scale bitwise; **response differed** for logit (no ±30 clamp), probit (C++ link, not `pnorm(pmin(pmax(eta, -th), th))`), log (numpy exp, no `pmax(., eps)`) | `glmer.linkinv` = R 4.5.3 `make.link` per link (logit, probit, cauchit, cloglog, log, identity, inverse, sqrt, 1/mu^2): 9 fits bitwise (binomial logit/probit/cauchit/log, poisson log, Gamma inverse/log, gaussian log/inverse), eta up to ±90 |
| `predict(newdata)` for nlmer (Y3/N2) | still errors | R's text already (D41 N2-3, `nlmer_post/errors`) | unchanged |
| `id` labels, na.exclude fit (Z3) | works: NA ids give NA entries (`x[c(TRUE, NA)]`), labels from the model frame; no TRUE id + an NA → lattice panel error | NA ids dropped silently | ported (plot and qqmath; qqmath's label x uses `ppoints` of all values, R's naming quirk) |
| nested `(1 | a/b)` idLabels (Z3) | `interaction(b:a, a)` labels | — | already equal (verified) |
| two terms for one factor: dotplot / qqmath / plot(ranef) (Z3) | dotplot works; qqmath with condVar errors | dotplot equal; qqmath NotImplementedError | dotplot verified; qqmath raises ValueError with R's message |
| qqmath(ranef) with ties (Z3) | works | — | already equal (singular Dyestuff2: dotplot, qqmath ±condVar) |
| `plot(m, form | <column>)` non-grouping (Z3) | numeric → shingle, strips `{ v }`; factor → its levels, unused dropped | strips `"0"`; an RFactor column became one panel named by its repr | ported (sleepstudy `| Days`, cbpp `| period`, a level no row uses) |
| densityplot "try harder" bound (Z3) | works | — | already equal (`profile(alphamax = 0.1)`) |
| profiles with failed splines (Z3) | xyplot: raw-profile lines + "+" points + warning, `approx()` for the points; splom drops the parameter; densityplot with a failed backward spline errors | NotImplementedError | ported (NULL forward spline on Dyestuff; varianceProf of sleepstudy) |
| glmer `restart_edge` (Y2) | stops: "restart_edge not implemented for optimizeGlmer yet" | text without "yet"; `glmerControl(restart_edge = TRUE)` itself raised TypeError | R's text; glmerControl accepts every lmerControl field (glmer defaults) |
| glmer cloglog / sqrt / 1/mu^2 links | fits | RuntimeError "not supported" | **escalated** (ESCALATION_P1) |
| documented decisions (no change) | — | — | H6 (`Data:` line), E6/E9 (wheel tolerances), D39 (nlmer model API), M1-2 (`lmerControl(disp_method=)` accepted), Z3 `which` names in xyplot.thpr (R picks panels by locale order), plot.allFit still unregistered in 2.1-0 (NAMESPACE checked), plot(coef) with one varying column still errors (fixture regenerated under 2.1-0 by M1) |

Claims backed by fixtures that Track M1 regenerated under 2.1-0 (varianceProf failures,
dfbetas p = 1, summary(allFit) of diag(), GLMM profile errors) were re-checked by M1 already.

## Findings

1. **R 4.5.3's `seq.int(from, to, length.out)` equals `seq.default`'s `from + i*by`**
   (300 random cases, `plots/seq_int`); a symmetric fill differs on 2,592 of 15,600 values.
   Track Z3's "needs R's C seq.int" concern was unfounded: `_seq_len_out` serves both.
2. **R's stats-family link inverses clamp**: logit `eta < -30 → eps`, `> 30 → 1/eps`
   (C `logit_linkinv`); probit/cauchit clamp eta at `-qnorm(eps)` / `-qcauchy(eps)`; log is
   `pmax(exp(eta), eps)`. A formula without the clamps matches R until an extreme newdata.
3. **`residuals.glm(type = "deviance")` is 0 when `df.residual == 0`** (a saturated group
   in lmList): the formula gives ~1e-8. Fixed in `lmfit.glm` (`deviance_resid`).
4. **nlme's `fitted/residuals.lmList` return group blocks in `origOrder`**, not row order,
   while `getGroups()` (the default id labels) is in row order: on unsorted data R pairs
   labels with other observations' residuals. Ported as R does.
5. **lattice does not stop `print()` on a panel error**: `panel.error` writes the message
   in the panel and the panel's remaining calls are skipped (`if (any(<NA>))` in
   plot.merMod/plot.lmList panels). Recorded by tracing `panel.error`; the data function
   ends the panel's `draw` with `("error", {"message"})`.
6. **lme4's `GQN` weights are not SparseGrid 0.8.x output** (sym or full rules, raw or
   normalized by a long-double or double sum in either order): even the raw per-node sums
   differ for most entries from d = 3, k = 8 on, so the table comes from another
   implementation or accumulation order (lme4 says only "originally based on SparseGrid").
   Keep the shipped table (E8).
7. `densityplot(varianceProf(pr))` fails in R 2.1-0 ("missing value where TRUE/FALSE
   needed") after its "unreliable profiles" warning: the all-NA panel breaks lattice's free
   limits.
8. `Rplots.pdf` is tracked in git (committed by Track N2's anova commit d29ef6c); this
   track's generators no longer write it (plot.lmList4 reads `par("cex")`: wrapped in
   `pdf(NULL)`). Not removed here (not this track's file).

## DESIGN decisions taken (options + choice)

- **P1-1 splom structure.** Options: an n x n nested list; a flat cell list. Chose the
  flat list in R's drawing order (`i` row variable, `j` column variable, 0-based into
  `varnames`, `kind` lower/upper/diag/blank), each cell in D35's panel format; lower cells
  carry their own ±1.07·max(levels) limits (R's pushed viewport), upper/diag lattice's
  padded variable ranges. Data only (D34: renderers for tier 1 only); diagonal axis ticks
  (`pretty`, `panel.axis`) are left to the renderer.
- **P1-2 lmList plot names** `plot_lmList4_data`, `plot_lmList4_confint_data` (R's method
  names); `order` stays 1-based as R's (a coefficient position, not a row index).
- **P1-3 R's NA label** (`NA_character_`) is `None` in `text` labels; NA coordinates NaN.
- **P1-4 panel errors**: a draw entry `("error", {"message": <R's message>})` ends the
  panel, as lattice's `panel.error`; renderers ignore it.
- **P1-5 `glmer.linkinv`** is R's `make.link()` per link for every link (supersedes D32's
  "C++ link fallback outside the Y3 scope").
- **P1-6 conditioning columns**: numeric → lattice shingle (strip `{ v }`), factor → its
  levels with unused ones dropped, as `xyplot` does.
- **P1-7 `glmerControl(**kw)`** takes every `lmerControl` field; glmer's defaults apply
  only to fields not given (R's merControl).
- **P1-8 `densityplot_profile_data`** raises R's error after R's warning when a parameter is
  unreliable (R's plot cannot be built).

## Shared-structure changes

- Plot `draw` lists may end with `("error", {"message"})` (plots.py; read by
  `tests/test_plots.py::r_plot/diffs`, extended; `_draw_panel` ignores unknown kinds).
- `glmer.linkinv` results change for logit/probit/cauchit/log at extreme eta (callers:
  `prediction.predict(type="response")`, `prediction` simulate). All GLMM suites pass.
- `lmfit.glm`: `extra["deviance_resid"]` is all 0 when `df_residual == 0` (readers:
  `lmlist._resid`, `pooledSD`, `summary_glm`).
- `driver.glmerControl`: user values for restart_edge, boundary_tol, tol_pwrss, compDev,
  nAGQ0initStep, check_response_not_const now win (before: TypeError).
- `tests/test_plots.py`: `r_plot` understands the new `error` call; `diffs` compares
  `message` as text.

## Not verified

- splom renderer (none, D34); diagonal axes (`pretty` ticks) not ported.
- `splom(which = <integer positions>)` (refused, O2); `splom` on a GLMM profile.
- `plot_lmList4_data` with a non-default `form` (NotImplementedError), `id` as a formula.
- `approx()` with tied profile values (shortcut: raises); xyplot fallback with a NULL
  forward *and* `which=` (only the default which).
- The many "not verified" lines of earlier tracks that are not about 2.0-6 behaviour (e.g.
  influence with several group columns, se.fit on supernodal models, nlmer `na.exclude`):
  not re-run; they are port gaps, not stale claims.
- GHrule beyond nAGQ = 20: R 2.1-0 tabulates 100 orders (`fgq_rules`), we ship 20 — a gap,
  not audited further.
- Wheels (scipy-openblas): new tests not run on an installed wheel; splom/lmList paths use
  LINPACK `dqrdc2` (BLAS ddot), so wheel bits may move (E6 applies).

## Pitfalls

156. **`x[c(TRUE, NA)]` keeps an NA element.** plot.merMod's `x[ids]` with NA ids (na.exclude
     residuals) adds NA points and NA labels; dropping NA ids loses R's entries.
     **Check:** an na.exclude fit with `id =`, compare the text call's length.
157. **lattice does not stop on a panel error.** `if (any(<NA>))` inside a panel is caught
     by `panel.error`: the message is drawn, the panel's later calls vanish, `print()`
     succeeds. **Check:** trace `panel.error` when recording drawing calls.
158. **A stats family's link inverse clamps.** logit at ±30, probit/cauchit at
     `-qnorm(eps)`/`-qcauchy(eps)`, log at `pmax(., eps)`. **Check:** predict(newdata,
     type = "response") with eta beyond ±40.
159. **`residuals.glm` is 0 when there are no residual degrees of freedom.** **Check:** a
     saturated per-group glm in lmList.
160. **nlme's lmList fitted/residuals are in group blocks (origOrder), labels in row
     order.** **Check:** plot an lmList fitted to reversed rows.
161. **A numeric conditioning variable is a shingle.** Strips are `{ v }`, panels the
     sorted unique values. **Check:** `plot(m, form | <numeric>)`.
162. **A "needs the C version" note can be wrong.** R 4.5.3's `seq.int(a, b, length.out)`
     gives seq.default's bits. **Check:** random inputs vs R before porting a variant.

Update for pitfall 136 (GQN): SparseGrid reproduces lme4's nodes but not its raw per-node
weight sums either (finding 6), so no normalization order can fix it.

## DESIGN entry

### D42 — `DESIGN` Track P1: splom, lmList plots, re-audit vs 2.1-0 `DECIDED`

`plots.splom_profile_data` (splom.thpr incl. `cont()`'s periodic-spline contours),
3+-term `plot(ranef)`/`plot(coef)` (lattice splom), `plot_lmList4_data` (nlme's plot.lmList),
`plot_lmList4_confint_data`: bitwise vs R 2.1-0 draw-time calls (tests/test_plots_splom.py,
tests/test_plots_lmlist.py; fixtures plots/splom_*, lmlist_*). Re-audit of earlier
deviations (tests/test_p1_*.py, fixtures plots/audit_*, p1/): R's stats-family link
inverses with their clamps (`glmer.linkinv`, supersedes D32's C++ fallback), na.exclude id
labels with R's NA entries, lattice panel errors, shingle/factor conditioning, the profile
fallbacks (NULL spline, failed backward spline), glmer restart_edge text, glmerControl
fields. GQN stays shipped data (E8): lme4's weights match no SparseGrid 0.8.x variant
(tools/gqn_regen_attempt.R). Closure links (cloglog, sqrt, 1/mu^2): ESCALATION_P1.
- **P1-1** splom = D35 plot dict + `varnames`; `panels` = cells in R's order with `i`, `j`
  (0-based), `kind` (lower/upper/diag/blank), own `xlim`/`ylim`; data only (D34).
- **P1-2** `plot_lmList4_data`, `plot_lmList4_confint_data(ci, order)` (order 1-based as R).
- **P1-3** R's NA label = None. **P1-4** panel error = draw entry `("error", {"message"})`.
- **P1-5** `glmer.linkinv` = R's make.link per link. **P1-6** numeric conditioning = shingle
  (`{ v }`), factor levels with unused dropped. **P1-7** glmerControl takes lmerControl's
  fields. **P1-8** densityplot with an unreliable parameter: R's warning then R's error.
- Supersedes D35 Z5's "no failed-spline fallback, no splom, no lmList plots".

## ROADMAP status

- Track table: P1 (Claude) — merged-ready; splom.thpr + 3-term plot(ranef) data, lmList plot
  data, re-audit vs 2.1-0 (GLMM link inverses, plot NA/label/conditioning/profile
  fallbacks), GQN regeneration disproved (table stays); ESCALATION_P1 (closure links).
- WP-DIAG plots: splom.thpr ✅ (data), plot.lmList4(.confint) ✅ (data); ⛔ diagonal axes of
  splom (renderer's job).
- WP-GLMM: predict/simulate response scale for every link ✅; fitting cloglog / sqrt /
  1/mu^2 👤 (ESCALATION_P1).

## Proposed doc changes

- DESIGN D35 Z5 and D32: point to D42 (limits removed; linkinv superseded).
- AGENTS.md / fixtures README: `tools/gen_fixture_p1.R` is a new generator (README updated).
