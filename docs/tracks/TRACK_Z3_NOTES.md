Tests: `/tmp/lme4venv/bin/python -m pytest -q tests/test_plots.py tests/test_plots_render.py`

> Integrated into DESIGN, pitfalls and ROADMAP after merge;
> DESIGN entries are authoritative.
Repro: `PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_plots.R`

# Track Z3 — plot data (bitwise vs R) + tier-1 matplotlib renderers

## Results (evidence)

Module `lme4python/plots.py` (new; exports appended to `__init__.py`). Fixture
`tests/fixtures/plots/` (sleepstudy lmer REML, Penicillin crossed REML, cbpp glmer
binomial, `strip/`), generator `tools/gen_fixture_plots.R`: re-running it gives
identical bytes (md5 of all files compared before/after a re-run).

How R is recorded (nothing re-derived): each trellis object is printed to `pdf(NULL)`
with lattice's drawing primitives traced (`lpoints/llines/lsegments/ltext.default`,
`panel.abline`, `panel.grid`, in lattice's namespace and lme4's imports; a depth
counter keeps only the outermost call). So the fixture holds every call the panel
function makes at draw time, including the profile spline curves panel.thpr computes,
plus labels, strips, condition/factor levels, `panel.args`, lattice limits and
`current.panel.limits()` at draw time.

| R method | Python data fn (renderer) | cases | result |
|---|---|---|---|
| `plot.merMod` default, `id=`, `idLabels=` vector, `form = resid(., type="pearson") ~ fitted(.) \| Subject` | `plot_merMod_data` (`plot_merMod`) | 3 models x 3 + 1 | bitwise, labels byte-equal |
| `qqmath.merMod` (+ `id`) | `qqmath_merMod_data` (`qqmath_merMod`) | 3 x 2 | bitwise |
| `dotplot.ranef.mer` (condVar intervals, `level`, `main=FALSE`, `transf=exp`) | `dotplot_ranef_data` (`dotplot_ranef`) | 3 x 3 | bitwise, R's level order |
| `qqmath.ranef.mer` (with / without condVar) | `qqmath_ranef_data` (`qqmath_ranef`) | 3 x 2 | bitwise |
| `plot.ranef.mer` (1 term: qqmath, 2 terms: xyplot) | `plot_ranef_data` | 2 | bitwise |
| `xyplot.thpr` (default, `absVal`, `conf`+`which="theta_"`) incl. the 101-point spline curves | `xyplot_profile_data` (`xyplot_profile`) | 2 x 3 | bitwise |
| `densityplot.thpr` (default, `npts=51, upper=0.99`) | `densityplot_profile_data` | 2 x 2 | bitwise |
| `dotplot.coef.mer` | `dotplot_coef_data` | 3 | bitwise |
| `plot.coef.mer` | `plot_coef_data` | 3 | sleepstudy bitwise; Penicillin/cbpp: R errors, Python raises ValueError with R's message |
| `lme4:::plot.allFit` (ggplot2; `abbr` 16, 4) | `plot_allFit_data` | 2 | bitwise (ggplot_build positions), labels equal |
| profile strip labels (`stripExpr`) | `_strip_expr` | 11 names | byte-equal |

Renderers (D34): `import matplotlib` inside the function; without it:
`ImportError: install matplotlib to draw; the data is available via <name>_data()`
(shown in a fresh venv without matplotlib, and by a monkeypatched test in the dev venv).
`ax=None` single-panel / `axes=None` multi-panel (a flat sequence, one per R panel;
for a ranef list: all factors' panels in order), pyplot used only when not given.
`tests/test_plots_render.py` checks every artist against the `*_data` arrays
(`get_xydata()` bytes, LineCollection segments, `AxLine.get_xy1/get_slope`, axhline/
axvline data, text positions/strings) and labels/titles/tick labels against R's strings.

Controls (each mechanism can fail): wrong `id` level, missing default abline, other
`level`, numpy `exp` as `transf` (pitfall 115), alphabetical level order, xlim padding
off, other `conf`, `upper`, numpy exp in dnorm, a 1e-12 shift of drawn points, a
changed axis label, en_US collation of the allFit labels.

Acceptance commands (end of track):
- `/tmp/lme4venv/bin/python -m pytest -q` → `2009 passed, 22 skipped` (re-run on the final commit: same).
- `zig build test` → PASS.
- `/tmp/lme4venv/bin/python -m pyflakes lme4python/` → no undefined names (4 old
  unused-variable/import notices in driver/rformat/rformula, not this track's).
- import check of every module → ok; `import lme4python` does not load matplotlib
  (`test_import_does_not_load_matplotlib`).
- venv without matplotlib (mktemp -d): `32 passed, 1 skipped` (the render module skips).

## Findings

1. **Lattice's draw-time x range is not `x.limits`.** `current.panel.limits()` converts
   npc 0/1 to native through grid units: `lo + (hi - lo)` at the top, 1–2 ulps from
   `hi` (38 of 88 tier-1 panels). panel.thpr's spline grid `seq(max(lims[1], k1),
   min(lims[2], k2), len = 101)` uses it, so the curve's last points depend on it.
   Ported as `_panel_xrange`; checked on all 117 recorded panels.
2. **`xyplot.thpr`'s `which` by name is broken in R:** positions come from
   `levels(.par)` (sorted by the locale's collation) but index the splines (parameter
   order). `"theta_"`/`"beta_"`/None are order-independent and supported; names raise.
3. **`plot(coef(m))` fails in lme4 2.0-6** when only one coefficient varies
   (Penicillin, cbpp): `el[, keep]` drops to a vector. Python raises R's message.
4. **`plot.allFit` and `plot.summary.mer` are not registered S3 methods in 2.0-6**
   (`plot(allFit(m))` goes to plot.default and errors); plot.allFit needs ggplot2
   attached (`aes` unqualified). plot.summary.mer only `stop()`s ("FIXME -- not yet
   implemented"): no data to port.
5. ggplot's discrete axis sorts with the locale's collation (`Nelder_Mead` after
   `bobyqa` in en_US, before in C). The allFit fixture is made under
   `LC_COLLATE=C`, the order lme4python uses everywhere (D9 B2).
6. dotplot's level order: `reorder(factor(rownames), first column)` — factor() sorts
   the labels by the locale first, then a stable sort by value; ties keep that order.

## DESIGN decisions taken (options + choice)

- Z3-1 structure: plot dict `{"xlab","ylab","main","panels":[{"strip","x","y","draw"}]}`
  + `ylevels` for factor axes, `xlim` (lattice limits) for profile panels, `name` for
  profile panels; `draw` = ordered list of lattice primitives. Options: semantic keys
  per plot (x, lower, upper, ...) vs a primitive list. Chose the primitive list: it is
  what R draws, one generic renderer, one generic test against R's trace.
- Z3-2 R lists of trellis objects (`dotplot(ranef)`, `qqmath(ranef)`, `plot(ranef)`)
  → dict factor → plot dict; their renderers take one flat `axes` sequence and return
  dict factor → list of Axes.
- Z3-3 `plot_merMod` takes both `ax` (single panel) and `axes` (when `form` has
  `| factor`); the wrong one raises TypeError (D34's rule applied per call).
- Z3-4 expression labels as R's deparse (`zeta`, `"|" * zeta * "|"`, `sigma[1L]`,
  `{    sigma[3L]}^2`); renderers show these strings as is (no mathtext).
- Z3-5 scalars R recycles (segment end `0`) are full arrays; `hline`/`vline` keep R's
  vector; NA segment ends are NaN (not drawn by the renderer).
- Z3-6 supported options: `id` numeric only (formula → NotImplementedError),
  `idLabels` None or a sequence; `form` only the default (+ `| var`); profile `which`
  only None/"theta_"/"beta_"; profile splines that failed → NotImplementedError
  (R's linear fallback not ported); 3+ ranef terms in `plot(ranef)` (splom) →
  NotImplementedError; `qqmath(ranef)` with several terms per factor →
  NotImplementedError (R 2.0-6 fails there).
- Z3-7 `transf`: any vectorised callable; for R's bits pass a libm-based exp.

## Not done / not verified

- `splom.thpr` (tier 2): not done. Feasible but large: needs `periodicSpline`
  (LINPACK QR), predict with `nseg`, R's C `seq.int`, the contour traces and the
  per-cell viewports (lower panels draw in a pushed ±1.07·mlev viewport); deferred.
- `plot.lmList4` / `plot.lmList4.confint`: not done — Z2's `lmList` is not on this
  branch.
- `plot.summary.mer`: nothing to port (R only stops; unregistered).
- Not run vs R: `id` labels with na.exclude fits, nested `(1|a/b)` idLabels (uses
  `m.flist["b:a"]` labels — unverified), multi-term-per-factor dotplot (postVar dict
  path), `qqmath(ranef)` with ties, a conditioned `plot(m, form)` on a non-grouping
  column, the densityplot "try harder" upper-bound loop, profiles with failed splines,
  other devices: `_panel_xrange` was verified on `pdf(NULL)` (7x7 in) only.
- Renderers' look is not checked (by design, D34).

## Shared-structure changes

None. Only appended export lines to `lme4python/__init__.py`.

## Proposed doc changes

- ROADMAP WP-DIAG line 21/108: plots ✅ (D34/D35) except splom.thpr, lmList plots.
- tests/fixtures/README.md: section added (plots/).

## DESIGN entry

### D35 — `DESIGN` Plot data structure + renderers (Track Z3) `DECIDED`

`lme4python/plots.py`: `plot_merMod_data`, `qqmath_merMod_data`,
`dotplot_ranef_data`, `qqmath_ranef_data`, `plot_ranef_data`, `xyplot_profile_data`,
`densityplot_profile_data`, `dotplot_coef_data`, `plot_coef_data`, `plot_allFit_data`;
renderers (D34) `plot_merMod`, `qqmath_merMod`, `dotplot_ranef`, `qqmath_ranef`,
`xyplot_profile`. Bitwise / byte-equal vs the drawing calls R makes when printing the
trellis objects (traced lattice primitives; fixtures `plots/`, tests
`tests/test_plots*.py`) on sleepstudy, Penicillin, cbpp.
- **Z1** plot = `{"xlab", "ylab", "main", "panels": [{"strip", "x", "y", "draw"}]}`
  (+ `ylevels`, profile `xlim`/`name`); `draw` = R's primitives in order: grid,
  points, lines, segments, text, abline (a, b), hline, vline. R lists of plots → dict.
- **Z2** expression labels = R's deparse; recycled scalars = full arrays; NA = NaN.
- **Z3** renderers: single panel `ax`, multi `axes` (flat, one per R panel); plot_merMod
  takes the one matching its panel count. matplotlib never imported at module level.
- **Z4** lattice's draw-time range = `lo + (hi - lo)` (grid units), not `x.limits`.
- **Z5** limits of the port: numeric `id`, default form (+ `| var`), profile `which`
  None/"theta_"/"beta_", no failed-spline fallback, no splom (`splom.thpr`,
  3-term `plot(ranef)`), no lmList plots; `plot(coef)` with one varying column raises
  R's error; plot.allFit labels in code-point order (D9 B2).

## Pitfalls

118. **A drawing function may read limits through a unit conversion.** lattice's
   `current.panel.limits()` is grid's npc → native conversion: the upper end is
   `lo + (hi - lo)`, not `hi`. Code computing from it (panel.thpr's spline grid) sees
   that value. **Check:** record `current.panel.limits()` inside the panel, compare
   with `trellis$x.limits`.
119. **A selection can be by name in one order and applied in another.** xyplot.thpr
   matches `which` names against `levels(.par)` (locale-sorted) but indexes splines
   kept in parameter order. **Check:** `which = "<name>"` in R vs the panel shown.
120. **`df[, keep]` with one TRUE drops to a vector.** plot.coef.mer then fails.
   **Check:** a model where only one coefficient varies by level.
121. **A plot method may exist but not be registered.** `plot.allFit` and
   `plot.summary.mer` are not `S3method`s in 2.0-6; `plot(x)` reaches plot.default.
   **Check:** NAMESPACE, not the R/ sources.
122. **Discrete axes sort with the locale's collation** (ggplot2, `factor()`):
   `Nelder_Mead`/`bobyqa` swap between C and en_US. **Check:** generate the fixture
   under `LC_COLLATE=C` (D9 B2) and keep a control with the en_US order.
123. **A tracer must not record nested calls twice.** panel.abline(a, b) draws via
   panel.segments; tracing both without a depth counter records the line twice.

## ROADMAP status

- WP-DIAG item "Plots" (D34): ✅ tier 1 data + renderers (plot.merMod, qqmath.merMod,
  dotplot/qqmath/plot ranef, xyplot profile); ✅ tier 2 data: densityplot.thpr,
  dotplot.coef.mer, plot.coef.mer, plot.allFit; ⛔ plot.summary.mer (R has none);
  ⏳ splom.thpr (deferred, large); ⏳ plot.lmList4(.confint) (needs Z2's lmList).
