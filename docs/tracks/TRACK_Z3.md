# Track Z3 — plot data (bitwise vs R) + tier-1 matplotlib renderers

Rules: `docs/tracks/COMMON.md` (commit after every verified step).
Build `zig build`, pytest `/tmp/lme4venv/bin/python -m pytest -q`.
**Read DESIGN D34 first: it is the owner's decision and fixes the API shape.**
Parallel tracks Z1 (GLMM profile/bootMer) and Z2 (helpers) edit
`__init__.py`/`inference.py` too: put your code in a new module
`lme4python/plots.py`, and only append export lines elsewhere.

## Goal

1. `*_data` functions (pure numpy, no matplotlib) returning exactly what R's
   lattice object holds and its panel function draws, for **all 12** lme4 plot
   methods if feasible, tier 1 first:
   - tier 1: `plot.merMod` (default form: pearson residuals ~ fitted, its
     reference line; the `id`/`idLabels` outlier labels), `qqmath.merMod`,
     `dotplot.ranef.mer` (+ `plot.ranef.mer`; condVar intervals, R's ordering,
     one panel per term, `level`, `transf`), `qqmath.ranef.mer`,
     `xyplot.thpr` (profile points **and** the spline curves its panel function
     computes at draw time: port that panel code; `splines.py` exists);
   - tier 2 (data only): `densityplot.thpr`, `splom.thpr`, `plot.coef.mer`/
     `dotplot.coef.mer`, `plot.lmList4`/`plot.lmList4.confint` (only if Z2's
     `lmList` is merged when you get there — otherwise list it as not done),
     `plot.allFit`, `plot.summary.mer`. Skip any whose data part is infeasible,
     and say why.
   Return: plain dicts/ndarrays per panel, keeping R's panel order, names and
   axis labels (DESIGN entry for the exact structure).
   `plot(model, form)` with a custom formula: support only the default form
   plus `resid(., type="pearson") ~ fitted(.) | <factor>` if easy; otherwise
   raise NotImplementedError naming what is supported.
2. Tier-1 renderers only, exactly per D34: `import matplotlib` inside the
   function, clear ImportError (`"install matplotlib to draw; the data is
   available via <name>_data()"`), `ax=None` / `axes=None`, return the Axes.

## Fixtures (genuine R; generator under tools/; D8)

From the trellis objects (`p$panel.args`, `p$panel.args.common`, `xlab`,
`ylab`, `main`, strip/condition levels) for sleepstudy (lmer), cbpp (glmer)
and Penicillin (crossed); for profile panel curves, record the values the panel
function computes (instrument it in the R generator, do not re-derive them).

## Acceptance

1. Every `*_data` output bitwise vs R (values, order, labels byte-equal).
2. Renderers: install matplotlib into the dev venv
   (`/tmp/lme4venv/bin/pip install matplotlib`, owner-approved, test-time only);
   tests assert the artists hold exactly the `*_data` arrays
   (`get_xydata()` bytes) and labels equal R's strings; no pixel comparison.
   Also run the renderer tests in a venv *without* matplotlib (mktemp -d):
   they must skip, and calling a renderer must raise the clear ImportError.
3. A control per mechanism; `zig build test`, full pytest, pyflakes + import check
   (`lme4python` must import without matplotlib).
4. Notes with DESIGN / pitfalls / ROADMAP blocks (D35+, pitfall 118+; Z1/Z2 may
   take numbers too: the integrator renumbers).
