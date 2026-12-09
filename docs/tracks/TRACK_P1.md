# Track P1 — polish: the leftovers no track has claimed

Rules: `docs/tracks/COMMON.md` (commit after every verified step; one step at a time).
Build `zig build` (debug/safe/fast must all be bitwise, AGENTS.md), pytest
`/tmp/lme4venv/bin/python -m pytest -q` (matplotlib is installed in the dev venv).
Upstream: lme4 2.1-0 at `/home/psoler/.local/src/lme4-2.1-0`; R oracle = main conda R
(generators keep `stopifnot(packageVersion("lme4") == "2.1.0")`).
DESIGN decisions in force: D34 (plots = `*_data` + thin optional renderers),
D39 (nlmer: callback; selfStart models + Python callables, **no** `deriv()` port),
H6 (no `Data:` line in printed text). Do not revisit them.

## Items, in this order. Each one is a step: verify it, commit it, next.

1. **`splom.thpr`** (profile scatter-plot matrix; Z3 deferred it as "feasible but
   large"): port the panel/contour computations into `plots.py` as
   `splom_profile_data` and note what the renderer leaves to matplotlib (scatter
   matrix, no contour panels that would need `periodicSpline`/`nseg` viewports).
   If a piece is genuinely infeasible, port the rest and say exactly what is missing.
2. **`plot.lmList4` / `plot.lmList4.confint`** data functions (`lmList` landed with
   Z2, so they are now possible).
3. **Re-audit the earlier deviations against lme4 2.1-0.** Some "we can't" or
   "different" notes were written while the oracle was 2.0-6 and simply never
   re-checked. Grep the notes and docs for such items and, for each, test what
   **R 2.1-0 actually does now**; where R works and we deviate, port it; where the
   deviation is a documented decision (H6, E6/E9 tolerances, D39 model API), list
   it with the decision id. Start with these candidates:
   - `predict(newdata=)` for Gamma/gaussian GLMM fits and non-default links
     (Track Y3 notes), and for nlmer (R 2.1-0 still errors: record R's text);
   - `id` labels for `na.exclude` fits and nested `(1|a/b)` `idLabels` (Z3 notes);
   - multi-term-per-factor `dotplot(ranef)` (postVar dict path), `qqmath(ranef)`
     with ties, conditioned `plot(m, form)` on a non-grouping column;
   - the `densityplot` "try harder" upper-bound loop; profiles with failed splines;
   - whatever else the notes list as "not run vs R" / "did not verify".
4. **`GQdk`/`GQN` at build time** (E8, owner preference): find out how lme4's table
   was produced. Z2 found the 1-D rules come from SparseGrid 0.8.2 (tabulated
   decimals) and that re-running `createSparseGrid` differs in the weights' last
   bits for 5 of the (d, k) cases. Time-boxed: if the exact summation order can be
   found (read SparseGrid's source; try the plausible orders and compare to lme4's
   stored numbers **bitwise**), generate the table in the build; otherwise keep
   shipping the data file and record the failed attempt in the notes. Either way,
   `GQdk` must stay bitwise vs R on every (d, k) tested.

## Out of scope (do not start)

`nlmer`'s R-broken features (D39 lists them), `deriv()` porting, releasing to
PyPI, macOS/Windows wheels, filing the upstream issues (owner steps).

## Fixtures and acceptance

Genuine R 2.1-0 fixtures for everything you add (generators under `tools/`, D8,
byte-reproducible). Values bitwise, text byte-exact, R's errors/warnings
reproduced. A control per mechanism. `zig build test` and the full pytest suite
green bitwise in debug, safe and fast; pyflakes + import check.
Notes with DESIGN / pitfalls / ROADMAP blocks (next free: D42, pitfall 156).
