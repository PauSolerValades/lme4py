Tests: `make -j8 && make shared && make test && /tmp/lme4venv/bin/python -m pytest -q` (Track S files: `tests/test_nlminb.py`, `tests/test_nlminb_lmer.py`, 60 tests; whole suite 1294 passed)

> Integrated into DESIGN, pitfalls and ROADMAP after merge;
> DESIGN entries are authoritative.
Repro: `PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_nlminb.R` (re-run: identical bytes, md5sum over `tests/fixtures/nlminb/`)

# Track S notes — WP-OPT: nlminbwrap (R's nlminb, PORT library)

No escalation. Acceptance holds: `stats::nlminb` and
`lmerControl(optimizer = "nlminbwrap")` are bitwise equal to genuine R.

## Results (evidence)

| what | evidence |
|---|---|
| `lme4python/nlminb.py`: R 4.5.3 `nlminb.R` (`nlminb`, `port_msg`, `port_cpos`, pmatch of control names), `port.c` (`Rf_divset`, `port_nlminb` loop, `nlminb_iterate`, C utilities: `dd7tpr` = OpenBLAS ddot, `dv2nrm` = OpenBLAS dnrm2, `dv2axy`, `dv7cpy` memmove, `dv7ipr`, `dv7scp`, `ditsum`), and the PORT Fortran of the bounded, derivative-free path: DRMNFB + its closure (22 routines, 1,517 Fortran statements) | 27 genuine `stats::nlminb` calls (`tests/fixtures/nlminb/<case>/`): **every objective call's x and f, and R's whole PORT state (`iv`, `v`) at every call**, plus par, objective, convergence, iterations, evaluations, message, warnings (in order) and the `trace=` console text — all bitwise / byte-exact. Covers every convergence code nlminb can return here: 3, 4, 5, 6, 7, 8, 9, 10, 65, 82, the out-of-range-control message, NA objective values (warnings), start outside the bounds, a fixed variable (lower == upper), all variables on a bound, step flips near a bound, every control element (eval.max, iter.max, trace, abs.tol, rel.tol, x.tol, xf.tol, step.min, step.max, sing.tol, scale.init, diff.g), `scale`, pmatch'ed / unknown names |
| `nlminbwrap` (lme4 2.0-6 utilities.R) + the `nlminbwrap` branch of `driver.optwrap` (incl. optwrap's "'verbose' not yet passed" warning) | 12 traced genuine `lmer()` fits (`lmer_<case>/`): every devfun call (phase, theta, deviance), fixef, theta, sigma, logLik, devcomp, optinfo (optimizer, feval NA, conv, message, control, warnings, derivs, lme4 messages/code), conditions in order, console text — bitwise. Shapes: sleepstudy ML (132 calls) / REML, penicillin crossed REML, 3-term crossed slope model ML (6 parameters), singular ML (restart_edge), `(1 | Subject)` on its bound (REML, and ML from `start = 1`, which hits the uninitialised-NRED path), `maxfun` → eval.max (code 9: convergence warning, "Model failed to converge"), optCtrl rel.tol/iter.max/eval.max (singular convergence (7)), unknown control (nlminb's warning in optinfo$warnings), `verbose = 1`, `trace = 1` |
| differential check (debug aid, not a committed test: tests must not need R) | R's own compiled PORT (`stats.so`'s `drmnfb_`, called through ctypes outside R) vs the port on 3,000 random bounded problems (4 objectives, random bounds incl. narrow/fixed/one-sided, scales, controls): ~114,000 calls, the whole iv/v state and x bitwise equal at every call (NaN compared by position; see Finding 4) |

Controls (each run, each fails as expected): objective × (1 + 2^-52); an active bound
changed; eval.max / iter.max / rel.tol / diff.g / abs.tol / scale / trace changed by
one step; the uninitialised NRED emulated as NaN (one_dim's code changes 5 → 3) and as
0 (corner's code 3 → 5), and as NaN in lmer (`lmer_intercept_bound_start`'s message);
lmer: optimizer bobyqa instead, maxfun 11, rel.tol 1e-6 (trace differs at call #82),
trace 2, verbose 0 (the warning disappears).

Commands run at the end (outputs):
- `make test` -> `PASS`
- `/tmp/lme4venv/bin/python -m pytest -q` -> `1294 passed`
- `/tmp/lme4venv/bin/python -m pyflakes lme4python/` -> only the 4 pre-existing
  unused-variable/import notes (driver.py:502, rformat.py:129, rformula.py:867, :1033)
- import check -> every module imports

## Findings

1. **R's compiled DL7TVM is not the Fortran's sequential meaning under aliasing.**
   DRMNGB calls `DL7TVM(N, V(X01), V(L), V(X01))` (X and Y the same array). gfortran
   assumes dummy arguments do not alias and R's binary (`stats.so` `dl7tvm_`, gcc
   10.4) stores `X(I) = 0` *before* loading `Y(I)`, so in R the call yields zeros, not
   L'y. Ported as R's binary does (store, then load); the state at call #6 of every
   case showed it. The other aliased calls (DL7VML, DL7ITV, DV7VMP, DL7UPD with
   L = LPLUS) were checked in the disassembly: their order equals the source.
2. **DD7DGB reads an uninitialised local.** When an iteration starts with no free
   variable (PC <= 0, KA < 0), `V(NREDUC) = NRED` stores DD7DGB's never-set local.
   In R that stack slot holds a heap pointer left by R's evaluator: a positive
   subnormal that changes with every R process (ASLR: 0x0.05b6b7d0886ap-1022,
   0x0.059093052d6ap-1022, ... in three runs). DA7SST's relative-convergence test
   then sees a tiny positive NREDUC, so R's convergence code depends on it (a 1-D
   problem ending on its bound: "both X-convergence and relative convergence (5)";
   a `(1 | Subject)` lmer fit reaching theta = 0 from `start = 1` too). Emulated
   with a fixed positive subnormal (DESIGN S3); the generator writes NA for that
   value (it is not reproducible) and lists the calls; the tests require ours to be
   a positive subnormal there and everything else bitwise.
3. **A recorder can normalise what it records (pitfall 40 again).** The first
   generator copied R's state with `v + 0`, turning R's -0 into +0; two cases then
   "differed" in a signed zero. Copy by subsetting (`v[seq_along(v)]`). Found by
   calling R's own `stats.so` routines through ctypes.
4. NaN payload/sign bits differ (hardware default NaN vs `math.nan`) only for
   degenerate inputs (a variable with lower = upper = -Inf); compared by position.
5. `nlminb`'s `ngettext(length(nap), ...)` counts all control names, not the
   unknown ones: one unknown name among several gives the plural "elements".
6. R's `port_nlminb` evaluates the objective once more after PORT reports
   convergence (the do-while evaluates before testing `iv[1]`), at the returned
   par; and `nlminbwrap` returns `fval`, not `value`, so optwrap's deriv12
   re-evaluates the optimum (pitfall 18), then the reset call.
7. Branches never reached by the 27 R cases nor the 3,000 random problems: in
   DA7SST the TOOBIG / model-switch / stage paths (nlminb sets TOOBIG only while
   differencing → code 65; MODEL never switches for DMNG), DRMNGB's re-entry
   labels after convergence (R never re-enters), IRC 13/14, DS3GRD's
   `ALPHAI == 0`. Ported line by line, unverified.

## DESIGN decisions (Track S)

- **S1 Language: Python** (`lme4python/nlminb.py`), not C. Options: C translation
  in `src/` (new Makefile target, C API entries) / compile R's `portsrc.f` with
  gfortran (build change: owner) / Python. Chosen Python: Python floats are IEEE
  doubles with no contraction, so source-order arithmetic gives gfortran
  `-O2 -march=nocona`'s bits (no FMA in stats.so) without depending on our C
  compiler's flags (`-ffp-contract`); no C API version bump or Makefile change to
  merge; same style as Track M's minqa. Cost: speed (irrelevant next to devfun).
  Fortran 1-based arrays are lists with an unused element 0; array arguments are
  `(list, offset)` pairs because PORT passes slices of `V`.
- **S2 Port R's binary, not the Fortran's sequential meaning**, where they differ
  (DL7TVM under aliasing, Finding 1). Checked in the disassembly for every aliased call.
- **S3 Uninitialised NRED = a fixed positive subnormal (5e-310)** (Finding 2).
  Options: NaN (R never behaves so), 0 (Fortran zero-init guess: wrong code on
  `corner`), a positive subnormal (R's observed class, every process). Chosen the
  last: R's outcome (x path, f, codes) is reproduced; the bits of that one `v[6]`
  value cannot be (R's own differ per process).
- **S4 Scope:** problems with at least one finite bound and no derivatives (what
  nlminbwrap/lmer use). `nlminb` without finite bounds (PORT DRMNF/DRMNG/DS7GRD)
  and with `gradient`/`hessian` raise NotImplementedError.
- **S5 Result types:** `nlminb` returns R's list as a dict (`par` ndarray,
  `objective`, `convergence`, `iterations`, `evaluations = {"function",
  "gradient"}`, `message`); control names are R's (`"eval.max"`, ...), pmatch'ed as
  R; `trace=` lines go to `sys.stdout` (R's Rprintf; as P3). The unknown-control
  warning uses curly quotes (R's sQuote in the fixtures' UTF-8 locale, as M3).
- **S6 Export:** `lme4python.nlminbwrap` (lme4 exports it); `nlminb` stays in
  `lme4python.nlminb` (an R stats function, not lme4's).

## Shared-structure changes

- `driver.optwrap`: accepts `"nlminbwrap"`; the `print_level` control is now set
  only for `"nloptwrap"` (was: any optimizer other than bobyqa/Nelder_Mead — only
  nloptwrap reached it before); other optimizers with `verbose` get R's
  "'verbose' not yet passed to optimizer" warning, outside optinfo$warnings.
  Readers: `lmer`, `compare.refit`/`refitML`, `allfit`.
- `lme4python/__init__.py`: + `nlminbwrap` (import + `__all__`).
- New module `lme4python/nlminb.py` (imports `linpack.ddot/dnrm2`).

## Not verified

- Unbounded nlminb, gradient/hessian paths (not ported, S4).
- The unreached branches of Finding 7 (ported, never run against R).
- `allFit` still drops nlminbwrap (`allfit.UNAVAILABLE`, Track P's file and test
  `test_optimizers_allfit.py` expect it missing): proposed follow-up below; not
  changed here (not in this track's ownership; it changes an existing test).
- R's `$` partial matching in nlminbwrap's `control$maxfun` (e.g. a name
  `maxfuns` would match in R): exact name only (shortcut).
- `as.integer()` of out-of-range iv controls (R: NA with a warning).
- The uninitialised NRED in other R builds/platforms (always a pointer here).

## Proposed doc changes

- ROADMAP WP-OPT row: nlminbwrap ✅ (Track S).
- DESIGN D19 P6: "nlminbwrap not ported" is obsolete; allFit can now include it:
  remove `"nlminbwrap"` from `allfit.UNAVAILABLE` and update
  `tests/test_optimizers_allfit.py` (it asserts nlminbwrap is the one missing
  row; R's nlminbwrap fits are in those fixtures already) — a follow-up for the
  allFit owner.
- `tests/fixtures/README.md`: add `nlminb/<case>` (Track S) → `nlminb/README.md`.
- AGENTS.md "What bit-for-bit means": compiled Fortran may differ from the
  source's sequential meaning when arguments alias (Finding 1).

## DESIGN entry

## D21 — `DESIGN` nlminbwrap / PORT nlminb (Track S, WP-OPT) `DECIDED`

`lmerControl(optimizer="nlminbwrap")` and `lme4python.nlminb.nlminb` (R 4.5.3
stats::nlminb for bounded problems without derivatives: nlminb.R, port.c, PORT
DRMNFB + 22 routines) in Python (`lme4python/nlminb.py`). Bitwise vs genuine R
(`tests/test_nlminb*.py`, fixtures `nlminb/`): 27 nlminb calls (every call's x, f
and R's whole iv/v state), 12 traced lmer fits; plus 3,000 random problems vs R's
compiled stats.so (debug check).
- **S1** Python, not C (IEEE floats in source order = gfortran -O2 nocona, no FMA;
  no C API/Makefile change). ddot/dnrm2 via OpenBLAS (`linpack`).
- **S2** R's binary wins over the Fortran's meaning: DL7TVM with aliased X/Y
  stores X(I)=0 before reading Y(I) (zeros in R).
- **S3** DD7DGB's uninitialised NRED (R: a heap pointer = positive subnormal,
  different per process) emulated as 5e-310; fixtures write NA there.
- **S4** no finite bound (DRMNF) or gradient/hessian: NotImplementedError.
- **S5** `nlminb` returns a dict with R's names; control names R's, pmatch'ed.
- **S6** `nlminbwrap` exported (lme4 exports it).

## Pitfalls

## 82. Compiled Fortran may not mean what the source says when arguments alias

gfortran assumes dummy arguments do not alias. PORT calls `DL7TVM(N, X, L, X)`;
R's binary stores `X(I) = 0` before loading `Y(I)`, so R computes zeros, not L'x.
**Check:** for every call passing the same array twice, read the disassembly
(`objdump -d stats.so`) or call R's compiled routine through ctypes.

## 83. The oracle can read uninitialised memory and still decide the result

PORT's DD7DGB stores an unset local into `V(NREDUC)`; in R it is a heap pointer
(a positive subnormal, different in every process) and it decides the
convergence code. Reproduce the class R shows, record it, never fixture its bits.
**Check:** a value that changes between two R runs of the same call.

## 84. `x + 0` in a recorder turns -0 into +0

Record copies by subsetting (`x[seq_along(x)]`), not arithmetic (see 40).

## ROADMAP status

- WP-OPT: ✅ `nlminbwrap` (Track S: PORT nlminb in Python, bounded/no-derivative
  path; `nlminb` unbounded / with gradient ⬜, not needed by lme4); allFit still
  omits nlminbwrap (follow-up: remove it from `allfit.UNAVAILABLE` + Track P's test).
