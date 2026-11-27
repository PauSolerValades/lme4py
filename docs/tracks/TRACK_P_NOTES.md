Tests: `make -j8 && make shared && make test && /tmp/lme4venv/bin/python -m pytest -q` (Track P files: `tests/test_optimizers.py`, `tests/test_optimizers_allfit.py`, 64 tests; whole suite 1092 passed)

> Integrated into DESIGN, pitfalls and ROADMAP after merge;
> DESIGN entries are authoritative.
Repro: `PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_optimizers.R` (re-run: identical bytes, md5sum over `tests/fixtures/optimizers/`)

# Track P notes — WP-OPT (optimizers)

No escalation. Items 1, 2, 4, 5 done and bitwise equal to genuine R calls.
Item 3 (`nlminbwrap`, R's PORT `nlminb`) is **not ported**: stopped as the brief
says for a large Fortran library; size and effort below (no dependency needed, so
not an escalation). `optimx` is a separate CRAN package: out of scope (R itself
drops it from `allFit` when not installed, as on the oracle machine).

## Results (evidence)

All fixtures: `tests/fixtures/optimizers/` (README there), from genuine R calls,
traced with `base::trace()` (inserted code only; each traced fit `identical()`
to an untraced one). "Bitwise" = every devfun call (phase, theta, deviance),
fixef, theta, sigma, logLik, devcomp `cmp`, optinfo (optimizer, feval, conv,
message, control, warnings, val, derivs, lme4 messages/code) and R's
warnings/messages in order — 0 ulps / identical text.

| item | what | evidence |
|---|---|---|
| 1 | `lmerControl(optimizer="bobyqa")` (minqa, Track M's port) through optimizeLmer/optwrap | 6 fits bitwise: sleepstudy ML (87 calls) / REML (121), penicillin crossed REML (48), singular ML with restart_edge probes (118), optCtrl rhobeg/rhoend/npt (126), maxfun=20 exhausted (warnings, conv 1, lme4 code -1) |
| 1 | optwrap's bobyqa `rhobeg`/`rhoend` defaults | they apply only with `adj=TRUE` (nlmer/glmer second round); ported with the Nelder_Mead `xst`/`xt` tweak; genuine `lme4:::optwrap(..., adj=TRUE)` calls bitwise (129 / 290 calls) |
| 2 | lme4's C++ Nelder-Mead: `src/core/optimizer.{h,cpp}` verbatim (change log in each file), C API v5 `lme4_NelderMead_*` = CALLDEF `NelderMead_*`; R's `Nelder_Mead` wrapper in `lme4python/optimizer.py`; `optimizer="Nelder_Mead"` | 7 fits bitwise: sleepstudy ML (304 calls) / REML (217), penicillin (102), singular (255), optCtrl xst/xt/FtolAbs/FtolRel (260), maxfun=40 (NM.result -4 -> warning, conv 4), 3-term crossed model, 6 parameters (545 calls, incl. check.boundary) |
| 4 | `start=`: numeric, `list(theta=)`, `list(theta=, par=)` ("ignoring start$theta"), a start skipping the `(1|f)` start values; 6 getStart error messages | 4 fits bitwise + 6 messages identical (`start_errors`) |
| 4 | `verbose=`: nloptr `print_level` 1/3, `verbose > 10` ("computing derivatives"), restart message, minqa iprint 1/2/3 and user iprint 5, Nelder-Mead 1/2/3 | 11 fits bitwise, console text byte-identical (`verbose.txt`) |
| — | `lmerControl(optimizer=None)` ("no optimization") and `optimizer="none"` error | 1 fit bitwise + message |
| 5 | `allFit(m)`, `summary_allFit`, `print_allFit` | 3 models (sleepstudy REML, penicillin ML, a fit with a control): each of our 4 fits (bobyqa, Nelder_Mead, nloptwrap NLOPT_LN_NELDERMEAD / NLOPT_LN_BOBYQA) bitwise vs R's corresponding fit (fixef, theta, logLik, sigma, sdcor, optinfo, optCtrl), summary table (fixef/theta/sdcor/llik/feval + names), verbose lines; print text vs R's print of R's own fits minus nlminbwrap |

Controls (each run, each fails as expected): optimizer choice; bobyqa rhobeg 1 ulp
(call #3), npt (call #7), maxfun (call #22); NM vs bobyqa (call #2); NM xst (call
#2), xt (call #200), maxfun (call #42); start 1 ulp (call #1); list(par) vs theta
(missing message); mkLmerDevfun ignoring `start` (call #0); verbose level for NM,
bobyqa, nloptwrap, and verbose 0; allFit maxfun and start_from_mle; optwrap adj
off. Also: the NelderMead class's R checks and the C boundary length check.

Commands run at the end (outputs):
- `make test` -> `PASS` (all C/C++ tests)
- `/tmp/lme4venv/bin/python -m pytest -q` -> `1092 passed`
- pyflakes: only the 4 pre-existing unused-variable/import notes (none undefined)
- import check: every module imports

## Findings

1. **Nelder_Mead's FtolAbs, FtolRel and XtolRel do nothing** (lme4 2.0-6): the
   C++ never calls `nl_stop::ftol`/`f()`, and R never sets `xtol_rel` (fixed
   1e-7). Upstream's `NelderMead_setFtol_abs` even calls `setFtol_rel`
   (ported verbatim), and `nl_stop`'s constructor leaves `ftol_abs`
   uninitialised — both invisible. Only `xst`, `xt`, `maxfun`, `MinfMax`,
   `iprint` act. Test: `test_nelder_mead_ftol_and_xtolrel_are_inert`.
2. optwrap's bobyqa `rhobeg = 2e-4, rhoend = 2e-7` are **adj-only** (glmer/nlmer);
   lmer uses minqa's own defaults (`rhobeg = min(0.95, 0.2 max|par|)`,
   `rhoend = 1e-6 rhobeg`).
3. Pitfall 19 holds for bobyqa and Nelder_Mead too: the optimizer's own warnings
   ("maxfun < 10 * length(par)^2 ...", "failure to converge in 40 evaluations")
   reach `optinfo$warnings`, optwrap's "convergence code ..." does not.
4. `Nelder_Mead`: `cmsg <- warning(sprintf(...))` — `warning()` returns its
   message, so the max-evaluations message is the warning text.
5. PyPI NLopt 2.11.0's `LN_NELDERMEAD` follows R's path bitwise (allFit), like
   `LN_BOBYQA` (D10).
6. `print.allFit` truncates the optimizer list to 77 chars + "...", then
   `strwrap` (width 72) and `cat(sep = "")` re-join the pieces **without** the
   space at the break (`NELDERMEAD,nloptwrap`). Ported (`_strwrap`), not reached
   by our 4-fit list.
7. `nlminbwrap` returns no `feval`, so R's optinfo `feval` is `NA`.

## nlminbwrap (item 3): not ported — size and effort

R's `nlminb` (stats, R 4.5.3) = `R/nlminb.R` (138 lines) + `src/port.c` (613
lines; the nlminb part — `Rf_divset`, `nlminb_iterate`, `port_nlminb`, BLAS
helpers — about 300) + the PORT library `src/portsrc.f` (12,730 lines, 69
routines). lme4's call (bounds, no gradient/Hessian) runs `DRMNFB`, whose call
closure is 23 Fortran routines, **2,827 lines / 1,517 statements**
(DRMNFB DRMNGB DS3GRD DD7DGB DD7DOG DL7UPD DL7TVM DL7IVM DL7ITV DL7VML DQ7RSH
DH2RFA DH2RFG DA7SST DRLDST DPARCK DR7MDC DV7DFL DV7SHF DV7VMP DW7ZBF I7SHFT
STOPX; `DIVSET` is replaced by port.c's `Rf_divset`), plus `ddot`/`dnrm2`/`dswap` from R's BLAS (OpenBLAS; reachable as
`linpack.py` does). Bitwise needs gfortran-order arithmetic (pitfall 61). Effort:
about one track item of Track M's minqa size (BOBYQA ~1,500 Fortran lines ->
1,256 Python lines + test problems). No new dependency. Alternative (needs the
owner: build change): compile R's `portsrc.f` + `port.c` into the core library
with the conda gfortran (`x86_64-conda-linux-gnu-gfortran` is present).
Until then `optimizer="nlminbwrap"` raises `NotImplementedError` and allFit
drops it (as R drops unavailable optimizers).

## DESIGN decisions (Track P)

- **P1 Nelder-Mead in C.** lme4's `src/optimizer.{h,cpp}` ported verbatim
  (`Rcpp::Rcout` -> `std::cout`, includes); C API v5: the 11 CALLDEF entries
  `NelderMead_Create/newf/setForce_stop/setFtol_abs/setFtol_rel/setIprint/
  setMaxeval/setMinf_max/value/xeval/xpos` + `_free`; `NelderMead_evals` (not
  in CALLDEF) and `Golden` (golden_* entries, not used by lmer) are not exposed.
  Boundary check added: all 5 vectors of length n (the core reads `xtol[i]`
  unchecked). `_capi.NelderMead` mirrors R's reference class (R's `stopifnot`
  messages). Options: Python re-implementation (not R's code) vs C port (chosen).
- **P2 C++ console output.** The Nelder-Mead `verbose` lines go from C++
  `std::cout` to the process's stdout (fd 1), as Track A mapped Rcout; Python
  flushes `sys.stdout` before each `newf` when printing, so the order is R's.
  Consequence: `contextlib.redirect_stdout` / Jupyter do not capture these
  lines (they do capture nloptwrap/bobyqa output, written to `sys.stdout`).
  Option for the owner: a console hook in the C API (not a CALLDEF entry).
- **P3 Other optimizers' console output** (nloptr `print_level`, minqa
  `iprint`, R `cat()`s) -> `sys.stdout.write` (R's console); `message()`s ->
  logger (C4).
- **P4 `start=`**: a numeric scalar/sequence/ndarray = R numeric vector; a
  `dict` = R named list (`theta`, `par`); a list of non-numbers / nested
  sequences = an unnamed R list (R's error); anything else R's "is not NULL, a
  numeric vector, or a list". `start`/`verbose` are recorded in `m.call` (R's
  call), so `update()`/`allFit` see them.
- **P5 `Nelder_Mead` result** keys as R's list, `NM.result` -> `NM_result` (C2).
  Shortcut: control names match exactly (R's `do.call` also partial-matches,
  e.g. `maxf`).
- **P6 allFit.** `AllFit(fits, fit, optCtrl, time)` (R's list + attributes; a
  failed fit is the exception, R's `catch.errs`); `summary_allFit ->
  SummaryAllFit` (matrices as ndarray + names, D1; dicts for named vectors);
  `print_allFit -> str` without R's `data:` line (H6). Unavailable optimizers
  (nlminbwrap, nmkbw, optimx) are dropped like R drops uninstalled ones;
  `parallel` not ported; `time` = `time.process_time()` (R `system.time`).
- **P7 `lmerControl(optimizer=None)`** = R's `NULL` (no optimization); `"none"`
  raises R's deprecation error (ValueError).

## Shared-structure changes

- `driver.mkLmerDevfun(lf, start=None)`: new argument (R's), skips the `(1|f)`
  start values when given. Readers: `lmer`; others call it without `start`.
- `driver.getStart(start, rho, nAGQ=0)`: implements R's getStart (was: raise).
- `driver.optwrap`: accepts `"Nelder_Mead"`; `adj=True` now acts (was ignored);
  verbose no longer raises; phase `"optimizer"` set before every optimizer call
  (nloptr still sets its own phases; traces of nloptwrap unchanged).
- `driver.lmer`: `optimizer=None` runs R's no-optimization path; `m.call` gains
  `start`, `verbose` when given (read by `compare.update`, `allfit`).
- `driver.NLoptR_Optimize`: prints nloptr's `print_level` lines.
- `minqa.bobyqa` (Track M's file, minimal local change): iprint printing
  (`calfun`, `minqit`, `minqir`, R's `cat()`s) instead of NotImplementedError;
  `_bobyqb`/`_bobyqa_f` take `iprint=0`.
- `_capi.CAPI_VERSION = 5` (library must be rebuilt: `make shared`).
- `Makefile`: `src/core/optimizer.cpp` appended to `CORE_SRC`.
- New modules `lme4python/optimizer.py`, `lme4python/allfit.py`; exports
  `Nelder_Mead, AllFit, SummaryAllFit, allFit, print_allFit, summary_allFit`.

## Not verified

- Nelder-Mead statuses -3/-2/-1 (`warnOnly`): unreachable from R's wrapper
  (force_stop never set; infeasible x0 throws in the constructor).
- bobyqa start adjustment away from bounds (finite bounds both sides; never for
  lmer) — still NotImplementedError.
- allFit with a failing fit (`[failed]`) and the `print_allFit` truncation path
  (> 80 chars; needs 5+ long names) — not compared with R.
- Nelder-Mead verbose output under `redirect_stdout`/Jupyter (P2).
- `verbose` together with check_boundary; minqa `force.start` printing (needs
  finite bounds).

## Proposed doc changes

- DESIGN D10: optimizers line -> "nloptwrap, bobyqa, Nelder_Mead (and None)";
  C2's "Only nloptwrap; other optimizers, verbose > 0, start raise" is obsolete.
- ROADMAP WP-OPT row: ✅ bobyqa, Nelder_Mead, start, verbose, allFit;
  ⬜ nlminbwrap (size above); optimx out of scope.

## DESIGN entry

## D18 — `DESIGN` Optimizers (Track P, WP-OPT) `DECIDED`

`lmerControl(optimizer=)` accepts `"nloptwrap"` (default), `"bobyqa"` (minqa
port, D17), `"Nelder_Mead"` (lme4's C++ `src/core/optimizer.{h,cpp}`, verbatim,
C API v5 `lme4_NelderMead_*` = CALLDEF `NelderMead_*`; R wrapper
`lme4python/optimizer.py`) and `None` (R NULL: no optimization). `start=` and
`verbose=` as R; `allFit`/`summary_allFit`/`print_allFit` (`lme4python/allfit.py`).
All bitwise vs genuine R (`tests/test_optimizers*.py`, fixtures `optimizers/`):
29 traced fits, 3 allFit runs, 2 `optwrap(adj=TRUE)` calls, console text.
- **P1** NM in C (CALLDEF mirror; `Golden`, `NelderMead_evals` not exposed).
- **P2** NM verbose lines: C++ `std::cout` -> fd 1 (not `sys.stdout`); other
  optimizers' output -> `sys.stdout`; messages -> logger (C4).
- **P4** `start`: number/sequence = numeric vector, dict = named list; kept in `m.call`.
- **P5** `Nelder_Mead` returns R's list (`NM_result`); exact control names (shortcut).
- **P6** `AllFit(fits, fit, optCtrl, time)`, `SummaryAllFit`; unavailable
  optimizers dropped as R drops uninstalled ones (nlminbwrap not ported:
  PORT closure 23 routines / 1,517 Fortran statements; optimx out of scope).
- **P7** `optimizer="none"` -> R's deprecation error.
Finding: NM's FtolAbs/FtolRel/XtolRel are inert in lme4 2.0-6.

## Pitfalls

## 69. An option can be accepted and do nothing

lme4's Nelder_Mead takes `FtolAbs`, `FtolRel`, `XtolRel`, but the C++ never
tests f-convergence and R never sets xtol_rel (and `setFtol_abs` sets ftol_rel).
**Check:** a control run with the option changed: if the trace is unchanged,
the option is inert — record it, do not "fix" it.

## 70. C/C++ console output bypasses `sys.stdout`

`std::cout` writes to fd 1; Python's `sys.stdout` has its own buffer and may be
redirected. Flush `sys.stdout` before calling C that prints, and capture fd 1 in
tests.
**Check:** compare the whole console text with R's `capture.output()`.

## 71. `warning()` returns its message

`cmsg <- warning(sprintf(...))` sets `cmsg` to the text (Nelder_Mead's
max-evaluations message).

## 72. A wrapper's defaults may apply only on one path

optwrap's bobyqa `rhobeg = 2e-4, rhoend = 2e-7` are set only with `adj = TRUE`
(glmer/nlmer); lmer runs minqa's own defaults.
**Check:** read the condition around a default before porting it as "the" default.

## 73. `strwrap()` + `cat(sep = "")` drops the space at each break

print.allFit shows `NELDERMEAD,nloptwrap` for `NELDERMEAD, nloptwrap`.

## ROADMAP status

- WP-OPT: ✅ `optimizer="bobyqa"` (lmer), ✅ `"Nelder_Mead"` (C++ port, C API v5),
  ✅ `optimizer=None`, ✅ `start=`, ✅ `verbose=`, ✅ `allFit` (+ summary, print),
  ✅ optwrap `adj` tweaks; ⬜ `nlminbwrap` (PORT nlminb: 23 routines / 1,517
  Fortran statements + ~300 lines of port.c; ~one track item, no dependency);
  optimx: out of scope (separate package).
