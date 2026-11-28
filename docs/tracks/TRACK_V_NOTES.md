# Track V notes — E5: CHOLMOD error handler + C API warning channel

> Integrated into DESIGN, pitfalls and ROADMAP after merge;
> DESIGN entries are authoritative.

Tests: `make -j8 && make shared && make test && /tmp/lme4venv/bin/python -m pytest -q && /tmp/lme4venv/bin/python -m pytest -q -m slow`
Repro: `PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_cholmod_oom.R` (needs util-linux `prlimit`; ~30 s)

## What was done (option B of ESCALATION_U, owner decision E5)

1. **Handler in the core** (`src/core/lme4CholmodDecomposition.h`). R's constructor
   calls `R_MATRIX_CHOLMOD(start)` = Matrix's `M_cholmod_start`, which installs
   `R_MATRIX_CHOLMOD(error_handler)` (Matrix 1.7-5 `include/Matrix/stubs.c:519-545`,
   read from the installed Matrix). Ours: the `lme4CholmodDecomposition` constructor
   installs `chm_error_handler` with the same two formats
   (`CHOLMOD error|warning '%s' at file '%s', line %d`, `snprintf` like `Rf_warning`'s
   `vsnprintf`). State is thread-local (`chm_pending()`): warnings are queued; the
   first error is kept and thrown as `std::runtime_error` by `chm_check()` right after
   the CHOLMOD call returns (R longjmps out of CHOLMOD at the first error; later
   handler calls in the same call are ignored, as R never sees them). Checks after
   `analyzePattern` (hides Eigen's, adds the check), `factorize_p`, `solve`;
   `solveInPlace` no longer dereferences a NULL result.
2. **C API v7** (`src/lme4_capi.h`, `src/capi/lme4_capi.cpp`): `guard()` resets the
   messages at the start of each status-returning call and turns an unchecked pending
   CHOLMOD error into `LME4_ERR_RUNTIME`; `lme4_last_warning_count()`,
   `lme4_last_warning(i)` read the last call's warnings (NULL out of range).
   `LME4_CAPI_VERSION` 6 -> 7. Exports: `lme4_*` already covered by `exports.map`.
3. **Python** (`lme4python/_capi.py`): `CAPI_VERSION = 7`; `_check(status)` (called
   after every C call) first emits each warning with `warnings.warn(text)` (C4), in
   the core's order, then raises as before.
4. **`__FILE__` as R prints it**: Matrix compiles CHOLMOD from inside its CHOLMOD
   directory; we compile from the repo root. Makefile: `-fmacro-prefix-map=vendor/suitesparse/CHOLMOD/=`
   for vendor objects. Only string constants change: the disassembly of all 264
   vendor objects, built with and without the flag, is identical (relocation symbol
   annotations stripped): per object, `objdump -d --no-show-raw-insn X.o | tail -n +3 |
   sed "s/<[^>]*>//g" | md5sum` for the old-flags build vs `build/`: "264 SAME".
5. **Makefile bug fixed (pre-existing)**: `$(BUILD)/src/core/%.o $(BUILD)/src/capi/%.o: $(CORE_HDR)`
   is a recipe-less *pattern* rule, which GNU make treats as cancelling an implicit
   rule, not as adding prerequisites: editing `src/core/*.h` never rebuilt
   `predModule.o` (found because the handler did not take effect). Now
   `$(CORE_OBJ): $(CORE_HDR)`. Vendor objects now also depend on `Makefile`, so a
   flag change rebuilds them (cost: ~1 min with -j8 after any Makefile edit).

## Results (evidence)

- **Warnings, R-genuine** (`tests/test_leftovers.py::test_cholmod_warnings_as_R`, the
  former strict xfail, now a plain pass; fixture by Track U from R's devfun): at 5
  theta, warnings per devfun call byte-equal to R's, count and order
  (2, 2 at the degenerate theta; 0 at the normal one and at the two that end in R's
  "Downdated VtV" error). Control: the same test was `xfailed` (strict) on the
  baseline — no handler, no warnings.
- **Error path, R-genuine** (new): `tools/gen_fixture_cholmod_oom.R` runs a genuine
  lme4 devfun (500k rows, `(x1+...+x9|g)`, LamtUt 5e6 nnz) under an address-space
  limit (`prlimit` on R's own pid) scanned from VmSize + 3 x 60 MB down until Eigen's
  `std::bad_alloc`. R's CHOLMOD error: `CHOLMOD error 'out of memory' at file
  'Utility/t_cholmod_realloc.c', line 80`; R's devfun works again afterwards
  (`recovered TRUE`). Generator re-run 3 times: identical bytes
  (md5 396682ccc0e496592f2336f2ee765b42).
  `tests/test_cholmod_handler.py` (slow, `-m slow`, ~33 s): same model and scan in
  Python (RLIMIT_AS): RuntimeError with R's text byte-equal, every CHOLMOD error has
  R's form, no crash, devfun bitwise equal to before afterwards. `1 passed in 32.54s`.
- **Error path, C level, deterministic** (`make test-cholmod-handler`,
  `tests/c/test_cholmod_handler.cpp`): CHOLMOD's own allocator (SuiteSparse_config
  hooks; no test hook in lme4 code) fails at its k-th allocation: all 34 failure
  points of a sleepstudy `lmer_Deviance` return `LME4_ERR_RUNTIME` with
  `CHOLMOD error 'out of memory' at file 'Utility/t_cholmod_malloc.c', line 59` or
  `... 'Utility/t_cholmod_realloc.c', line 80` (the latter is R's genuine text, checked
  byte-equal); 10 failure points of `merPredDCreate` (analyze) too, no handle
  returned; afterwards the deviance is bitwise the same. Also the warning channel at C
  level (R's two texts, NULL out of range, reset on the next call).
  **Control**: the same scan on the pre-Track-V core (commit 08ef14a, built in
  /tmp): status 0 for k = 0..15 (CHOLMOD failure silently ignored; values only right
  because theta was unchanged) and **segfault (exit 139) at k = 16**.
- **Nothing else changed**: `make test` 7/7 PASS (incl. the new target); pytest
  `1856 passed, 20 skipped` vs baseline `1855 passed, 19 skipped, 1 xfailed` — the
  sorted `-rA` result lists differ only in that xfail -> pass and the new opt-in slow
  test (skipped by default); the warnings summary is identical (no other test meets a
  CHOLMOD warning). `pytest -m slow`: `33 passed` (large models, matrix slow cells,
  OOM). pyflakes: no undefined names (4 pre-existing unused-variable notes, not ours);
  import check of every module: ok.

## Findings

- **Sticky NaN after a degenerate theta, in R as here**: after `devfun(c(0,1e20,1e20))`
  R's devfun returns NaN at every later theta, including the optimum
  (`m <- lmer(Reaction ~ Days + (Days|Subject), sleepstudy, REML = FALSE); df <- getME(m,
  "devfun")`; `df(getME(m,"theta"))`, `df(c(0,1e20,1e20))`, `df(getME(m,"theta"))`,
  `df(c(1,0,1))` -> 1751.9393444889909, NaN, NaN, NaN); ours does the same
  (C test). Not caused by the handler (pre-existing behaviour of the port = R's).
  Not turned into a fixture (out of scope); worth one if someone touches it.
- R also recovers after a CHOLMOD out-of-memory despite the longjmp (it leaks the
  Eigen temporaries the longjmp skipped; we do not leak: the throw unwinds normally).
- Which CHOLMOD allocation fails depends on the headroom (malloc.c:59 vs
  realloc.c:80); in a genuine OOM R and we hit realloc.c:80 at most headrooms, Python
  occasionally malloc.c:59. The tests therefore check "R's text is among ours, all
  ours have R's form", not a per-headroom mapping.
- The pre-existing Makefile header-dependency bug (above) means earlier header edits
  in `src/core/` may have been tested against stale objects unless the build dir was
  clean; every track builds fresh in practice, so no evidence is affected that we know.

## DESIGN decisions taken (options + choice)

- **V1 warning channel API**: (a) `lme4_take_warnings()` returning one joined string;
  (b) count + indexed getter, reset per call like `lme4_last_error()`. Chose (b):
  no delimiter convention, mirrors `lme4_last_error`'s lifetime.
- **V2 where Python emits**: in `_check` (every C call), warnings before the
  exception (R prints warnings issued before an error too). `UserWarning`,
  `stacklevel=3`. Python's default filter shows a repeated warning once per code
  location, where R says "There were N warnings" — per C4, accepted.
- **V3 error semantics**: first error wins, later handler calls in that C call are
  ignored (R stops at the first). The exception is thrown after CHOLMOD returns, not
  from the handler (no C++ exception through C frames).
- **V4 `__FILE__`**: `-fmacro-prefix-map` (gcc >= 8 / clang >= 10) rather than
  stripping a prefix in the handler or compiling from inside CHOLMOD/.
- **V5 not R**: if `cholmod_solve` returns NULL without a handler call (only with a
  NULL Common, impossible here) we throw `"cholmod_solve failed"`; R would crash.
- **V6 OOM test opt-in** (`-m slow`, like test_matrix's slow cells): 30 s, ~2 GB.

## Shared-structure changes

- `lme4python._capi._check` now also emits the C call's warnings (who reads it: every
  `_capi` wrapper; no caller changes needed). `_capi.CAPI_VERSION` 7: a stale
  `build/liblme4core.so` (v6) raises ImportError — rebuild with `make shared`.
- No change to `Formula`, `ReTrms`, `LFormula`, `LmerMod`, `rformula`.

## Not verified

- An R oracle for a CHOLMOD error during `merPredDCreate` (analyze): only the C test
  (form and file/line from the same CHOLMOD source; the format is R's).
- Supernodal-path warnings (not posdef in the supernodal factorization reports a
  different file/line): same mechanism, not triggered on a large model.
- Concurrent threads using the channel: thread-local by construction, not tested.
- Non-Linux builds (`-fmacro-prefix-map` needs gcc >= 8 / clang >= 10; the OOM test
  needs /proc and RLIMIT_AS and is skipped elsewhere).

## Proposed doc changes

- DESIGN D6: replace "Open: R starts CHOLMOD through Matrix ..." and "No warning
  channel in the C API yet" with the DESIGN entry below; Status: "The
  `LME4_ERR_RUNTIME` path has never run" is outdated (Track R, and now CHOLMOD errors).
- `tests/fixtures/README.md`: add `cholmod_handler/oom/facts.txt` (text facts:
  formula, n, groups, nnz_LamtUt, error, errors_seen, recovered;
  `tools/gen_fixture_cholmod_oom.R`).
- AGENTS.md "Build and test": `make test` now includes `test-cholmod-handler`;
  `pytest -m slow tests/test_cholmod_handler.py` for the OOM test.
- ROADMAP WP-HARD: CHOLMOD error handler ✅ (Track V).

## DESIGN entry

```
## D26 — `DESIGN` CHOLMOD error handler + C API warning channel (Track V, E5) `DECIDED`

As R (Matrix 1.7-5 `M_cholmod_start`, stubs.c): the `lme4CholmodDecomposition`
constructor installs a CHOLMOD error handler. status > 0 -> warning
`CHOLMOD warning '<msg>' at file '<file>', line <n>`; status < 0 -> the C API call
fails with LME4_ERR_RUNTIME and `CHOLMOD error '<msg>' at file '<file>', line <n>`
(thrown after CHOLMOD returns: checks after analyze, factorize_p, solve; first error
wins). `__FILE__` as R's build: `-fmacro-prefix-map=vendor/suitesparse/CHOLMOD/=`
(instructions of all vendor objects unchanged). C API v7: `lme4_last_warning_count()`,
`lme4_last_warning(i)` = the last call's warnings (thread-local, reset per call);
`_capi._check` emits them with `warnings.warn` before raising (C4).
- **V1** count + indexed getter (not a joined string). **V2** warnings before the
  exception; Python's default filter dedups per location (R: "There were N warnings").
- **V3** first CHOLMOD error wins; no C++ exception through C frames.
- **V5** NULL from cholmod_solve without a handler call -> "cholmod_solve failed" (R: crash).
- **V6** genuine-OOM test vs R is opt-in (`-m slow`).
Evidence: warnings byte-equal to R's per devfun call (test_leftovers); a genuine
CHOLMOD out-of-memory in R and Python gives the same text (fixture cholmod_handler/oom,
test_cholmod_handler.py); C test: 34 + 10 forced CHOLMOD allocation failures -> R's
text, no crash (old core: segfault). Makefile: header deps fixed (`$(CORE_OBJ): $(CORE_HDR)`).
```

## Pitfalls

```
## 104. A recipe-less pattern rule adds no prerequisites

`$(BUILD)/src/%.o: $(HDRS)` without a recipe *cancels* an implicit rule in GNU make;
it does not make the objects depend on the headers. Header edits were silently not
rebuilt. Use explicit targets: `$(OBJ): $(HDRS)`.
**Check:** touch a header, `make -n`: the objects that include it must be listed.

## 105. `__FILE__` is part of a message

CHOLMOD's messages carry `__FILE__`, which is the path as the compiler saw it: R's
Matrix compiles from inside CHOLMOD/ (`Cholesky/t_cholmod_rowfac_worker.c`), we from
the repo root (`vendor/suitesparse/CHOLMOD/...`). Map it with `-fmacro-prefix-map`.
**Check:** `strings libsuitesparse.a | grep t_cholmod_rowfac_worker` shows R's path.

## 106. R's longjmp is not a C++ throw

`Rf_error` in a C callback jumps out of the library at once (later messages never
happen; C++ destructors are skipped). Port: record the first error in the callback,
let the library return, then throw from C++; ignore later callbacks of that call.
**Check:** force a failure in the library's allocator (SuiteSparse_config hooks) at
every allocation index: each call must fail with R's first message, none may crash.
```

## ROADMAP status

- WP-HARD: CHOLMOD error handler ✅ (Track V): warnings byte-equal to R's (count and
  order per devfun call), CHOLMOD errors -> RuntimeError with R's text (genuine OOM
  vs R), no NULL dereference; C API v7 warning channel. E5 closed.
