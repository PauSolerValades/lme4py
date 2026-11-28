# ESCALATION X — BLAS in wheels (refines E6) `DECIDED: option (A)`

**Owner decision (2026-11-28): option (A)** — ship scipy-openblas32 0.3.33.0.0 and use
`tests/blas_tolerance.py` for the measured `ddot` cases on installed wheels; the dev
build stays bitwise. Implemented (`lme4python._capi.blas_kind()`,
`tests/blas_tolerance.py`, `tools/blas_tolerance_control.py`); installed wheel/sdist now
pass all tests, dev suite unchanged (1861 passed, 22 skipped).

**Question.** Wheels ship scipy-openblas32; on this machine its `ddot` differs in the
last bits from the conda-forge OpenBLAS R uses. Which BLAS policy for wheels (E6 A/B/C)?

**Why a human is needed.** No scipy-openblas32 build matches R bitwise; the brief says
escalate, never loosen tests. Not decided here; no test changed.

**Evidence (new, corrects the earlier E6 text).**
- Pinned **0.3.33.0.0** (the 0.3.33 release build; `.112.0`, `.201.0` are post-release
  snapshots). With it the large supernodal/METIS models are **bitwise** (`-m slow`:
  33 passed, installed wheel and sdist, Python 3.10 and 3.12). E6 says they differ:
  that holds for 0.3.33.201.0 and 0.3.34.0.0–.237.2 only.
- Remaining: 24 tests, all through BLAS `ddot` that the Python ports call (LINPACK QR
  for `contr.poly`/`poly`, PORT `nlminb`). Control: same wheel core, `ddot_` alone
  taken from conda's OpenBLAS -> full suite passes (1860 passed).
- Kernel sweep (`tools/blas_kernel_sweep.py`, 1 thread, fixed inputs): vs conda, 0.3.33.0.0
  differs only in `ddot` (27 of n = 1..129) and `dsyevr`; dgemm/dsyrk/dtrsm/dpotrf/
  dgemv/dtrsv/dnrm2/daxpy/dscal/dgesv/dgesdd/dlange identical. The difference is the
  compiled C tail loop of the SkylakeX `ddot` (`kernel/x86_64/ddot.c`): scipy's build
  is sequential FMA, conda-forge's is not. Same source, other compiler output.
- Per-test sizes: `TRACK_X_NOTES.md` table (max 628 ulps / 1.1e-13 relative on non-zero
  entries; entries R has near 0 show large relative but <= 2.6e-14 absolute).

**Options.** As E6: (A) scipy-openblas32 + documented tolerance for the ddot paths when
testing installed wheels; (B) bundle conda-forge's libopenblas 0.3.33 (+ libgfortran5)
binary; (C) a Zig-built reference BLAS.

**Recommendation.** (A) with 0.3.33.0.0 pinned: the CHOLMOD/core path is already bitwise.

**State.** DECIDED (A) and implemented; packaging uses 0.3.33.0.0. On installed wheels the
24 tests now pass within the `blas_tolerance.py` tolerances; the dev build (conda) is
unchanged and bitwise.
