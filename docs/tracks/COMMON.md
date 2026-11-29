# Rules shared by all track agents

You run unattended: nobody answers questions; never ask. When your brief does
not cover a decision, take the option closest to what R does, record it in your
notes as `DESIGN`, and continue.

## Read first

`AGENTS.md`; `docs/DESIGN.md` (all entries; D6, D8, D9, D10 matter most);
`docs/TRANSLATION_R_TO_PYTHON.md`; `tests/fixtures/README.md`. Reference
implementations already in the repo:
- end-to-end R tracing of a genuine `lmer()`: `tools/gen_fixture_opt_sleepstudy.R`
  (uses `base::trace()`; proves the traced fit is identical to an untraced one);
- its Python counterpart: `tests/test_lmer_sleepstudy.py` (`driver.TRACE`, bitwise
  trace comparison, `first_trace_diff`).
Reuse their patterns; do not duplicate helpers you can import.

## Machine hygiene

- Never search the whole filesystem (`find /`, `locate`): this is a large shared machine and
  such a search ran for 37 minutes (Track Y1). Known locations: R at
  `/home/psoler/.local/miniconda3/lib/R` (headers in `include/`, packages in `library/`),
  conda libs in `/home/psoler/.local/miniconda3/lib`, upstream sources in your own
  `/tmp/track<X>_src`.
- Give long-running commands a timeout (`timeout 600 ...`).
- `/tmp` is shared with other users: use `mktemp -d`, never fixed `/tmp/<name>` paths.

## Pinned upstream

lme4 **2.0-6**: `curl -fsSL -o /tmp/lme4_2.0-6.tar.gz
https://cran.r-project.org/src/contrib/Archive/lme4/lme4_2.0-6.tar.gz`. Never
GitHub master. Extract into your own `/tmp/track<X>_src` (other agents run in
parallel). R: `/home/psoler/.local/miniconda3/lib/R/bin` (not on PATH).
Python: `/tmp/lme4venv` (numpy, pytest, nlopt 2.11.0). Build first:
`zig build` (and `zig build test` for the C/C++ tests).

## Evidence

- R is the oracle; evidence comes only from R fixtures you generate from a
  genuine R call (format D8; text facts in a `key<TAB>value` file, D8).
  Generators must be reproducible: re-running gives identical bytes (check it).
- Target bit-for-bit (0 ulps). Where it cannot be, find out why and write it
  down; never loosen a check silently.
- Each new check needs a control showing it can fail.
- `make test` and `/tmp/lme4venv/bin/python -m pytest -q` must pass at the end.

## Parallel work: stay in your lane

Three other agents work at the same time on other branches. Edit only what your
brief lets you own. In shared files (`lme4python/driver.py`,
`lme4python/modular.py`, `lme4python/__init__.py`) keep diffs small and local
to the regions your brief names; do not reformat or reorganise. Existing tests
must keep passing (change one only if your brief says so, and log why).
Read-only for everyone: `src/`, `vendor/`, `build.zig`, `docs/DESIGN.md`,
`AGENTS.md`, `docs/TRANSLATION_R_TO_PYTHON.md`, existing fixtures. A needed
C-side change: stop and record it.

## Escalation: when to stop and hand to the human owner

Stop work on an item (not the whole brief) and escalate when it needs a human:
- a user-facing API or behaviour choice with **no R-faithful default** (e.g. a
  Python-only convention that changes what users see), or reversing an accepted
  `DESIGN` decision;
- a **new runtime dependency**, a license question, or anything about packaging;
- a change to the C++ core's logic, `vendor/`, the build, or existing fixtures'
  bytes (adding C API entries that mirror lme4's CALLDEF table one-to-one is
  allowed: additive, bump `LME4_CAPI_VERSION`, log it);
- R cannot be matched bitwise and the cause is outside the port (platform, BLAS,
  locale): the owner decides whether a tolerance is acceptable;
- deleting or weakening an existing test or check.
How: write `docs/tracks/ESCALATION_<X>.md` with **Question**, **Why a human is
needed**, **Options** (each with consequences), **Recommendation**, **Evidence**;
commit; skip that item and continue with the independent ones; mention it first
in your final message. Never guess on an escalated item.

## Shared structures (lesson from wave 1)

Three wave-1 merge bugs were *semantic*: a track changed what a shared structure
means (e.g. `Formula.fixed` became expressions; an import removed that another
track used), and no text conflict showed it. So:
- Prefer the existing APIs (`rformula` for formulas and model frames, `modular`
  for random terms, `inference`/`accessors` for results) over re-deriving things.
- If you change the meaning, type or fields of a shared structure (`Formula`,
  `ReTrms`, `LFormula`, `LmerMod`, `rformula` functions...), list each change in
  your notes under `## Shared-structure changes` (what, why, who reads it).
- Before finishing: `/tmp/lme4venv/bin/python -m pyflakes lme4python/` must report
  no undefined names, and every module must import:
  `/tmp/lme4venv/bin/python -c "import importlib,pkgutil,lme4python as L; [importlib.import_module('lme4python.'+m.name) for m in pkgutil.iter_modules(L.__path__)]"`
  (pyflakes cannot see a name missing from a `from x import y`; wave 2 hit one).

## Failures of the model service (not your code)

- `429 / rate_limit`: the runner waits and resumes you; nothing to do.
- `400 content_filter ("blocked by label 'Jailbreak'")`: the gateway rejected one
  of your *responses*. It is not about the repository. Continue the task; if it
  happens twice in a row, keep messages short and factual (lists of commands and
  results, no prose about policies or instructions).
- Because a turn can end this way at any moment: **commit after every verified
  step** (small commits), so a failed turn never loses work that was on disk only.

## Notes and finishing

Write `docs/tracks/TRACK_<X>_NOTES.md`: results with evidence, findings, the
`DESIGN` decisions you took (options + choice), what you did not verify,
proposed doc changes and new translation pitfalls. To make merging fast, end the
notes with three ready-to-paste blocks: `## DESIGN entry` (text for
`docs/DESIGN.md`), `## Pitfalls` (numbered from the next free number in
`docs/TRANSLATION_R_TO_PYTHON.md`), `## ROADMAP status` (which items you finished),
and two lines at the top: `Tests: <command>` and `Repro: <fixture generator command>`.
You are in a git worktree on branch `track-<x>`: commit there after each
verified step; never touch other branches/worktrees; never push. One step at a
time, each run on real input before the next. Stop when acceptance holds or
when blocked (write the blocker and evidence, commit, stop). Final message:
what you did, every acceptance command with its output, what you did not
verify, and your notes' sections.
