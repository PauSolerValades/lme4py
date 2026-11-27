# ESCALATION K — Track K (WP-DATA)

## 1. `subset=` given as row indices: 1-based (R) or 0-based (Python)?

**Question.** `lmer(..., subset=idx)` with an integer array: are the indices R's
(1-based, negative = drop those rows, `0` ignored) or Python's (0-based, negative
= count from the end)?

**Why a human is needed.** A user-facing convention with no R-faithful *Python*
default: the R semantics surprise Python users (and silently select other rows),
the Python semantics silently differ from R code being ported. Either choice
changes which rows a user's model is fitted on, without an error.

**Options.**
- **A. numpy semantics (0-based, negative from the end)**, as `data[idx]` in
  Python. Natural for Python users; R scripts ported verbatim fit other rows
  (off by one), silently.
- **B. R semantics (1-based, negative drops)**. Faithful to R; Python users get
  the row after the one they meant, silently.
- **C. no integer indices**: only logical masks (a bool array, or an R expression
  string such as `"Days > 0"`, evaluated in data as R does). Unambiguous; integer
  input raises with a message saying to pass a mask (`np.isin(np.arange(n), idx)`).
  R's other index features (repeats `c(1, 1, 2)` -> row names `1`, `1.1`; order)
  are then not reachable.

**Recommendation.** C now (it is what is implemented: integer arrays raise
`NotImplementedError` pointing here); A later only if users ask, documented as a
deviation from R. An R *expression* string such as `"c(1, 5)"` could keep R's
1-based meaning unambiguously (it is R code), if `c()` is ever ported.

**Evidence.** `rformula._subset_rows`; `tests/test_data_handling.py::
test_unsupported_data_arguments_raise`. R: `subset = c(3, 1, 1, 2, 4:180)` gives
frame row names `3 1 1.1 2 4 ...` (checked in R 4.5.3, lme4 2.0-6).

## 2. Names of `fitted(m)` / `residuals(m)` (D11 E2)

**Question.** R's `fitted()`/`residuals()` are *named* vectors (the model frame's
row names; with `na.exclude`, the omitted rows' names inserted). D11 E2 returns a
plain `ndarray` and says the names "must be carried" once `na.action` exists.

**Why a human is needed.** Changing the return type of an accepted accessor
(E2) is reversing a DESIGN decision.

**Options.**
- **A. keep `ndarray` (E2)**; the names are on the model: `m.row_names`
  (`row.names(m@frame)`) and `na_action(m)` (`NaAction(kind, omit, names)`), from
  which R's names follow (`tests/test_data_handling.py::r_names` shows how).
  No user-visible change. *Implemented now.*
- **B. `dict[name -> value]`**, as `fixef` (D10 C1) and `ranef(drop=True)` (J2).
  R-like, but breaks every caller doing array arithmetic on `fitted(m)`.
- **C. `ndarray` subclass with a `.names` attribute.** Compatible, but numpy
  operations drop or mis-propagate the attribute.
- **D. a `names=False` keyword** returning `(values, names)` when True.

**Recommendation.** A (+ optionally a small `rownames(m)` helper returning R's
names), unless the owner wants R's named vectors everywhere (then B for all
accessors at once, in one wave).

**Evidence.** `tests/test_data_handling.py::test_accessors_bitwise_equal_to_R`
compares R's names (`fitted_names`) with the ones built from `m.row_names` +
`m.na_action` on 12 R fits (incl. `subset` + `na.exclude`).
