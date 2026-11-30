# nlminb/ — Track S (WP-OPT: nlminbwrap, R's PORT nlminb)

Generator: `tools/gen_fixture_nlminb.R` (R 4.5.3, lme4 2.1-0). Re-running it gives
identical bytes (md5sum over this directory). Tests: `tests/test_nlminb.py`,
`tests/test_nlminb_lmer.py`.

## `<case>/` (27 cases): genuine `stats::nlminb` calls on test problems

Every objective call: `trace_x` (n x calls), `trace_f` (R's NA kept as NA) and
the PORT state R's C code left at that moment, read from nlminb's live `iv` and
`v` vectors (the `.Call` writes them in place; the objective, evaluated in `rho`
whose parent is nlminb's frame, reads them there): `trace_iv` (i4, liv x calls),
`trace_v` (lv x calls). Copies are taken by subsetting (`v[seq_along(v)]`; `v + 0`
would turn -0 into +0). Result: `par`, `objective`; `facts.txt`: call (par | lower |
upper), control, convergence, iterations, evaluations, message, warnings (in order),
`nreduc_uninitialised_calls`. `console.txt`: the output of `trace=`.

`v[6]` (NREDUC) after an iteration that starts with no free variable is DD7DGB's
uninitialised local NRED: in R a heap pointer read as a double (a positive
subnormal that changes with every R process). The generator checks it is a
positive subnormal, writes NA there and lists those calls (0-based) in
`nreduc_uninitialised_calls` (cases `corner`, `one_dim`).

## `lmer_<case>/` (12 cases): traced genuine `lmer(control = lmerControl(optimizer = "nlminbwrap"))`

Same layout as `optimizers/<case>/` (Track P): `trace_phase` (1 init, 3 optimizer,
4 deriv12, 5 reset, 6 restart_edge, 7 check.boundary), `trace_theta`,
`trace_deviance`, fit, devcomp, optinfo facts, `conditions`, `verbose.txt`; plus
`start` and `nreduc_uninitialised_calls` (indices into the devfun trace).
The traced fit is `identical()` to an untraced one.
