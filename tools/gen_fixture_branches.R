# Fixtures for lmer() driver branches never run against R before Track G
# (DESIGN D10 "not run against R yet"): one directory per case under
# tests/fixtures/branches/<case>/, each = every devfun call of a genuine
# lmer(..., REML = FALSE) plus its result and the R conditions it signalled.
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_branches.R
#
# Tracing: the same base::trace() points and phase codes as Track C's
# tools/gen_fixture_opt_sleepstudy.R (copied, not sourced: that script writes
# its own fixture when run). Genuineness: per case, the traced run's fixef,
# theta, optinfo and conditions are identical() to an untraced run's.
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)
stopifnot(packageVersion("lme4") == "2.1.0", packageVersion("nloptr") == "2.2.1")
OUT <- "tests/fixtures/branches"

PHASES <- c(init = 1L, nloptr_x0 = 2L, optimizer = 3L, derivs = 4L, reset = 5L,
            restart_edge = 6L, check_boundary = 7L)
tr <- new.env()
setPhase <- function(p) tr$phase <- PHASES[[p]]

stepOf <- function(f, expr) {
    b <- as.list(body(f))
    i <- which(vapply(b, function(e) identical(e, expr), NA))
    stopifnot(length(i) == 1L)
    i
}
ns <- asNamespace("lme4")
nlo <- get("nloptr", envir = ns)
at_init <- stepOf(ns$mkLmerDevfun,
                  quote(if (length(rho$resp$y) > 0) devfun(rho$mkPar(rho$pp$theta))))
at_opt <- stepOf(nlo, quote(num.evals <- 0))
at_reset <- stepOf(ns$optwrap, quote(if (!use.last.params) { fn(opt$par) }))
at_edge <- which(vapply(as.list(body(ns$optimizeLmer)), function(e)
    is.call(e) && identical(e[[1]], as.name("if")) && identical(e[[2]], as.name("restart_edge")), NA))
stopifnot(length(at_edge) == 1L)
TRACED <- c("mkLmerDevfun", "nloptr", "deriv12", "optwrap", "optimizeLmer", "check.boundary")

install_traces <- function() {
trace("mkLmerDevfun", where = ns, at = at_init, print = FALSE, tracer = quote({
    rho$.orig_devfun <- devfun
    rho$.rec <- function(d) {
        tr$theta[[length(tr$theta) + 1L]] <- rho$pp$theta + 0
        tr$dev <- c(tr$dev, d); tr$ph <- c(tr$ph, tr$phase)
    }
    devfun <- function(par) { d <- .orig_devfun(par); .rec(d); d }
    environment(devfun) <- rho
    setPhase("init")
}))
trace("nloptr", where = ns, at = c(1L, at_opt), print = FALSE, tracer = quote(
    if (!exists("ret", inherits = FALSE)) setPhase("nloptr_x0")
    else { setPhase("optimizer"); tr$opts <- opts }))
trace("deriv12", where = ns, print = FALSE, tracer = quote(setPhase("derivs")))
trace("optwrap", where = ns, at = at_reset, print = FALSE, tracer = quote(setPhase("reset")))
trace("optimizeLmer", where = ns, at = at_edge, print = FALSE,
      tracer = quote(setPhase("restart_edge")))
trace("check.boundary", where = ns, print = FALSE, tracer = quote(setPhase("check_boundary")))
}

## lmer() with every warning/message recorded in order (muffled after recording;
## that changes nothing computed) and an error returned as a string.
fit <- function(form, data, control) {
    conds <- character()
    rec <- function(type) function(c) {
        conds <<- c(conds, paste0(type, "\t", sub("\n$", "", conditionMessage(c))))
        invokeRestart(paste0("muffle", if (type == "warning") "Warning" else "Message"))
    }
    m <- tryCatch(withCallingHandlers(lmer(form, data, REML = FALSE, control = control),
                                      warning = rec("warning"), message = rec("message")),
                  error = function(e) conditionMessage(e))
    list(m = m, conds = conds)
}

esc <- function(s) gsub("\n", "\\n", s, fixed = TRUE)    # one text fact per line

run <- function(case, y, control, ctrl_src, note) {
    d <- sleepstudy
    d$y <- y
    form <- y ~ Days + (Days|Subject)
    r0 <- fit(form, d, control)                  # untraced reference
    install_traces()
    tr$phase <- NA_integer_; tr$theta <- list(); tr$dev <- numeric(); tr$ph <- integer()
    r <- fit(form, d, control)
    for (f in TRACED) untrace(f, where = ns)
    m <- r$m; failed <- is.character(m)
    stopifnot(identical(r$conds, r0$conds), identical(failed, is.character(r0$m)))
    if (failed) stopifnot(identical(m, r0$m))
    else stopifnot(identical(fixef(m), fixef(r0$m)), identical(getME(m, "theta"), getME(r0$m, "theta")),
                   identical(m@optinfo, r0$m@optinfo))
    stopifnot(!anyNA(tr$ph))
    th <- do.call(cbind, tr$theta)
    cat(case, ": ", length(tr$dev), " calls; ", paste(names(table(tr$ph)), table(tr$ph), sep = "x", collapse = " "),
        if (failed) paste0("; error: ", m), "\n", sep = "")

    out <- file.path(OUT, case)
    dir.create(out, showWarnings = FALSE, recursive = TRUE)
    unlink(list.files(out, pattern = "[.](f8|i4|txt)$", full.names = TRUE))
    manifest <- character()
    put <- function(name, v, dtype, dims = length(v)) {
        f <- file.path(out, paste0(name, ".", dtype))
        if (dtype == "f8") { v <- as.double(v); writeBin(v, f, size = 8, endian = "little") }
        else               { v <- as.integer(v); writeBin(v, f, size = 4, endian = "little") }
        back <- readBin(f, if (dtype == "f8") "double" else "integer",
                        n = length(v), size = if (dtype == "f8") 8 else 4, endian = "little")
        stopifnot(identical(back, v))
        manifest <<- c(manifest, paste(name, dtype, paste(dims, collapse = " ")))
    }
    put("y", y, "f8")
    put("trace_theta", th, "f8", dim(th))
    put("trace_deviance", tr$dev, "f8")
    put("trace_phase", tr$ph, "i4")
    txt <- c(paste0("note\t", note), paste0("control\t", ctrl_src))
    if (failed) {
        txt <- c(txt, paste0("error\t", esc(m)))
    } else {
        oi <- m@optinfo
        put("optinfo_feval", oi$feval, "i4")
        put("optinfo_conv_opt", oi$conv$opt, "i4")
        put("optinfo_val", oi$val, "f8")
        if (!is.null(oi$derivs)) {
            put("optinfo_derivs_gradient", oi$derivs$gradient, "f8")
            put("optinfo_derivs_Hessian", oi$derivs$Hessian, "f8", dim(oi$derivs$Hessian))
        }
        put("fixef", fixef(m), "f8")
        put("theta", getME(m, "theta"), "f8")
        put("sigma", sigma(m), "f8")
        put("logLik", as.numeric(logLik(m)), "f8")
        put("deviance", deviance(m), "f8")
        l4 <- oi$conv$lme4
        txt <- c(txt,
                 paste0("optinfo_message\t", oi$message),
                 paste0("optinfo_warnings_count\t", length(oi$warnings)),
                 paste0("lme4conv\t", if (is.null(l4)) "NULL" else "list"),
                 paste0("lme4conv_code\t", if (is.null(l4$code)) "NULL" else paste(l4$code, collapse = " ")),
                 paste0("lme4conv_messages_count\t", length(l4$messages)),
                 if (length(l4$messages))
                     paste0("lme4conv_message_", seq_along(l4$messages), "\t", esc(unlist(l4$messages))))
    }
    txt <- c(txt, paste0("conditions_count\t", length(r$conds)),
             if (length(r$conds)) paste0("condition_", seq_along(r$conds), "\t", esc(r$conds)))
    writeLines(c(
        paste0("# ", case, ": y ~ Days + (Days|Subject), ML, lme4 2.1-0, nloptr 2.2.1 (NLopt 2.11.0), R 4.5.3; tools/gen_fixture_branches.R"),
        "# trace_*: one entry per devfun call, in call order; trace_theta column k = call k",
        paste0("# trace_phase codes: ", paste(PHASES, names(PHASES), sep = "=", collapse = " ")),
        manifest), file.path(out, "manifest.txt"))
    writeLines(txt, file.path(out, "facts.txt"))
}

## ---- data -------------------------------------------------------------------
## Base response (as Track C's singular case): each subject's OLS Days slope
## replaced by the mean slope; then a random per-subject slope s*z_i is added.
ss <- sleepstudy
b <- sapply(split(ss, ss$Subject), function(s) unname(coef(lm(Reaction ~ Days, s))[2]))
y0 <- ss$Reaction - (b[as.character(ss$Subject)] - mean(b)) * ss$Days
yslope <- function(seed, s) { set.seed(seed); z <- rnorm(18); y0 + s * z[as.integer(ss$Subject)] * ss$Days }
ctl <- function(src) list(control = eval(parse(text = src)), ctrl_src = src)

cases <- list(
    check_boundary = c(list(y = yslope(1, 0.3), note = paste(
        "theta[3] ends at 3.2e-6 (0 < . < boundary.tol): check.boundary tries the bound,",
        "the deviance is lower there, theta[3] := 0")), ctl("lmerControl()")),
    check_boundary_reject = c(list(y = ss$Reaction, note = paste(
        "sleepstudy, boundary.tol = 0.3 > theta[3] = 0.22: check.boundary tries theta[3] = 0,",
        "deviance higher, keeps theta, re-evaluates fval")), ctl("lmerControl(boundary.tol = 0.3)")),
    restart_edge = c(list(y = yslope(37, 3), note = paste(
        "theta[3] ends exactly at 0 with negative boundary gradient: optimizeLmer restarts",
        "optwrap from opt$par (second nloptr), ends interior")), ctl("lmerControl()")),
    use_last_params = c(list(y = ss$Reaction, note = paste(
        "sleepstudy, use.last.params = TRUE: no reset call; after deriv12 devfun runs at the",
        "theta of the last optimizer evaluation, which the fit then reports")),
        ctl("lmerControl(use.last.params = TRUE)")),
    hess_relTol = c(list(y = ss$Reaction, note = paste(
        "sleepstudy; relTol 1e-3 -> code -2 warning; hess tol 0.05 -> checkHess codes 2, 3",
        "(very large eigenvalue, large eigenvalue ratio)")),
        ctl(paste("lmerControl(check.conv.grad = .makeCC(\"warning\", tol = 2e-3, relTol = 1e-3),",
                  "check.conv.hess = .makeCC(\"warning\", tol = 0.05))"))),
    hess_singular = c(list(y = ss$Reaction, note = "sleepstudy; hess tol 100 -> checkHess code -4"),
        ctl("lmerControl(check.conv.hess = .makeCC(\"warning\", tol = 100))")),
    hess_negative = c(list(y = ss$Reaction, note = paste(
        "sleepstudy, maxeval = 5: convergence code 5, gradient warning, Hessian with a",
        "negative eigenvalue -> checkHess code -3")),
        ctl("lmerControl(optCtrl = list(maxeval = 5))")),
    maxeval40 = c(list(y = ss$Reaction, note = paste(
        "sleepstudy, maxeval = 40: convergence code 5 warning (not kept in optinfo$warnings),",
        "max|grad| warning, lme4 code -1")),
        ctl("lmerControl(optCtrl = list(maxeval = 40))")),
    grad_stop = c(list(y = ss$Reaction, note = "maxeval = 40 with check.conv.grad = \"stop\": lmer() errors"),
        ctl("lmerControl(check.conv.grad = \"stop\", optCtrl = list(maxeval = 40))")),
    grad_message = c(list(y = ss$Reaction, note = paste(
        "maxeval = 40 with check.conv.grad = \"message\": checkConv's switch has no",
        "\"message\" arm, so R errors \"unknown check level\"")),
        ctl("lmerControl(check.conv.grad = \"message\", optCtrl = list(maxeval = 40))")),
    roundoff = c(list(y = ss$Reaction, note = paste(
        "sleepstudy, xtol_rel = ftol_abs = xtol_abs = 0: BOBYQA ends with",
        "NLOPT_ROUNDOFF_LIMITED (status -4)")),
        ctl("lmerControl(optCtrl = list(xtol_rel = 0, ftol_abs = 0, xtol_abs = 0))")),
    force_derivs_singular = c(list(y = yslope(1, 0.3), note = paste(
        "check_boundary's data with calc.derivs = TRUE: optwrap computes deriv12 although",
        "the fit is singular (force.calc.derivs); checkConv stops at the singular check")),
        ctl("lmerControl(calc.derivs = TRUE)")),
    roundoff_best = c(list(y = yslope(2, 1), note = paste(
        "as roundoff, other data: status -4 and NLopt's returned x is NOT its last",
        "evaluated point (tests which x Python must return, DESIGN C7)")),
        ctl("lmerControl(optCtrl = list(xtol_rel = 0, ftol_abs = 0, xtol_abs = 0))"))
)
for (nm in names(cases)) with(cases[[nm]], run(nm, y, control, ctrl_src, note))

## ---- nloptr alone: an error raised inside eval_f during NLopt's run ----------
## R's error unwinds out of .Call(NLoptR_Optimize): nloptr returns nothing, no
## status. (lmer's devfun can error the same way, e.g. a C++ runtime error.)
n_eval <- 0
f_err <- function(x) { n_eval <<- n_eval + 1; if (n_eval > 10) stop("boom"); sum(x^2) }
e <- tryCatch(nloptr::nloptr(c(1, 2), f_err, opts = list(algorithm = "NLOPT_LN_BOBYQA", xtol_rel = 1e-8)),
              error = conditionMessage)
stopifnot(identical(e, "boom"))
out <- file.path(OUT, "nloptr_error")
dir.create(out, showWarnings = FALSE)
writeLines(c(paste("note\tnloptr(c(1, 2), f, algorithm = NLOPT_LN_BOBYQA, xtol_rel = 1e-8), f = sum(x^2)",
                   "that stop()s at its 11th call (2 nloptr probes + 9 NLopt calls)"),
             paste0("error\t", e), paste0("eval_count\t", n_eval)),
           file.path(out, "facts.txt"))
cat("nloptr_error: error '", e, "' after ", n_eval, " calls\n", sep = "")
