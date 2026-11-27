# Trace every devfun call of a genuine R lmer(Reaction ~ Days + (Days|Subject),
# sleepstudy, REML = FALSE) and write it as a binary fixture (DESIGN D8).
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_opt_sleepstudy.R
#
# How (lme4 2.0-6, nloptr 2.2.1): base::trace() inserts code into lme4/nloptr
# functions; nothing they compute is replaced.
#  - mkLmerDevfun, right before its one devfun(theta0) call (R/modular.R:704):
#    devfun is wrapped by a recorder that calls the ORIGINAL devfun, then stores
#    (pp$theta, deviance, current phase). The wrapper's environment is rho, so
#    lmer's environment(devfun) is unchanged.
#  - phase markers (set the current phase; codes in PHASES below) at the entry
#    of nloptr (its is.list(eval_f(x0)) probe), nloptr's `num.evals <- 0` step
#    (NLopt optimisation), deriv12 entry (derivatives), optwrap's
#    `if (!use.last.params)` step (reset), optimizeLmer's `if (restart_edge)` step,
#    check.boundary entry.
# Genuineness: the traced fit's fixef/theta must be identical() to an untraced
# lmer() in a fresh session state (checked below, before writing).
suppressMessages(library(lme4))
stopifnot(packageVersion("lme4") == "2.0.6", packageVersion("nloptr") == "2.2.1")
out <- "tests/fixtures/sleepstudy_ml_opt"
form <- Reaction ~ Days + (Days|Subject)

## untraced reference fit first
m0 <- lmer(form, sleepstudy, REML = FALSE)

PHASES <- c(init = 1L, nloptr_x0 = 2L, optimizer = 3L, derivs = 4L, reset = 5L,
            restart_edge = 6L, check_boundary = 7L)
tr <- new.env()
tr$phase <- NA_integer_; tr$theta <- list(); tr$dev <- numeric(); tr$ph <- integer()
tr$opts <- NULL
setPhase <- function(p) tr$phase <- PHASES[[p]]

stepOf <- function(f, expr) {            # index of a top-level statement in body(f)
    b <- as.list(body(f))
    i <- which(vapply(b, function(e) identical(e, expr), NA))
    stopifnot(length(i) == 1L)
    i
}
ns <- asNamespace("lme4")
nlo <- get("nloptr", envir = ns)           # nloptr as lme4 sees it (imports env)
## step indices, computed before any trace() rewrites the bodies
at_init <- stepOf(ns$mkLmerDevfun,
                  quote(if (length(rho$resp$y) > 0) devfun(rho$mkPar(rho$pp$theta))))
at_opt <- stepOf(nlo, quote(num.evals <- 0))
at_reset <- stepOf(ns$optwrap, quote(if (!use.last.params) { fn(opt$par) }))
at_edge <- which(vapply(as.list(body(ns$optimizeLmer)), function(e)
    is.call(e) && identical(e[[1]], as.name("if")) && identical(e[[2]], as.name("restart_edge")), NA))
stopifnot(length(at_edge) == 1L)

## mkLmerDevfun: install the recorder right before `if (length(rho$resp$y) > 0) devfun(...)`
trace("mkLmerDevfun", where = ns, at = at_init, print = FALSE, tracer = quote({
    rho$.orig_devfun <- devfun
    rho$.rec <- function(d) {
        tr$theta[[length(tr$theta) + 1L]] <- rho$pp$theta + 0   # theta the core used
        tr$dev <- c(tr$dev, d); tr$ph <- c(tr$ph, tr$phase)
    }
    devfun <- function(par) { d <- .orig_devfun(par); .rec(d); d }
    environment(devfun) <- rho
    setPhase("init")
}))
## nloptr: entry (before its is.list(eval_f(x0)) probe) and `num.evals <- 0`
## (just before .Call(NLoptR_Optimize)); one trace() per function, so tell the
## two steps apart by whether `ret` exists yet.
trace("nloptr", where = ns, at = c(1L, at_opt), print = FALSE, tracer = quote(
    if (!exists("ret", inherits = FALSE)) setPhase("nloptr_x0")
    else { setPhase("optimizer"); tr$opts <- opts }))
trace("deriv12", where = ns, print = FALSE, tracer = quote(setPhase("derivs")))
trace("optwrap", where = ns, at = at_reset, print = FALSE, tracer = quote(setPhase("reset")))
trace("optimizeLmer", where = ns, at = at_edge, print = FALSE,
      tracer = quote(setPhase("restart_edge")))
trace("check.boundary", where = ns, print = FALSE, tracer = quote(setPhase("check_boundary")))

m <- lmer(form, sleepstudy, REML = FALSE)
untrace("mkLmerDevfun", where = ns); untrace("nloptr", where = ns)
untrace("deriv12", where = ns); untrace("optwrap", where = ns)
untrace("optimizeLmer", where = ns); untrace("check.boundary", where = ns)

## genuineness: bitwise equal to the untraced fit
stopifnot(identical(fixef(m), fixef(m0)), identical(getME(m, "theta"), getME(m0, "theta")),
          identical(m@optinfo, m0@optinfo) || {
              print(all.equal(m@optinfo, m0@optinfo)); FALSE })
stopifnot(m@optinfo$feval == 53L, !anyNA(tr$ph))

th <- do.call(cbind, tr$theta)            # 3 x ncalls, column = call
print(table(names(PHASES)[tr$ph]))
cat("calls:", length(tr$dev), "\n")

dir.create(out, showWarnings = FALSE, recursive = TRUE)   # keeps README.md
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
put("trace_theta", th, "f8", dim(th))
put("trace_deviance", tr$dev, "f8")
put("trace_phase", tr$ph, "i4")
oi <- m@optinfo
put("optinfo_feval", oi$feval, "i4")
put("optinfo_conv_opt", oi$conv$opt, "i4")
put("optinfo_val", oi$val, "f8")
put("optinfo_derivs_gradient", oi$derivs$gradient, "f8")
put("optinfo_derivs_Hessian", oi$derivs$Hessian, "f8", dim(oi$derivs$Hessian))
put("fixef", fixef(m), "f8")
put("theta", getME(m, "theta"), "f8")
put("sigma", sigma(m), "f8")
put("logLik", as.numeric(logLik(m)), "f8")
put("deviance", deviance(m), "f8")
writeLines(c(
    "# sleepstudy ML, lme4 2.0-6, nloptr 2.2.1 (NLopt 2.11.0), R 4.5.3; tools/gen_fixture_opt_sleepstudy.R",
    "# trace_*: one entry per devfun call of a genuine lmer(), in call order; trace_theta column k = call k",
    paste0("# trace_phase codes: ", paste(PHASES, names(PHASES), sep = "=", collapse = " ")),
    manifest), file.path(out, "manifest.txt"))

## text facts (strings / nloptr options), "key<TAB>value", doubles as %.17g
fmt <- function(v) if (is.numeric(v)) paste(sprintf("%.17g", v), collapse = " ") else paste(v, collapse = " ")
o <- tr$opts
txt <- c(
    paste0("optinfo_message\t", oi$message),
    paste0("optinfo_optimizer\t", oi$optimizer),
    paste0("optinfo_conv_lme4\t", if (length(oi$conv$lme4)) fmt(unlist(oi$conv$lme4)) else ""),
    paste0("optinfo_warnings_count\t", length(oi$warnings)),
    paste0("nloptr_version\t", packageVersion("nloptr")),
    paste0("nlopt_version\t", nloptr::nloptr(1, function(x) x^2,
                                              opts = list(algorithm = "NLOPT_LN_BOBYQA", xtol_rel = 1e-8))$version))
txt <- c(txt, vapply(names(o), function(n) paste0("nloptr_opt_", n, "\t", fmt(o[[n]])), ""))
writeLines(txt, file.path(out, "optinfo.txt"))
cat("wrote", length(manifest), "arrays +", length(txt), "text facts to", out, "\n")
