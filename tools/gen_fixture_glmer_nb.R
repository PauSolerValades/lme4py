# Track Y4: genuine R lme4 2.0-6 glmer.nb() fits, traced, plus what a user reads
# after the fit. Format D8 (manifest.txt + raw little-endian arrays) + facts.txt
# (key<TAB>value...) + summary.txt/print.txt/simulate*.txt/verbose.txt.
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_glmer_nb.R
#
# How (base::trace() only; nothing lme4 computes is replaced):
#  - optwrap() entry: a new segment; its `fn` is wrapped with a recorder that calls
#    the ORIGINAL fn and stores (segment, phase, par, value). Every optimizer run
#    goes through optwrap: both glmer() stages (poisson g0, NB g1) and each refit().
#  - check.boundary() entry: its `devfun` is wrapped the same way (phase bound).
#  - phase markers: deriv12 entry, optwrap's `if (!use.last.params)` reset step.
#  - refitNB(): theta at entry, -2*logLik(result) at exit (= optTheta's NBfun dev).
#  - est_theta(): its value (theta.ml) and attr "SE".
# Genuineness: the traced fit must be identical() to an untraced glmer.nb().
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)
stopifnot(packageVersion("lme4") == "2.1.0", packageVersion("MASS") == "7.3.65",
          getOption("width") == 80L, getOption("digits") == 7L)
data(epil, package = "MASS")

OUT <- "tests/fixtures/glmer_nb"
W <- new.env()
put <- function(name, v, dims = length(v), type = "f8") {
    f <- file.path(W$out, paste0(name, ".", type))
    v <- if (type == "f8") as.double(v) else as.integer(v)
    writeBin(v, f, size = if (type == "f8") 8 else 4, endian = "little")
    back <- readBin(f, if (type == "f8") "double" else "integer", n = length(v),
                    size = if (type == "f8") 8 else 4, endian = "little")
    stopifnot(identical(back, v))
    W$manifest <- c(W$manifest, paste(name, type, paste(dims, collapse = " ")))
}
fmt <- function(v) if (is.double(v)) sprintf("%.17g", v) else as.character(v)
fact <- function(key, v) {
    v <- fmt(v); stopifnot(!any(grepl("[\t\n]", v)))
    W$facts <- c(W$facts, paste(c(key, v), collapse = "\t"))
}
# raw data columns (numeric f8, factors 0-based codes + data_levels.txt), as
# tools/gen_fixture_glmer.R, so the Python test calls glmer_nb(formula, data) itself
dump_data <- function(data) {
    lev <- character()
    for (nm in names(data)) {
        v <- data[[nm]]
        if (is.factor(v)) {
            put(paste0("data_", nm, "_code"), as.integer(v) - 1L, type = "i4")
            lev <- c(lev, paste0(nm, "\t", paste(levels(v), collapse = "\t")))
        } else put(paste0("data_", nm), as.double(v))
    }
    writeLines(lev, file.path(W$out, "data_levels.txt"))
}

## ---- tracing ------------------------------------------------------------------
PHASES <- c(opt = 1L, deriv = 3L, reset = 4L, bound = 5L)
tr <- new.env()
tr_reset <- function() {
    tr$par <- list(); tr$dev <- numeric(); tr$ph <- integer(); tr$seg <- integer()
    tr$nseg <- 0L; tr$phase <- PHASES[["opt"]]
    tr$nb_theta <- numeric(); tr$nb_dev <- numeric(); tr$est <- NULL
}
tr$rec <- function(par, d) {
    tr$par[[length(tr$par) + 1L]] <- par + 0
    tr$dev <- c(tr$dev, d); tr$ph <- c(tr$ph, tr$phase); tr$seg <- c(tr$seg, tr$nseg)
}
wrap_fn <- function(f) {          # in f's own environment: optwrap reads environment(fn)$pp
    rho <- environment(f)
    rho$.orig_devfun <- f
    rho$.tr <- tr
    ff <- function(par) { d <- .orig_devfun(par); .tr$rec(par, d); d }
    environment(ff) <- rho
    ff
}
ns <- asNamespace("lme4")
stepOf <- function(f, expr) {
    b <- as.list(body(f))
    i <- which(vapply(b, function(e) identical(e, expr), NA))
    stopifnot(length(i) == 1L)
    i
}
at_reset <- stepOf(ns$optwrap, quote(if (!use.last.params) { fn(opt$par) }))
install_traces <- function() {
    ## one trace per function (a second trace() replaces the first): the entry
    ## (step 1, before `opt` exists) and the reset step share one tracer
    trace("optwrap", where = ns, at = c(1L, at_reset), print = FALSE, tracer = quote({
        .tr <- get("tr", globalenv())
        if (!exists("opt", inherits = FALSE)) {
            .tr$nseg <- .tr$nseg + 1L; .tr$phase <- 1L
            fn <- get("wrap_fn", globalenv())(fn)
        } else .tr$phase <- 4L
    }))
    trace("deriv12", where = ns, print = FALSE,
          tracer = quote({ .t <- get("tr", globalenv()); .t$phase <- 3L }))
    trace("check.boundary", where = ns, print = FALSE, tracer = quote({
        .t <- get("tr", globalenv()); .t$phase <- 5L
        devfun <- get("wrap_fn", globalenv())(devfun)
    }))
    trace("refitNB", where = ns, print = FALSE,
          tracer = quote({ .t <- get("tr", globalenv()); .t$nb_theta <- c(.t$nb_theta, theta) }),
          exit = quote({ .t <- get("tr", globalenv())
                         .t$nb_dev <- c(.t$nb_dev, -2 * as.numeric(logLik(returnValue()))) }))
    trace("est_theta", where = ns, print = FALSE,
          exit = quote({ .t <- get("tr", globalenv()); .t$est <- returnValue() }))
}
remove_traces <- function()
    for (f in c("optwrap", "deriv12", "check.boundary", "refitNB", "est_theta"))
        untrace(f, where = ns)

## ---- one case ---------------------------------------------------------------
run <- function(case, expr, data, verbose_expr = NULL) {
    W$out <- file.path(OUT, case); W$manifest <- character(); W$facts <- character()
    unlink(W$out, recursive = TRUE); dir.create(W$out, recursive = TRUE)
    m0 <- suppressWarnings(eval(expr))                       # untraced reference
    tr_reset(); install_traces()
    warns <- character()
    m <- withCallingHandlers(eval(expr), warning = function(w) {
        warns <<- c(warns, conditionMessage(w)); invokeRestart("muffleWarning") })
    remove_traces()
    stopifnot(identical(fixef(m), fixef(m0)), identical(getME(m, "theta"), getME(m0, "theta")),
              identical(logLik(m), logLik(m0)),
              identical(getME(m, "glmer.nb.theta"), getME(m0, "glmer.nb.theta")),
              identical(m@optinfo, m0@optinfo))
    dump_data(data)
    fact("call", deparse(expr))
    fact("warnings", warns)
    ## theta iterations
    if (!is.null(tr$est)) { put("est_theta", as.numeric(tr$est)); put("est_theta_SE", attr(tr$est, "SE")) }
    put("nb_theta", tr$nb_theta); put("nb_dev", tr$nb_dev)
    fact("nevals", attr(m, "nevals"))
    fact("call_family_theta", m@call$family[["theta"]])
    ## devfun calls
    put("trace_par", if (length(tr$par)) unlist(tr$par) else numeric(0))
    put("trace_npar", vapply(tr$par, length, 1L), type = "i4")
    put("trace_deviance", tr$dev); put("trace_phase", tr$ph, type = "i4")
    put("trace_seg", tr$seg, type = "i4")
    ## fit
    put("fixef", fixef(m)); put("theta", getME(m, "theta")); put("beta", getME(m, "beta"))
    put("glmer_nb_theta", getME(m, "glmer.nb.theta")); put("logLik", logLik(m))
    put("deviance", deviance(m)); put("sigma", sigma(m)); put("u", getME(m, "u"))
    fact("logLik_df", attr(logLik(m), "df"))
    oi <- m@optinfo
    fact("optimizer", oi$optimizer); fact("optinfo_feval", oi$feval)
    fact("optinfo_message", oi$message); fact("optinfo_warnings", unlist(oi$warnings))
    fact("optinfo_control_names", names(oi$control))
    fact("conv_lme4_messages", unlist(oi$conv$lme4$messages))
    put("optinfo_val", oi$val)
    fam <- family(m); fact("family", c(fam$family, fam$link))
    ## post-fit (Track Y3 surface)
    s <- summary(m)
    put("coefficients", s$coefficients, dim(s$coefficients)); put("AICtab", s$AICtab)
    fact("AICtab_names", names(s$AICtab)); put("vcov", as.matrix(vcov(m)), dim(vcov(m)))
    writeLines(capture.output(print(s)), file.path(W$out, "summary.txt"))
    writeLines(capture.output(print(m)), file.path(W$out, "print.txt"))
    put("AIC", AIC(m)); put("BIC", BIC(m)); fact("df_residual", df.residual(m))
    for (ty in c("deviance", "pearson", "response", "working"))
        put(paste0("resid_", ty), residuals(m, ty))
    put("fitted", fitted(m)); put("predict_link", predict(m, type = "link"))
    put("predict_resp", predict(m, type = "response"))
    put("predict_nd_link", predict(m, newdata = data, type = "link"))
    put("predict_nd_resp", predict(m, newdata = data, type = "response"))   # family$linkinv
    vc <- VarCorr(m)
    for (g in names(vc)) put(paste0("varcor_", g), as.matrix(vc[[g]]), dim(as.matrix(vc[[g]])))
    r <- ranef(m, condVar = TRUE)
    for (g in names(r)) {
        put(paste0("ranef_", g), as.matrix(r[[g]]), dim(as.matrix(r[[g]])))
        put(paste0("postVar_", g), as.vector(attr(r[[g]], "postVar")), dim(attr(r[[g]], "postVar")))
    }
    s2 <- simulate(m, nsim = 2, seed = 101)
    writeLines(capture.output(print(s2)), file.path(W$out, "simulate.txt"))
    for (k in names(s2)) put(paste0("sim_", k), s2[[k]])
    su <- simulate(m, nsim = 1, seed = 7, use.u = TRUE)
    for (k in names(su)) put(paste0("simu_", k), su[[k]])
    ## verbose = TRUE text (stdout + messages, in order); same fit
    if (!is.null(verbose_expr)) {
        txt <- capture.output(mv <- withCallingHandlers(suppressWarnings(eval(verbose_expr)),
            message = function(c) { cat(conditionMessage(c)); invokeRestart("muffleMessage") }))
        stopifnot(identical(fixef(mv), fixef(m0)))
        writeLines(txt, file.path(W$out, "verbose.txt"))
    }
    writeLines(c(paste0("# ", deparse(expr), "; lme4 2.1-0, MASS 7.3-65, R 4.5.3; ",
                        "tools/gen_fixture_glmer_nb.R"),
                 "# trace_phase codes: 1=opt 3=deriv 4=reset 5=bound; trace_seg: optwrap call #",
                 W$manifest), file.path(W$out, "manifest.txt"))
    writeLines(W$facts, file.path(W$out, "facts.txt"))
    cat(case, ": devfun calls", length(tr$dev), " refits", length(tr$nb_theta),
        " warnings", length(warns), "\n")
}

run("grouseticks", quote(glmer.nb(TICKS ~ YEAR + scale(HEIGHT) + (1 | BROOD), data = grouseticks)),
    grouseticks,
    quote(glmer.nb(TICKS ~ YEAR + scale(HEIGHT) + (1 | BROOD), data = grouseticks, verbose = TRUE)))
run("grouseticks_initCtrl",
    quote(glmer.nb(TICKS ~ YEAR + scale(HEIGHT) + (1 | BROOD), data = grouseticks,
                   initCtrl = list(theta = 2))), grouseticks)
run("epil", quote(glmer.nb(y ~ trt + V4 + (1 | subject), data = epil)), epil)
run("epil_nbcontrol", quote(glmer.nb(y ~ trt + V4 + (1 | subject), data = epil,
                                     nb.control = glmerControl(optimizer = "bobyqa"))), epil)

## ---- nmath digamma / trigamma on a grid (every dpsifn branch R's theta.ml can reach) ----
W$out <- file.path(OUT, "nmath"); W$manifest <- character(); W$facts <- character()
unlink(W$out, recursive = TRUE); dir.create(W$out, recursive = TRUE)
set.seed(42)
x <- c(1e-300, 1e-20, 1e-10, 1e-5, 0.001, 0.1, 0.5, 1, 1.5, 2, 3.7, 5.777, 7.5, 8.68, 9,
       10, 12.3, 20, 50, 100, 1e3, 1e5, 1e10, 1e15, 4e15, 1e17, 1e300,
       runif(200, 0, 3), runif(200, 0, 40), exp(runif(100, -30, 60)))
put("x", x); put("digamma", digamma(x)); put("trigamma", trigamma(x))
## MASS::negative.binomial(theta)$family: "Negative Binomial(<format(round(theta, 4))>)"
nbth <- c(5.777010902433641, 1e6, 0.12345678, 3.30752, 100, 2, 1/3, 123456.789, 1e-5, 0.00005)
put("nb_family_theta", nbth)
fact("nb_family_name", vapply(nbth, function(t) MASS::negative.binomial(t)$family, ""))
writeLines(W$facts, file.path(W$out, "facts.txt"))
writeLines(c("# digamma/trigamma(x); R 4.5.3 nmath; tools/gen_fixture_glmer_nb.R", W$manifest),
           file.path(W$out, "manifest.txt"))
cat("nmath:", length(x), "points\n")
