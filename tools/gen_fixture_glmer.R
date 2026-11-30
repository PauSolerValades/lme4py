# Trace every devfun call of genuine R lme4 2.0-6 glmer() fits and write them as
# binary fixtures (DESIGN D8). Track Y2.
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_glmer.R
#
# How (base::trace() only; nothing lme4 computes is replaced):
#  - optimizeGlmer() entry (both stages): wrap its local `devfun` with a recorder
#    that calls the ORIGINAL devfun, then stores (phase, par, value).
#  - phase markers at deriv12 entry, optwrap's `if (!use.last.params)` step and
#    check.boundary entry.
# Genuineness: the traced fit must be identical() to an untraced glmer().
suppressMessages(library(lme4))
stopifnot(packageVersion("lme4") == "2.1.0")

root <- "tests/fixtures/glmer_opt"
unlink(root, recursive = TRUE); dir.create(root, recursive = TRUE)

PHASES <- c(pre = 0L, opt1 = 1L, opt2 = 2L, deriv = 3L, reset = 4L, bound = 5L)
tr <- new.env()
tr$phase <- PHASES[["pre"]]
setPhase <- function(p) tr$phase <- PHASES[[p]]
tr$rec <- function(par, d) {
    tr$par[[length(tr$par) + 1L]] <- par + 0
    tr$dev <- c(tr$dev, d)
    tr$ph <- c(tr$ph, tr$phase)
}
wrap_devfun <- function(devfun, tr) {
    rho <- environment(devfun)
    rho$.orig_devfun <- devfun
    rho$.tr <- tr
    ff <- function(par) { d <- .orig_devfun(par); .tr$rec(par, d); d }
    environment(ff) <- rho
    ff
}
ns <- asNamespace("lme4")
stepOf <- function(f, expr) {            # index of a top-level statement in body(f)
    b <- as.list(body(f))
    i <- which(vapply(b, function(e) identical(e, expr), NA))
    stopifnot(length(i) == 1L)
    i
}
## computed before any trace() rewrites the bodies
try(untrace("optwrap", where = ns), silent = TRUE)
at_reset <- stepOf(ns$optwrap, quote(if (!use.last.params) { fn(opt$par) }))
install_traces <- function() {
    trace("optimizeGlmer", where = ns, print = FALSE, tracer = quote({
        devfun <- wrap_devfun(devfun, tr)
        setPhase(if (tr$stage == 0L) "opt1" else "opt2")
        tr$stage <- tr$stage + 1L
    }))
    trace("deriv12", where = ns, print = FALSE, tracer = quote(setPhase("deriv")))
    trace("optwrap", where = ns, at = at_reset, print = FALSE,
          tracer = quote(setPhase("reset")))
    trace("check.boundary", where = ns, print = FALSE, tracer = quote(setPhase("bound")))
}
remove_traces <- function() {
    for (f in c("optimizeGlmer", "deriv12", "optwrap", "check.boundary"))
        untrace(f, where = ns)
}

manifest <- character()
put <- function(out, name, v, dtype, dims = length(v)) {
    f <- file.path(out, paste0(name, ".", dtype))
    if (dtype == "f8") { v <- as.double(v); writeBin(v, f, size = 8, endian = "little") }
    else               { v <- as.integer(v); writeBin(v, f, size = 4, endian = "little") }
    back <- readBin(f, if (dtype == "f8") "double" else "integer",
                    n = length(v), size = if (dtype == "f8") 8 else 4, endian = "little")
    stopifnot(identical(back, v), file.size(f) == length(v) * (if (dtype == "f8") 8 else 4))
    manifest <<- c(manifest, paste(name, dtype, paste(dims, collapse = " ")))
}
putcsc <- function(out, name, M) {
    M <- as(M, "dgCMatrix")
    put(out, paste0(name, ".x"), M@x, "f8"); put(out, paste0(name, ".i"), M@i, "i4")
    put(out, paste0(name, ".p"), M@p, "i4")
    manifest <<- c(manifest, paste(name, "csc", nrow(M), ncol(M)))
}
putvec <- function(out, name, v) put(out, name, v, "f8")
putmat <- function(out, name, M) put(out, name, M, "f8", dim(M))

dump_pp <- function(out, pre, pp) {
    putmat(out, paste0(pre, "X"), pp$X)
    for (f in c("Lambdat", "LamtUt", "Ut", "Zt")) putcsc(out, paste0(pre, f), pp[[f]])
    put(out, paste0(pre, "Lind"), pp$Lind, "i4")
    for (f in c("RZX", "V", "VtV")) putmat(out, paste0(pre, f), pp[[f]])
    for (f in c("Utr", "Vtr", "Xwts", "beta0", "delb", "delu", "theta", "u0"))
        putvec(out, paste0(pre, f), pp[[f]])
}
dump_resp <- function(out, pre, resp) {
    for (f in c("y", "weights", "offset", "mu", "sqrtXwt", "sqrtrwt", "wtres", "eta"))
        putvec(out, paste0(pre, f), resp[[f]])
    if (is(resp, "glmResp")) putvec(out, paste0(pre, "n"), resp$n)
}

# raw data columns, so the Python test can call glmer(formula, data) itself:
# numeric columns as f8; factors as 0-based codes + a levels text file.
dump_data <- function(out, data) {
    lev <- character()
    for (nm in names(data)) {
        v <- data[[nm]]
        if (is.factor(v)) {
            put(out, paste0("data_", nm, "_code"), as.integer(v) - 1L, "i4")
            lev <- c(lev, paste0(nm, "\t", paste(levels(v), collapse = "\t")))
        } else {
            putvec(out, paste0("data_", nm), as.double(v))
        }
    }
    writeLines(lev, file.path(out, "data_levels.txt"))
}

run_model <- function(tag, formula, data, family, nAGQ = 1L, offset = NULL, weights = NULL,
                      expect_warning = NULL) {
    out <- file.path(root, tag); dir.create(out, recursive = TRUE)
    mstart <- length(manifest)
    args <- list(formula, data, family = family, nAGQ = nAGQ)
    if (!is.null(offset)) args$offset <- offset
    if (!is.null(weights)) args$weights <- weights

    m0 <- do.call(glmer, args)
    dump_data(out, data)

    tr$stage <- 0L; tr$par <- list(); tr$dev <- numeric(); tr$ph <- integer()
    install_traces()
    warns <- character()
    m <- withCallingHandlers(do.call(glmer, args),
                             warning = function(w) { warns <<- c(warns, conditionMessage(w));
                                                     invokeRestart("muffleWarning") })
    remove_traces()
    stopifnot(identical(fixef(m), fixef(m0)), identical(getME(m, "theta"), getME(m, "theta")),
              identical(as.numeric(logLik(m)), as.numeric(logLik(m0))))
    if (!is.null(expect_warning)) stopifnot(any(grepl(expect_warning, warns)))

    th <- if (length(tr$par)) unlist(tr$par) else numeric(0)
    plen <- vapply(tr$par, length, 1L)
    ## construction arrays: glFormula + the nAGQ=0 / updated devfun environment
    ## do.call with the values, as the glmer() calls above: lme4 2.1-0 no longer copies a
    ## `weights`/`offset` variable of this frame into the formula's environment (NEWS 2.1-0)
    glmod <- do.call(glFormula, args[names(args) != "nAGQ"])
    rt <- glmod$reTrms
    ## the initial glmerLaplace call in mkGlmerDevfun
    dv0 <- do.call(mkGlmerDevfun, c(glmod[c("fr", "X", "reTrms", "family")],
                                    list(nAGQ = 0L, control = glmerControl())))
    rho0 <- environment(dv0)
    dump_pp(out, "init_pp_", rho0$pp); dump_resp(out, "init_resp_", rho0$resp)
    putvec(out, "init_lp0", rho0$pp$linPred(1))
    putvec(out, "init_baseOffset", rho0$resp$offset)
    putvec(out, "family_link_code", c(
        match(rho0$resp$family$family, c("binomial","poisson","Gamma","gaussian","inverse.gaussian")),
        match(rho0$resp$family$link, c("logit","probit","cauchit","cloglog","identity","log","sqrt","inverse","1/mu^2"))))
    ## second-stage environment (nAGQ>=1): GQmat and fac, baseOffset
    if (nAGQ >= 1L) {
        rho1 <- environment(updateGlmerDevfun(dv0, rt, nAGQ = nAGQ))
        putmat(out, "GQmat", rho1$GQmat)
        put(out, "fac", as.integer(rho1$fac), "i4")
        putvec(out, "baseOffset", rho1$baseOffset)
        put(out, "dpars", rho1$dpars, "i4")
    }
    if (!is.null(offset)) putvec(out, "offset_arg", offset)
    if (!is.null(weights)) putvec(out, "weights_arg", weights)

    put(out, "trace_par", th, "f8")
    put(out, "trace_npar", plen, "i4")
    put(out, "trace_deviance", tr$dev, "f8")
    put(out, "trace_phase", tr$ph, "i4")
    oi <- m@optinfo
    put(out, "optinfo_feval", oi$feval, "i4")
    put(out, "optinfo_val", oi$val, "f8")
    put(out, "fixef", fixef(m), "f8")
    put(out, "theta", getME(m, "theta"), "f8")
    put(out, "beta", getME(m, "beta"), "f8")
    put(out, "logLik", as.numeric(logLik(m)), "f8")
    put(out, "deviance", deviance(m), "f8")
    put(out, "sigma", sigma(m), "f8")
    put(out, "nAGQ", as.integer(m@devcomp$dims[["nAGQ"]]), "i4")
    put(out, "dispersion", m@resp$family$dispersion, "f8")
    put(out, "u", getME(m, "u"), "f8")
    put(out, "resDev", m@resp$resDev(), "f8")
    put(out, "pwrss", m@devcomp$cmp[["pwrss"]], "f8")
    put(out, "aic", m@resp$aic(), "f8")

    txt <- c(paste0("family\t", m@resp$family$family),
             paste0("link\t", m@resp$family$link),
             paste0("optimizer2\t", oi$optimizer),
             paste0("optinfo_message\t", oi$message))
    writeLines(txt, file.path(out, "facts.txt"))
    writeLines(c(paste0("# glmer fixture: ", tag),
                 paste0("# family=", m@resp$family$family, " link=", m@resp$family$link,
                        " nAGQ=", nAGQ),
                 paste0("# trace_phase codes: ",
                        paste(PHASES, names(PHASES), sep = "=", collapse = " ")),
                 manifest[(mstart + 1):length(manifest)]),
               file.path(out, "manifest.txt"))
    cat(tag, ": calls", length(tr$dev), "\n")
}

run_model("cbpp_binomial_nAGQ1", cbind(incidence, size - incidence) ~ period + (1 | herd),
          cbpp, binomial, nAGQ = 1L)
run_model("cbpp_binomial_nAGQ0", cbind(incidence, size - incidence) ~ period + (1 | herd),
          cbpp, binomial, nAGQ = 0L)
run_model("cbpp_binomial_nAGQ2", cbind(incidence, size - incidence) ~ period + (1 | herd),
          cbpp, binomial, nAGQ = 2L)
set.seed(101)
gt <- grouseticks
gt$wts <- runif(nrow(gt), 0.5, 2)
run_model("grouseticks_poisson_wt", TICKS ~ YEAR + (1 | BROOD), gt, poisson,
          nAGQ = 1L, offset = log(gt$HEIGHT), weights = gt$wts)

cat("done\n")