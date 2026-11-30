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
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)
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
                      expect_warning = NULL, control = NULL) {
    out <- file.path(root, tag); dir.create(out, recursive = TRUE)
    mstart <- length(manifest)
    args <- list(formula, data, family = family, nAGQ = nAGQ)
    if (!is.null(offset)) args$offset <- offset
    if (!is.null(weights)) args$weights <- weights
    if (!is.null(control)) args$control <- control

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
    glmod <- do.call(glFormula, args[!names(args) %in% c("nAGQ", "control")])
    rt <- glmod$reTrms
    ## the initial glmerLaplace call in mkGlmerDevfun
    dv0 <- do.call(mkGlmerDevfun, c(glmod[c("fr", "X", "reTrms", "family")],
                                    list(nAGQ = 0L, control = if (is.null(control)) glmerControl() else control)))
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
    put(out, "devcomp_dims", m@devcomp$dims, "f8")      # integer with NA: as double
    put(out, "phi", m@resp$phi(), "f8")
    put(out, "vcov", as.matrix(vcov(m)), "f8", dim(vcov(m)))

    txt <- c(paste0("family\t", m@resp$family$family),
             paste0("link\t", m@resp$family$link),
             paste0("optimizer2\t", oi$optimizer),
             paste0("optinfo_message\t", oi$message),
             paste0("devcomp_dims_names\t", paste(names(m@devcomp$dims), collapse = "\t")),
             paste0("warnings\t", paste(gsub("\n", "\\\\n", warns), collapse = "\t")))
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

## lme4 2.1-0 (Track M1): free-dispersion families (phi profiled around PIRLS) and
## glmerControl(disp_method, maxPhiIter, disp_dof_correction)
run_model("sleepstudy_gamma_moment", Reaction ~ Days + (Days | Subject), sleepstudy, Gamma)
run_model("sleepstudy_gamma_oldbuggy", Reaction ~ Days + (Days | Subject), sleepstudy, Gamma,
          control = glmerControl(disp_method = "old/buggy"))
run_model("sleepstudy_gamma_nodof", Reaction ~ Days + (Days | Subject), sleepstudy, Gamma,
          control = glmerControl(disp_dof_correction = FALSE))
run_model("sleepstudy_gamma_maxphi2", Reaction ~ Days + (Days | Subject), sleepstudy, Gamma,
          control = glmerControl(maxPhiIter = 2))
run_model("sleepstudy_gamma_nAGQ5", Reaction ~ Days + (1 | Subject), sleepstudy, Gamma, nAGQ = 5L)
run_model("sleepstudy_gaussian_log", Reaction ~ Days + (1 | Subject), sleepstudy,
          gaussian(link = "log"))
run_model("sleepstudy_invgauss_log", Reaction ~ Days + (1 | Subject), sleepstudy,
          inverse.gaussian(link = "log"))
## 11 parameters (2 theta + 9 beta): glmerControl's check.conv.nparmax = 20 computes the
## derivatives (lmerControl's 10 would not)
run_model("grouseticks_npar11", TICKS ~ YEAR * (cHEIGHT + I(cHEIGHT^2)) + (1 | BROOD) + (1 | LOCATION),
          grouseticks, poisson, nAGQ = 1L)
## lme4 2.1-0: an ar1() term at zero variance gives rho NA + a warning (2.0-6: an error),
## also when only the nAGQ = 0 stage ends there (seed 4); seed 11 ends at theta = 0
ar1data <- function(seed) {
    d <- expand.grid(t = 1:4, g = factor(sprintf("g%02d", 1:15)))
    d$ft <- factor(d$t)
    set.seed(seed)
    d$yn <- rnorm(nrow(d)); d$yb <- rbinom(nrow(d), 1, 0.5)
    d
}
run_model("ar1_zero_stage1", yb ~ t + ar1(0 + ft | g, hom = TRUE), ar1data(4), binomial,
          expect_warning = "'rho' is not identifiable")
run_model("ar1_zero_final", yb ~ t + ar1(0 + ft | g, hom = TRUE), ar1data(11), binomial,
          expect_warning = "'rho' is not identifiable")
## cs() at zero variance (rho NA + warnings); a structured term with a Hessian: vcov drops
## getParLength (2) rows, not length(theta) (7; 2.0-6 then used the RX estimate, GH #996)
run_model("cs_zero_grouseticks", TICKS ~ YEAR + cs(1 + cHEIGHT | BROOD), grouseticks, poisson,
          expect_warning = "'rho' is not identifiable")
run_model("cbpp_cs_hom", cbind(incidence, size - incidence) ~ period + cs(0 + period | herd, hom = TRUE),
          cbpp, binomial)

## glmerControl()'s 2.1-0 options: defaults and R's errors (key<TAB>value, D8)
ctl <- glmerControl()
errs <- vapply(list(quote(glmerControl(disp_method = "x")), quote(glmerControl(maxPhiIter = 0)),
                    quote(glmerControl(maxPhiIter = c(1, 2))),
                    quote(glmerControl(disp_dof_correction = NA))),
               function(e) tryCatch({ eval(e); "no error" }, error = conditionMessage), "")
writeLines(c(paste0("default_disp_method\t", ctl$disp_method),
             paste0("default_maxPhiIter\t", ctl$maxPhiIter, "\t", typeof(ctl$maxPhiIter)),
             paste0("default_disp_dof_correction\t", ctl$disp_dof_correction),
             paste0("default_check.conv.nparmax\t", ctl$checkConv$check.conv.nparmax),
             paste0("error_disp_method\t", errs[1]), paste0("error_maxPhiIter_0\t", errs[2]),
             paste0("error_maxPhiIter_len2\t", errs[3]), paste0("error_dof_NA\t", errs[4])),
           file.path(root, "glmerControl.txt"))

cat("done\n")