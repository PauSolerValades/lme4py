# Track Y1: dump R's glmer C-core inputs, devfun values and PIRLS state.
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_glmer_core.R
#
# Format (tests/fixtures/README.md, D8): one raw little-endian file per array,
# float64 (.f8) or int32 (.i4), plus manifest.txt "name dtype dim1 [dim2]";
# sparse dgCMatrix M -> M.x/.i/.p with manifest line "M csc nrow ncol".
#
# For each family/model we dump, per (stage, par): the pp/resp state just before
# `.Call(glmerLaplace, ...)` (so Python can rebuild the core objects and call the
# same entry), the returned deviance, and the post-PIRLS state resp$mu,
# pp$u(1), pp$beta(1).
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)
root <- "tests/fixtures/glmer_core"
unlink(root, recursive = TRUE); dir.create(root, recursive = TRUE)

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
putcsc2 <- function(out, name, M) {
    putcsc(out, name, M)
}

lines <- character()
note <- function(s) lines <<- c(lines, s)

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
    putvec(out, paste0(pre, "n"), resp$n)
}

run_model <- function(tag, formula, data, family) {
    out <- file.path(root, tag); dir.create(out, recursive = TRUE)
    mstart <- length(manifest)
    glmod <- glFormula(formula, data, family = family)
    rt <- glmod$reTrms
    mkrho <- function(nAGQ) {
        dv <- do.call(mkGlmerDevfun,
                      c(glmod[c("fr", "X", "reTrms", "family")],
                        list(nAGQ = 0L, control = glmerControl(), maxit = 100L)))
        if (nAGQ > 0L) return(environment(updateGlmerDevfun(dv, rt, nAGQ = nAGQ)))
        environment(dv)
    }
    ## construction arrays: the fresh nAGQ=0 rho, before any devfun call
    rho <- mkrho(0L)
    dump_pp(out, "init_pp_", rho$pp)
    dump_resp(out, "init_resp_", rho$resp)
    putvec(out, "init_lp0", rho$pp$linPred(1))
    putvec(out, "init_baseOffset", rho$resp$offset)
    note(paste0(tag, " family ", rho$resp$family$family, " link ", rho$resp$family$link))
    putvec(out, "family_link_code", c(match(rho$resp$family$family,
        c("binomial", "poisson", "Gamma", "gaussian", "inverse.gaussian")),
        match(rho$resp$family$link, c("logit", "probit", "cauchit", "cloglog",
        "identity", "log", "sqrt", "inverse", "1/mu^2"))))
    m <- glmer(formula, data, family = family)
    th <- getME(m, "theta")

    eval_at <- function(nAGQ, k, par) {
        rho <- mkrho(nAGQ)
        pp <- rho$pp; resp <- rho$resp
        tol <- rho$tolPwrss; maxit <- rho$maxit
        if (nAGQ == 0L) {
            theta <- rho$mkTheta(as.double(par))
            resp$updateMu(rho$lp0)
            pp$setTheta(theta)
            GQmat <- GHrule(0L); fac <- NULL; spars <- numeric(0)
        } else {
            theta <- rho$mkTheta(as.double(par[rho$dpars]))
            spars <- as.double(par[-rho$dpars])
            resp$setOffset(rho$baseOffset)
            resp$updateMu(rho$lp0)
            pp$setTheta(theta)
            resp$setOffset(rho$baseOffset + pp$X %*% spars)
            GQmat <- rho$GQmat; fac <- rho$fac
        }
        pre <- sprintf("s%d_p%d_", nAGQ, k)
        dump_pp(out, paste0(pre, "pp_"), pp); dump_resp(out, paste0(pre, "resp_"), resp)
        putvec(out, paste0(pre, "muEta"), resp$muEta())
        putvec(out, paste0(pre, "variance"), resp$variance())
        putvec(out, paste0(pre, "devResid"), resp$devResid())
        putvec(out, paste0(pre, "sqrtWrkWt"), resp$sqrtWrkWt())
        putvec(out, paste0(pre, "par"), par); putvec(out, paste0(pre, "theta"), theta)
        putvec(out, paste0(pre, "spars"), spars)
        putvec(out, paste0(pre, "tol"), tol); putvec(out, paste0(pre, "maxit"), maxit)
        val <- lme4:::glmerPwrssUpdate(pp, resp, tol = tol, GQmat = GQmat, compDev = TRUE,
                                grpFac = fac, maxit = maxit)
        resp$updateWts()
        putvec(out, paste0(pre, "deviance"), val)
        putvec(out, paste0(pre, "mu"), resp$mu)
        putvec(out, paste0(pre, "post_resDev"), resp$resDev())
        putvec(out, paste0(pre, "post_aic"), resp$aic())
        putvec(out, paste0(pre, "u1"), pp$u(1))
        putvec(out, paste0(pre, "beta1"), pp$beta(1))
        note(sprintf("%s s%d p%d dev %.17g", tag, nAGQ, k, val))
    }

    par0 <- rho$mkPar(th)
    beta0 <- fixef(m)
    for (nAGQ in c(0L, 1L)) {
        rho <- mkrho(nAGQ)
        if (nAGQ == 0L) {
            pars <- list(par0, par0 + 0.1, rho$mkPar(th))
        } else {
            pars <- list(c(par0, beta0), c(par0 + 0.1, beta0), c(rho$mkPar(th), beta0))
        }
        for (k in seq_along(pars)) eval_at(nAGQ, k, pars[[k]])
    }
    writeLines(c(paste0("# glmer C core fixture: ", tag),
                 manifest[(mstart + 1):length(manifest)]), file.path(out, "manifest.txt"))
}

run_model("cbpp_binomial", cbind(incidence, size - incidence) ~ period + (1 | herd),
          cbpp, binomial)
run_model("grouseticks_poisson", TICKS ~ YEAR + (1 | BROOD), grouseticks, poisson)

writeLines(lines, file.path(root, "facts.txt"))
cat("wrote", root, "\n")