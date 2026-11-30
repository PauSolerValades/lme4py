# Track Y3 (WP-GLMM-POST): what a glmer user reads after a fit, from genuine R
# calls: summary object + printed text, print, accessors (fitted / predict /
# residuals / VarCorr / ranef + condVar / vcov / nobs / ngrps / family /
# isGLMM / getME / AIC / BIC / logLik / extractAIC), Wald confint, and
# simulate() for binomial (two-column), poisson, Gamma and the gaussian lmer
# shortcut.  Format D8: manifest.txt + raw little-endian arrays; facts.txt;
# summary.txt/print.txt = capture.output(print(.)) with R's default options.
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_glmer_post.R
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)
stopifnot(packageVersion("lme4") == "2.1.0", getOption("width") == 80L,
          getOption("digits") == 7L)

OUT <- "tests/fixtures/glmer_post"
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
putcsc <- function(name, M) {
    M <- as(M, "dgCMatrix")
    put(paste0(name, ".x"), M@x); put(paste0(name, ".i"), M@i, type = "i4")
    put(paste0(name, ".p"), M@p, type = "i4")
    W$manifest <- c(W$manifest, paste(name, "csc", nrow(M), ncol(M)))
}
fmt <- function(v) if (is.double(v)) sprintf("%.17g", v) else as.character(v)
fact <- function(key, v) {
    v <- fmt(v); stopifnot(!grepl("[\t\n]", v))
    W$facts <- c(W$facts, paste(c(key, v), collapse = "\t"))
}

run <- function(case, expr, nd = NULL) {
    m <- suppressWarnings(eval(expr))
    W$out <- file.path(OUT, case); W$manifest <- character(); W$facts <- character()
    dir.create(W$out, showWarnings = FALSE, recursive = TRUE)
    unlink(list.files(W$out, pattern = "[.](f8|i4|txt)$", full.names = TRUE))
    fact("call", deparse(expr))
    put("fixef", fixef(m)); put("theta", getME(m, "theta")); put("sigma", sigma(m))
    for (k in c("u", "b", "beta", "mu", "y", "offset"))
        put(paste0("getME_", k), getME(m, k))
    fact("fixef_names", names(fixef(m))); fact("theta_names", names(getME(m, "theta")))

    ## summary object
    s <- summary(m)
    put("coefficients", s$coefficients, dim(s$coefficients))
    fact("coefficients_rownames", rownames(s$coefficients))
    fact("coefficients_colnames", colnames(s$coefficients))
    put("summary_sigma", s$sigma); put("summary_logLik", s$logLik)
    put("AICtab", s$AICtab); fact("AICtab_names", names(s$AICtab))
    put("summary_residuals", s$residuals)
    fact("summary_methTitle", s$methTitle); fact("summary_objClass", s$objClass)
    fact("summary_useScale", s$useScale); fact("summary_isLmer", s$isLmer)
    fact("summary_fitMsgs", s$fitMsgs); fact("summary_family", s$family)
    fact("summary_link", s$link); fact("summary_names", names(s))
    put("vcov", as.matrix(vcov(m)), c(length(fixef(m)), length(fixef(m))))
    fact("vcov_dimnames", rownames(vcov(m)))

    ## printed text
    writeLines(capture.output(print(s)), file.path(W$out, "summary.txt"))
    writeLines(capture.output(print(m)), file.path(W$out, "print.txt"))

    ## counts / logLik / AIC / BIC / extractAIC
    fact("nobs", nobs(m)); fact("ngrps", ngrps(m)); fact("ngrps_names", names(ngrps(m)))
    fact("df_residual", df.residual(m))
    ll <- logLik(m)
    put("logLik", ll); fact("logLik_df", attr(ll, "df")); fact("logLik_nobs", attr(ll, "nobs"))
    fact("logLik_print", capture.output(print(ll)))
    put("AIC", AIC(m)); put("BIC", BIC(m)); put("extractAIC", extractAIC(m))
    la <- llikAIC(m); put("llikAIC_AICtab", la$AICtab); fact("llikAIC_AICtab_names", names(la$AICtab))
    fact("isGLMM", isGLMM(m)); fact("isLMM", isLMM(m)); fact("isNLMM", isNLMM(m))
    fact("isREML", isREML(m)); fact("methTitle", methTitle(m@devcomp$dims))
    fam <- family(m); fact("family", c(fam$family, fam$link))

    ## VarCorr
    vc <- VarCorr(m)
    fact("VarCorr_useSc", attr(vc, "useSc")); fact("VarCorr_sc", attr(vc, "sc"))
    fact("VarCorr_names", names(vc))
    for (g in names(vc)) {
        S <- unclass(vc[[g]])[, , drop = FALSE]; attributes(S) <- list(dim = dim(S))
        put(paste0("varcor_", g), as.matrix(vc[[g]]), dim(as.matrix(vc[[g]])))
        put(paste0("cov2sdcor_", g), cov2sdcor(S), dim(S))
    }

    ## residual types, fitted, predict
    for (ty in c("deviance", "pearson", "response", "working"))
        put(paste0("resid_", ty), residuals(m, ty))
    put("fitted", fitted(m))
    put("predict_link", predict(m, type = "link"))
    put("predict_resp", predict(m, type = "response"))
    put("predict_nore", predict(m, re.form = NA, type = "link"))
    if (!is.null(nd)) {
        nd <- eval(nd)
        put("predict_nd_link", predict(m, newdata = nd, type = "link"))
        put("predict_nd_resp", predict(m, newdata = nd, type = "response"))
        put("predict_nd_nore", predict(m, newdata = nd, re.form = NA, type = "link"))
        fact("predict_nd_rows", as.integer(rownames(nd)))
    }
    fact("fitted_names", names(fitted(m)))

    ## ranef + condVar
    r <- ranef(m, condVar = TRUE)
    for (g in names(r)) {
        put(paste0("ranef_", g), as.matrix(r[[g]]), dim(as.matrix(r[[g]])))
        fact(paste0("ranef_", g, "_rownames"), rownames(r[[g]]))
        fact(paste0("ranef_", g, "_colnames"), colnames(r[[g]]))
        put(paste0("postVar_", g), as.vector(attr(r[[g]], "postVar")),
            dim(attr(r[[g]], "postVar")))
    }

    ## Wald confint
    ci <- confint(m, method = "Wald")
    put("confint", as.matrix(ci), dim(ci))
    fact("confint_rownames", rownames(ci)); fact("confint_colnames", colnames(ci))

    ## simulate (fixed seeds)
    s2 <- simulate(m, nsim = 2, seed = 101)
    writeLines(capture.output(print(s2)), file.path(W$out, "simulate.txt"))
    fact("simulate2_names", names(s2)); fact("simulate2_nrow", nrow(s2))
    for (k in names(s2)) put(paste0("sim_", k), s2[[k]])
    su <- simulate(m, nsim = 1, seed = 7, use.u = TRUE)
    writeLines(capture.output(print(su)), file.path(W$out, "simulate_u.txt"))
    fact("simulate_u_names", names(su))
    for (k in names(su)) put(paste0("simu_", k), su[[k]])

    writeLines(c(paste0("# ", deparse(expr), "; lme4 2.1-0, R 4.5.3; tools/gen_fixture_glmer_post.R"),
                 W$manifest), file.path(W$out, "manifest.txt"))
    writeLines(W$facts, file.path(W$out, "facts.txt"))
    cat("wrote", case, ":", length(W$manifest), "arrays,", length(W$facts), "facts\n")
}

run("cbpp_binomial_nAGQ1",
    quote(glmer(cbind(incidence, size - incidence) ~ period + (1 | herd),
                cbpp, binomial, nAGQ = 1L)),
    quote(cbpp[c(1, 3, 5, 7), ]))
run("cbpp_binomial_nAGQ0",
    quote(glmer(cbind(incidence, size - incidence) ~ period + (1 | herd),
                cbpp, binomial, nAGQ = 0L)))
set.seed(101)
gt <- grouseticks
gt$wts <- runif(nrow(gt), 0.5, 2)
run("grouseticks_poisson",
    quote(glmer(TICKS ~ YEAR + (1 | BROOD), gt, poisson, nAGQ = 1L,
                offset = log(gt$HEIGHT), weights = gt$wts)),
    quote(gt[c(1, 3, 5, 7), ]))
run("sleepstudy_gamma",
    quote(glmer(Reaction ~ Days + (Days | Subject), sleepstudy, Gamma)))
run("sleepstudy_gaussian",
    quote(glmer(Reaction ~ Days + (Days | Subject), sleepstudy, gaussian)))

cat("done\n")