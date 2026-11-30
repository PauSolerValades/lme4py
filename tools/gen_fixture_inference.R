# Track H (WP-INF): what users read after an lmer() fit, from genuine R calls:
# vcov, summary (object + printed text), print, coef, nobs, ngrps, df.residual,
# logLik/AIC/BIC/extractAIC/llikAIC, isSingular/isREML/isLMM..., getME (common
# names), formula, model.matrix, model.frame, weights, family, methTitle,
# formatVC, cov2sdcor/sdcor2cov.
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_inference.R
# Out: tests/fixtures/inference/<case>/ (format D8: manifest.txt + .f8/.i4;
#      facts.txt: key<TAB>v1<TAB>v2..., doubles %.17g; summary.txt / print.txt:
#      capture.output() of print(summary(m)) and print(m), R's default options
#      (width 80, digits 7)).
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)
stopifnot(packageVersion("lme4") == "2.1.0", packageVersion("reformulas") == "0.4.4",
          packageVersion("Matrix") == "1.7.5", getOption("width") == 80L,
          getOption("digits") == 7L)
OUT <- "tests/fixtures/inference"
readf8 <- function(f) readBin(f, "double", n = file.size(f) / 8, size = 8, endian = "little")

## singular data: as tools/gen_fixture_opt_sleepstudy.R (checked against its y.f8)
sing <- sleepstudy
b <- sapply(split(sing, sing$Subject), function(s) unname(coef(lm(Reaction ~ Days, s))[2]))
sing$y <- sing$Reaction - (b[as.character(sing$Subject)] - mean(b)) * sing$Days
stopifnot(identical(sing$y, readf8("tests/fixtures/sleepstudy_ml_opt/singular/y.f8")))

CASES <- list(
    sleepstudy_ml   = quote(lmer(Reaction ~ Days + (Days | Subject), sleepstudy, REML = FALSE)),
    sleepstudy_reml = quote(lmer(Reaction ~ Days + (Days | Subject), sleepstudy)),
    singular_ml     = quote(lmer(y ~ Days + (Days | Subject), sing, REML = FALSE)),
    dyestuff_reml   = quote(lmer(Yield ~ 1 + (1 | Batch), Dyestuff)),
    cake_reml       = quote(lmer(angle ~ recipe + temp + (1 | replicate), cake)),
    intercept_ml    = quote(lmer(Reaction ~ Days + (1 | Subject), sleepstudy, REML = FALSE)),
    ## convergence code 5 + lme4 max|grad| message (Track G's maxeval40 branch case)
    maxeval_ml      = quote(lmer(Reaction ~ Days + (Days | Subject), sleepstudy, REML = FALSE,
                                 control = lmerControl(optCtrl = list(maxeval = 40)))))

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
putsp <- function(name, M) {              # dgCMatrix slots (README: sparse format)
    M <- as(M, "CsparseMatrix"); stopifnot(is(M, "dgCMatrix"))
    put(paste0(name, ".x"), M@x); put(paste0(name, ".i"), M@i, type = "i4")
    put(paste0(name, ".p"), M@p, type = "i4")
    W$manifest <- c(W$manifest, paste(name, "csc", nrow(M), ncol(M)))
}
fmt <- function(v) if (is.double(v)) sprintf("%.17g", v) else as.character(v)
fact <- function(key, v) {
    v <- fmt(v); stopifnot(!grepl("[\t\n]", v))
    W$facts <- c(W$facts, paste(c(key, v), collapse = "\t"))
}

run <- function(case, call) {
    m <- suppressWarnings(eval(call))
    W$out <- file.path(OUT, case); W$manifest <- character(); W$facts <- character()
    dir.create(W$out, showWarnings = FALSE, recursive = TRUE)
    unlink(list.files(W$out, pattern = "[.](f8|i4|txt)$", full.names = TRUE))
    fact("call", deparse(call))
    p <- length(fixef(m))
    put("fixef", fixef(m)); put("theta", getME(m, "theta")); put("sigma", sigma(m))

    ## 1. vcov (WP-INF 1)
    V <- vcov(m)
    stopifnot(is(V, "dpoMatrix"), V@uplo == "U")
    C <- V@factors$correlation
    put("unsc", m@pp$unsc(), c(p, p))
    put("vcov", as.matrix(V), c(p, p))
    put("vcov_x", V@x, c(p, p))                     # raw slot (both triangles)
    put("vcov_cor_x", C@x, c(p, p)); put("vcov_cor_sd", C@sd)
    fact("vcov_dimnames", rownames(V))

    ## 2. summary object (WP-INF 2)
    s <- summary(m)
    put("coefficients", s$coefficients, dim(s$coefficients))
    fact("coefficients_rownames", rownames(s$coefficients))
    fact("coefficients_colnames", colnames(s$coefficients))
    put("summary_sigma", s$sigma); put("summary_logLik", s$logLik)
    put("AICtab", s$AICtab); fact("AICtab_names", names(s$AICtab))
    put("summary_residuals", s$residuals)
    put("summary_residuals_quantile", quantile(s$residuals, na.rm = TRUE))
    stopifnot(identical(s$vcov, V), identical(s$varcor, VarCorr(m)),
              identical(unname(s$ngrps), unname(ngrps(m))))
    fact("summary_methTitle", s$methTitle); fact("summary_objClass", s$objClass)
    fact("summary_useScale", s$useScale); fact("summary_isLmer", s$isLmer)
    fact("summary_fitMsgs", s$fitMsgs); fact("summary_corrSet", s$corrSet)
    fact("summary_family", is.null(s$family)); fact("summary_names", names(s))

    ## 2/3. printed text
    writeLines(capture.output(print(s)), file.path(W$out, "summary.txt"))
    writeLines(capture.output(print(m)), file.path(W$out, "print.txt"))
    writeLines(capture.output(print(summary(m, correlation = FALSE))),
               file.path(W$out, "summary_nocor.txt"))
    writeLines(capture.output(print(s, ranef.comp = "Std.Dev.", digits = 3)),
               file.path(W$out, "summary_sd_digits3.txt"))

    ## 4. coef, nobs, ngrps, df.residual, logLik, AIC, BIC, extractAIC, llikAIC
    cf <- coef(m)
    stopifnot(class(cf) == "coef.mer")
    fact("coef_names", names(cf))
    for (g in names(cf)) {
        put(paste0("coef_", g), as.matrix(cf[[g]]), dim(cf[[g]]))
        fact(paste0("coef_", g, "_rownames"), rownames(cf[[g]]))
        fact(paste0("coef_", g, "_colnames"), colnames(cf[[g]]))
    }
    fact("nobs", nobs(m))
    fact("ngrps", ngrps(m)); fact("ngrps_names", names(ngrps(m)))
    fact("df_residual", df.residual(m))
    ll <- logLik(m)
    put("logLik", ll); fact("logLik_df", attr(ll, "df")); fact("logLik_nobs", attr(ll, "nobs"))
    fact("logLik_nall", attr(ll, "nall"))
    fact("logLik_print", capture.output(print(ll)))
    put("AIC", AIC(m)); put("BIC", BIC(m))
    if (!isREML(m)) put("extractAIC", extractAIC(m))
    la <- llikAIC(m)
    put("llikAIC_AICtab", la$AICtab); fact("llikAIC_AICtab_names", names(la$AICtab))

    ## 5. predicates
    fact("isSingular", isSingular(m)); fact("isREML", isREML(m))
    fact("isLMM", isLMM(m)); fact("isGLMM", isGLMM(m)); fact("isNLMM", isNLMM(m))
    fact("isSingular_tol0.5", isSingular(m, tol = 0.5))

    ## 6. getME, formula, model.matrix, model.frame, weights, family, na.action
    put("X", getME(m, "X"), dim(getME(m, "X")))
    fact("X_colnames", colnames(getME(m, "X")))
    putsp("Zt", getME(m, "Zt")); putsp("Z", getME(m, "Z"))
    putsp("Lambdat", getME(m, "Lambdat")); putsp("Lambda", getME(m, "Lambda"))
    putsp("A", getME(m, "A"))
    for (nm in c("y", "mu", "u", "beta", "offset", "sigma"))
        put(paste0("getME_", nm), getME(m, nm))
    put("getME_b", as.vector(getME(m, "b")))
    put("getME_RX", getME(m, "RX"), c(p, p))
    put("getME_RZX", getME(m, "RZX"), dim(getME(m, "RZX")))
    put("getME_Lind", getME(m, "Lind"), type = "i4")
    put("getME_Gp", getME(m, "Gp"), type = "i4")
    th <- getME(m, "theta"); put("getME_theta", th); fact("getME_theta_names", names(th))
    lo <- getME(m, "lower"); put("getME_lower", lo); fact("getME_lower_names", names(lo))
    pa <- getME(m, "par"); put("getME_par", pa); fact("getME_par_names", names(pa))
    fe <- getME(m, "fixef"); put("getME_fixef", fe); fact("getME_fixef_names", names(fe))
    for (nm in c("REML", "is_REML", "n_rtrms", "n_rfacs", "N", "n", "p", "q", "npar", "k", "m"))
        fact(paste0("getME_", nm), getME(m, nm))
    for (nm in c("p_i", "l_i", "q_i", "m_i")) {
        v <- getME(m, nm); fact(paste0("getME_", nm), v); fact(paste0("getME_", nm, "_names"), names(v))
    }
    Tp <- getME(m, "Tp"); fact("getME_Tp", Tp); fact("getME_Tp_names", names(Tp))
    cn <- getME(m, "cnms")
    fact("getME_cnms", paste0(names(cn), "=", vapply(cn, paste, "", collapse = ",")))
    fl <- getME(m, "flist"); fact("getME_flist", names(fl))
    for (g in names(fl)) fact(paste0("getME_flist_", g), levels(fl[[g]]))
    fact("formula", deparse(formula(m)))
    fact("formula_fixed", deparse(formula(m, fixed.only = TRUE)))
    fact("formula_random", deparse(formula(m, random.only = TRUE)))
    mm <- model.matrix(m)
    stopifnot(identical(unname(mm), unname(getME(m, "X"))))
    fact("model_matrix_dimnames", colnames(mm)); fact("model_matrix_assign", attr(mm, "assign"))
    fact("model_matrix_contrasts", paste0(names(attr(mm, "contrasts")), "=",
                                          unlist(attr(mm, "contrasts"))))
    fr <- model.frame(m)
    fact("model_frame_names", names(fr))
    fact("model_frame_classes", vapply(fr, function(x) class(x)[1], ""))
    for (k in names(fr)) if (is.numeric(fr[[k]])) put(paste0("model_frame_", k), fr[[k]])
    frf <- model.frame(m, fixed.only = TRUE); fact("model_frame_fixed_names", names(frf))
    put("weights", weights(m)); put("weights_working", weights(m, type = "working"))
    fam <- family(m); fact("family", c(fam$family, fam$link))
    fact("na_action_is_null", is.null(na.action(m)))

    ## 7. methTitle, formatVC, cov2sdcor / sdcor2cov
    fact("methTitle", methTitle(m@devcomp$dims))
    vc <- VarCorr(m)
    for (comp in list("Std.Dev.", "Variance", c("Variance", "Std.Dev."))) {
        f <- formatVC(vc, comp = comp)
        key <- paste0("formatVC_", paste(comp, collapse = "+"))
        fact(paste0(key, "_dim"), dim(f)); fact(paste0(key, "_colnames"), colnames(f))
        fact(key, c(f))                              # column-major
    }
    fv <- formatVC(vc, digits = 3)
    fact("formatVC_digits3", c(fv))
    for (g in names(vc)) {
        S <- unclass(vc[[g]])[, , drop = FALSE]; attributes(S) <- list(dim = dim(S))
        sc <- cov2sdcor(S)
        put(paste0("cov2sdcor_", g), sc, dim(sc))
        put(paste0("sdcor2cov_", g), sdcor2cov(sc), dim(sc))
    }

    writeLines(c(paste0("# ", deparse(call), "; lme4 2.1-0, R 4.5.3; tools/gen_fixture_inference.R"),
                 W$manifest), file.path(W$out, "manifest.txt"))
    writeLines(W$facts, file.path(W$out, "facts.txt"))
    cat("wrote", case, ":", length(W$manifest), "arrays,", length(W$facts), "facts\n")
}

for (case in names(CASES)) run(case, CASES[[case]])

## formula deparse (R's spacing; formula(m) and print's "Formula:" line):
## input string <TAB> deparse(as.formula(input))
DEP <- c("Reaction~Days+(Days|Subject)", "y ~ 1+(1|a/b)", "y ~ x*z + (0 + x || g) - 1",
         "log(y) ~ poly(x,2) + I(x^2) + a:b + (1|g)", "y~-1+x", "y ~ x %in% g + (1|g1:g2)",
         "  y ~   x  +  ( x  |  g )  ")
writeLines(paste0(DEP, "\t", vapply(DEP, function(s) deparse(as.formula(s)), "")),
           file.path(OUT, "deparse.txt"))

## R's formatting primitives on random input (lme4python/rformat.py):
## round(x, d), format(x, digits, nsmall), zapsmall, quantile(type 7), abbreviate.
W$out <- file.path(OUT, "rformat"); W$manifest <- character(); W$facts <- character()
dir.create(W$out, showWarnings = FALSE)
unlink(list.files(W$out, pattern = "[.](f8|i4|txt)$", full.names = TRUE))
set.seed(20240601)
rx <- function(n) {         # mixed magnitudes, signs, exact zeros, ties
    x <- rnorm(n) * 10^runif(n, -9, 9)
    x[sample(n, n %/% 20)] <- 0
    t <- sample(n, n %/% 10)
    x[t] <- round(x[t], sample(0:4, length(t), TRUE)) + c(0.5, 0.05, 0.005)[sample(3, length(t), TRUE)]
    x
}
x <- c(0.15, 2.675, 1.005, 0.125, -0.125, 2.5, 3.5, -2.5, 1e-300, 123456.789, rx(3000))
d <- c(1L, 2L, 2L, 2L, 2L, 0L, 0L, 0L, 3L, 1L, sample(0:7, 3000, TRUE))
put("round_x", x); put("round_digits", d, type = "i4")
put("round_value", mapply(round, x, d))
nf <- 1500L
len <- sample(1:5, nf, TRUE); fx <- rx(sum(len))
fd <- sample(1:8, nf, TRUE); fn <- sample(c(0L, 0L, 0L, 1L, 2L, 3L), nf, TRUE)
put("format_x", fx); put("format_len", len, type = "i4")
put("format_digits", fd, type = "i4"); put("format_nsmall", fn, type = "i4")
ends <- cumsum(len)
txt <- vapply(seq_len(nf), function(i) {
    v <- fx[(ends[i] - len[i] + 1):ends[i]]
    paste(format(v, digits = fd[i], nsmall = fn[i]), collapse = "\t")
}, "")
writeLines(txt, file.path(W$out, "format.txt"))
zx <- matrix(rx(5 * 300), 5); zd <- sample(3:7, 300, TRUE)
put("zapsmall_x", zx, dim(zx)); put("zapsmall_digits", zd, type = "i4")
put("zapsmall_value", vapply(1:300, function(i) zapsmall(zx[, i], zd[i]), numeric(5)), dim(zx))
qn <- sample(1:40, 200, TRUE); qx <- rnorm(sum(qn))
put("quantile_x", qx); put("quantile_len", qn, type = "i4")
qe <- cumsum(qn)
put("quantile_value", vapply(1:200, function(i)
    unname(quantile(qx[(qe[i] - qn[i] + 1):qe[i]])), numeric(5)), c(5, 200))
ab <- c("(Intercept)", "recipeB", "recipeC", "Days", "temp", "temp:recipeB", "poly(x, 2)1",
        "log(Days + 1)", "I(x^2)", "a b c", " lead trail ", "Subject", "VeryLongVariableName",
        "x1", "x2", "x10", "x_1.2", "AbCdEfGh", "aeiouAEIOU", "Reaction")
for (ml in c(1L, 3L, 4L, 6L, 8L, 11L))
    fact(paste0("abbreviate_", ml), abbreviate(ab, minlength = ml))
fact("abbreviate_input", ab)
writeLines(c("# R formatting primitives on random input; tools/gen_fixture_inference.R", W$manifest),
           file.path(W$out, "manifest.txt"))
writeLines(W$facts, file.path(W$out, "facts.txt"))
cat("wrote rformat\n")
