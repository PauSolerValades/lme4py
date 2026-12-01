# Track N2: what an nlmer user reads after a fit, from genuine R lme4 2.1-0 calls:
# summary object + printed text, print, accessors (ranef + condVar, VarCorr, fitted,
# residuals, predict without newdata, vcov incl. R's Hessian fallback warning, Wald
# confint, logLik/AIC/BIC/deviance/nobs/ngrps/df.residual, predicates, getME), anova
# between nlmer fits, the Z2 helpers, and R's errors for what 2.1-0 cannot do.
# The fits are N1's (tests/fixtures/nlmer/<case>, same calls; the Python test reads
# the data from there). Format D8: manifest.txt + raw little-endian arrays; facts.txt
# (key<TAB>values); *.txt = capture.output(print(.)) with R's default options;
# warnings.txt: <call key><TAB><warning message> for every warning, in order.
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_nlmer_post.R
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)
stopifnot(getOption("width") == 80L, getOption("digits") == 7L)

OUT <- "tests/fixtures/nlmer_post"
unlink(OUT, recursive = TRUE); dir.create(OUT, recursive = TRUE)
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
putmat <- function(name, M) { M <- as.matrix(M); put(name, M, dim(M)) }
putcsc <- function(name, M) {
    M <- as(as(M, "generalMatrix"), "CsparseMatrix")
    put(paste0(name, ".x"), M@x); put(paste0(name, ".i"), M@i, type = "i4")
    put(paste0(name, ".p"), M@p, type = "i4")
    W$manifest <- c(W$manifest, paste(name, "csc", nrow(M), ncol(M)))
}
esc <- function(s) gsub("\n", "\\\\n", s)
fmt <- function(v) if (is.double(v)) sprintf("%.17g", v) else esc(as.character(v))
fact <- function(key, v) {
    v <- fmt(v); stopifnot(!grepl("[\t\n]", v))
    W$facts <- c(W$facts, paste(c(key, v), collapse = "\t"))
}
## evaluate `expr`, recording each warning (muffled) under `key`; an error -> its message
rec <- function(key, expr) {
    withCallingHandlers(expr, warning = function(w) {
        W$warns <- c(W$warns, paste0(key, "\t", esc(conditionMessage(w))))
        invokeRestart("muffleWarning")
    })
}
err <- function(key, expr) {
    msg <- tryCatch({ rec(key, expr); NA_character_ }, error = function(e) conditionMessage(e))
    stopifnot(!is.na(msg))
    W$errs <- c(W$errs, paste0(key, "\t", esc(msg)))
}
open_case <- function(case) {
    W$out <- file.path(OUT, case); dir.create(W$out, recursive = TRUE)
    W$manifest <- character(); W$facts <- character(); W$warns <- character()
    W$errs <- character()
}
close_case <- function(header) {
    writeLines(c(paste0("# ", header, "; lme4 2.1-0, R 4.5.3; tools/gen_fixture_nlmer_post.R"),
                 W$manifest), file.path(W$out, "manifest.txt"))
    writeLines(W$facts, file.path(W$out, "facts.txt"))
    writeLines(W$warns, file.path(W$out, "warnings.txt"))
    if (length(W$errs)) writeLines(W$errs, file.path(W$out, "errors.txt"))
}
text <- function(file, x) writeLines(capture.output(print(x)), file.path(W$out, file))

GETME <- eval(formals(lme4:::getME.merMod)$name)

## the call a user types: formula as language, data/control as expressions (R's later
## evaluations of m@call, e.g. in predict(newdata=) or simulate(), depend on it)
ucall <- function(args) {
    f <- args[[1]]; attributes(f) <- NULL
    cl <- as.call(c(quote(nlmer), args)); cl[[2]] <- f; cl
}
run <- function(case, args) {
    m <- suppressWarnings(eval(ucall(args), globalenv()))
    open_case(case)
    fact("call", paste(deparse(args[[1]]), collapse = " "))
    put("fixef", fixef(m)); put("theta", getME(m, "theta")); put("sigma", sigma(m))
    fact("fixef_names", names(fixef(m)))

    ## summary object + printed text
    s <- rec("summary", summary(m))
    putmat("coefficients", s$coefficients)
    fact("coefficients_rownames", rownames(s$coefficients))
    fact("coefficients_colnames", colnames(s$coefficients))
    put("summary_sigma", s$sigma); put("summary_logLik", s$logLik)
    put("AICtab", s$AICtab); fact("AICtab_names", names(s$AICtab))
    put("summary_residuals", s$residuals)
    fact("summary_methTitle", s$methTitle); fact("summary_objClass", s$objClass)
    fact("summary_useScale", s$useScale); fact("summary_isLmer", s$isLmer)
    fact("summary_fitMsgs", s$fitMsgs); fact("summary_family", s$family)
    fact("summary_link", s$link); fact("summary_names", names(s))
    fact("summary_ngrps", s$ngrps)
    putmat("summary_vcov", s$vcov)
    putmat("summary_vcov_correlation", matrix(s$vcov@factors$correlation@x, nrow(s$vcov)))  # the @x slot (both triangles)
    rec("print_summary", text("summary.txt", s))
    rec("print", text("print.txt", m))

    ## vcov (R's default use.hessian: the Hessian when stage 2 ran)
    v <- rec("vcov", vcov(m))
    putmat("vcov", v); fact("vcov_dimnames", rownames(v))
    putmat("vcov_RX", rec("vcov_RX", vcov(m, use.hessian = FALSE)))
    fact("hessian_available", !is.null(m@optinfo$derivs$Hessian))

    ## counts / logLik / AIC / BIC / predicates
    fact("nobs", nobs(m)); fact("ngrps", ngrps(m)); fact("ngrps_names", names(ngrps(m)))
    fact("df_residual", df.residual(m))
    ll <- logLik(m)
    put("logLik", ll); fact("logLik_df", attr(ll, "df")); fact("logLik_nobs", attr(ll, "nobs"))
    fact("logLik_print", capture.output(print(ll)))
    put("AIC", AIC(m)); put("BIC", BIC(m)); put("deviance", deviance(m))
    put("extractAIC", extractAIC(m))
    fact("isGLMM", isGLMM(m)); fact("isLMM", isLMM(m)); fact("isNLMM", isNLMM(m))
    fact("isREML", isREML(m)); fact("methTitle", methTitle(m@devcomp$dims))
    fact("isSingular", isSingular(m))

    ## VarCorr
    vc <- VarCorr(m)
    fact("VarCorr_useSc", attr(vc, "useSc")); fact("VarCorr_sc", attr(vc, "sc"))
    fact("VarCorr_names", names(vc))
    for (k in seq_along(vc)) putmat(paste0("varcor_", k), unclass(vc[[k]])[, , drop = FALSE])
    text("VarCorr.txt", vc)
    dvc <- as.data.frame(vc)
    put("VarCorr_df_vcov", dvc$vcov); put("VarCorr_df_sdcor", dvc$sdcor)

    ## residual types, fitted, predict (no newdata)
    for (ty in c("deviance", "pearson", "response", "working"))
        put(paste0("resid_", ty), residuals(m, ty))
    put("resid_scaled", residuals(m, scaled = TRUE))
    put("fitted", fitted(m)); fact("fitted_names", names(fitted(m)))
    put("predict", predict(m)); fact("predict_names", names(predict(m)))
    put("predict_resp", predict(m, type = "response"))
    put("predict_nore", predict(m, re.form = NA))

    ## ranef + condVar
    r <- ranef(m, condVar = TRUE)
    fact("ranef_names", names(r))
    for (g in names(r)) {
        putmat(paste0("ranef_", g), r[[g]])
        fact(paste0("ranef_", g, "_rownames"), rownames(r[[g]]))
        fact(paste0("ranef_", g, "_colnames"), colnames(r[[g]]))
        pv <- attr(r[[g]], "postVar")
        if (is.list(pv)) for (k in seq_along(pv)) put(paste0("postVar_", g, "_", k), pv[[k]], dim(pv[[k]]))
        else put(paste0("postVar_", g), pv, dim(pv))
    }
    cf <- coef(m)
    for (g in names(cf)) putmat(paste0("coef_", g), cf[[g]])

    ## Wald confint (R's NA rows for the variance parameters)
    ci <- rec("confint", confint(m, method = "Wald"))
    putmat("confint", ci)
    fact("confint_rownames", rownames(ci)); fact("confint_colnames", colnames(ci))

    ## getME: every name R lists; numeric -> array, others -> class, error -> message
    for (nm in GETME) {
        v <- tryCatch(rec(paste0("getME_", nm), getME(m, nm)), error = function(e) e)
        key <- paste0("getME_", gsub(".", "_", nm, fixed = TRUE))
        if (inherits(v, "error")) { fact(paste0(key, "_error"), conditionMessage(v)); next }
        fact(paste0(key, "_class"), class(v)[1])
        if (nm %in% c("Ztlist", "Tlist", "ST")) {
            fact(paste0(key, "_names"), names(v))
            for (k in seq_along(v)) if (is(v[[k]], "sparseMatrix")) putcsc(paste0(key, "_", k), v[[k]])
                                    else putmat(paste0(key, "_", k), v[[k]])
        }
        else if (is(v, "sparseMatrix")) putcsc(key, v)
        else if (is(v, "denseMatrix")) putmat(key, v)
        else if (is.numeric(v) || is.logical(v)) {
            if (is.matrix(v) || is(v, "Matrix")) putmat(key, v) else put(key, v)
            if (!is.null(names(v))) fact(paste0(key, "_names"), names(v))
        }
    }

    ## Z2 helpers on an nlmer fit
    fo <- tryCatch(fortify.merMod(m), error = function(e) e)
    if (inherits(fo, "error")) fact("fortify_error", conditionMessage(fo))
    else for (k in c(".fitted", ".resid", ".scresid")) put(paste0("fortify", k), fo[[k]])
    err("rstandard", rstandard(m))
    fact("anyStructured", anyStructured(m))
    close_case(paste(deparse(args[[1]]), collapse = " "))
    cat("wrote", case, ":", length(W$manifest), "arrays,", length(W$facts), "facts\n")
    invisible(m)
}

O.start <- c(Asym = 200, xmid = 725, scal = 350)
Th.start <- c(lKe = -2.5, lKa = 0.5, lCl = -3)
fO1 <- circumference ~ SSlogis(age, Asym, xmid, scal) ~ Asym | Tree
O.na <- Orange; O.na$circumference[3] <- NA
logist <- deriv(~ Asym/(1 + exp(-(input - xmid)/scal)), c("Asym", "xmid", "scal"),
                function(input, Asym, xmid, scal) {})
m1 <- run("orange_Asym", list(circumference ~ SSlogis(age, Asym, xmid, scal) ~ (Asym | Tree),
                              quote(Orange), start = O.start))
m2 <- run("orange_Asym_xmid", list(circumference ~ SSlogis(age, Asym, xmid, scal) ~ Asym + xmid | Tree,
                                   quote(Orange), start = O.start))
m0 <- run("orange_nAGQ0", list(fO1, quote(Orange), start = O.start, nAGQ = 0L))
run("orange_na_subset", list(fO1, quote(O.na), start = O.start, subset = quote(age > 118)))
run("orange_deriv", list(circumference ~ logist(age, Asym, xmid, scal) ~ Asym | Tree,
                         quote(Orange), start = O.start))
run("theoph_nm2", list(conc ~ SSfol(Dose, Time, lKe, lKa, lCl) ~ (lKe + lKa + lCl | Subject),
                       quote(Theoph), start = Th.start, control = quote(nlmerControl(tolPwrss = 1e-8))))
run("theoph_nm3", list(conc ~ SSfol(Dose, Time, lKe, lKa, lCl) ~
                           (lKe | Subject) + (lKa | Subject) + (lCl | Subject),
                       quote(Theoph), start = Th.start))
run("puromycin_SSmicmen", list(rate ~ SSmicmen(conc, Vm, K) ~ Vm | state, quote(Puromycin),
                               start = c(Vm = 200, K = 0.05)))

## ---- anova between nlmer fits, and R's errors for what 2.1-0 cannot do -------------
open_case("anova")
a <- anova(m1, m2)
text("anova.txt", a)
putmat("anova", as.matrix(a)); fact("anova_rownames", rownames(a)); fact("anova_colnames", colnames(a))
fact("anova_heading", attr(a, "heading"))
a0 <- anova(m0, m1)                          # nAGQ = 0 vs nAGQ = 1: same npar
text("anova_nAGQ0.txt", a0); putmat("anova_nAGQ0", as.matrix(a0))
err("anova_single", anova(m1))
close_case("anova(m1, m2): orange_Asym, orange_Asym_xmid; anova(m0, m1): orange_nAGQ0")

## update(): a new nlmer() fit from the stored call with arguments replaced
open_case("update")
mu <- rec("update", update(m1, control = nlmerControl(tolPwrss = 1e-8)))
put("fixef", fixef(mu)); put("theta", getME(mu, "theta")); put("sigma", sigma(mu))
put("logLik", logLik(mu))
stopifnot(!identical(fixef(mu), fixef(m1)))
close_case("update(m1, control = nlmerControl(tolPwrss = 1e-8)), m1 = orange_Asym")

open_case("errors")
err("predict_newdata", predict(m1, newdata = Orange))
## works in R 2.1-0: the fixed part's model matrix of newdata times beta (an n x p matrix)
pn <- predict(m1, newdata = Orange[c(1, 9, 20), ], re.form = NA)
putmat("predict_newdata_nore", pn); fact("predict_newdata_nore_rownames", rownames(pn))
err("simulate", simulate(m1))
err("profile", profile(m1))
err("confint_profile", confint(m1))
err("confint_boot", confint(m1, method = "boot", nsim = 2))
err("bootMer", bootMer(m1, fixef, nsim = 2))
err("refit", refit(m1))
err("residuals_partial", residuals(m1, type = "partial"))
err("REMLcrit", REMLcrit(m1))
err("hatvalues", hatvalues(m1))
err("cooks_distance", cooks.distance(m1))
err("influence", influence(m1))
err("getME_ALL", getME(m1, "ALL"))
err("getME_devfun_call", getME(m1, "devfun")(c(1, 192, 728, 348)))
err("vcov_use_hessian_nAGQ0", vcov(m0, use.hessian = TRUE))
close_case("errors of post-fit functions on orange_Asym (m1) / orange_nAGQ0 (m0)")
cat("done\n")
