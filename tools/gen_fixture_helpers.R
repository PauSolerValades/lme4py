# Track Z2: user-facing helpers of lme4 2.0-6, from genuine R calls.
# Sections (one directory each under tests/fixtures/helpers/): vcconv, ...
# Format D8: manifest.txt + raw little-endian arrays; facts.txt = key<TAB>values
# (doubles %.17g; newlines escaped as \n).
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_helpers.R
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)
stopifnot(packageVersion("lme4") == "2.1.0", getOption("width") == 80L,
          getOption("digits") == 7L)
Sys.setenv(OPENBLAS_NUM_THREADS = "1")

OUT <- "tests/fixtures/helpers"
W <- new.env()

start <- function(section) {
    W$out <- file.path(OUT, section); W$manifest <- character(); W$facts <- character()
    dir.create(W$out, showWarnings = FALSE, recursive = TRUE)
    unlink(list.files(W$out, pattern = "[.](f8|i4|txt)$", full.names = TRUE))
}
finish <- function(section) {
    writeLines(c(paste0("# section ", section, "; lme4 2.1-0, R 4.5.3; tools/gen_fixture_helpers.R"),
                 W$manifest), file.path(W$out, "manifest.txt"))
    writeLines(W$facts, file.path(W$out, "facts.txt"))
    cat("wrote", section, ":", length(W$manifest), "arrays,", length(W$facts), "facts\n")
}
put <- function(name, v, dims = length(v), type = "f8") {
    f <- file.path(W$out, paste0(name, ".", type))
    v <- if (type == "f8") as.double(v) else as.integer(v)
    writeBin(v, f, size = if (type == "f8") 8 else 4, endian = "little")
    back <- readBin(f, if (type == "f8") "double" else "integer", n = length(v),
                    size = if (type == "f8") 8 else 4, endian = "little")
    stopifnot(identical(back, v, num.eq = FALSE))
    W$manifest <- c(W$manifest, paste(name, type, paste(dims, collapse = " ")))
}
fmt <- function(v) if (is.double(v)) sprintf("%.17g", v) else as.character(v)
fact <- function(key, v) {
    v <- gsub("\n", "\\\\n", fmt(v)); stopifnot(!grepl("\t", v), !grepl("\t", key))
    W$facts <- c(W$facts, paste(c(key, v), collapse = "\t"))
}
## conditions of evaluating expr: list(value, warnings, error)
catch <- function(expr) {
    warns <- character()
    val <- withCallingHandlers(
        tryCatch(expr, error = function(e) structure(conditionMessage(e), class = "rerror")),
        warning = function(w) { warns <<- c(warns, conditionMessage(w)); invokeRestart("muffleWarning") })
    list(value = val, warnings = warns,
         error = if (inherits(val, "rerror")) unclass(val) else NULL)
}

## ---- vcconv: mlist2vec, vec2mlist, vec2STlist, Cv/Sv/Vv conversions ------------------
vcconv <- function() {
    start("vcconv")
    set.seed(20251201)
    ## random relative factors, blocks of size nc; each case = one call
    conv <- function(tag, n, s) {
        cin <- unlist(lapply(n, function(k) { L <- matrix(0, k, k)
            L[lower.tri(L, diag = TRUE)] <- rnorm(k * (k + 1) / 2)
            diag(L) <- abs(diag(L)) + 0.05; L[lower.tri(L, diag = TRUE)] }))
        nn <- if (length(n) > 1) n else NULL
        r <- list(
            Vv = if (is.null(s)) Cv_to_Vv(cin, nn) else Cv_to_Vv(cin, nn, s = s),
            Sv = if (is.null(s)) Cv_to_Sv(cin, nn) else Cv_to_Sv(cin, nn, s = s))
        r$CvV <- if (is.null(s)) Vv_to_Cv(r$Vv, nn) else Vv_to_Cv(r$Vv, nn, s = s)
        r$CvS <- if (is.null(s)) Sv_to_Cv(r$Sv, nn) else Sv_to_Cv(r$Sv, nn, s = s)
        list(cin = cin, out = r)
    }
    specs <- c(lapply(rep(1:4, each = 60), function(k) list(n = k, s = NULL)),
               lapply(rep(1:4, each = 60), function(k) list(n = k, s = exp(rnorm(1)))),
               lapply(1:20, function(i) list(n = c(2L, 1L, 3L), s = if (i %% 2) NULL else 1.7)))
    res <- lapply(specs, function(sp) conv("", sp$n, sp$s))
    put("conv_n_len", sapply(specs, function(sp) length(sp$n)), type = "i4")
    put("conv_n", unlist(lapply(specs, `[[`, "n")), type = "i4")
    put("conv_s", sapply(specs, function(sp) if (is.null(sp$s)) NA_real_ else sp$s))
    put("conv_in", unlist(lapply(res, `[[`, "cin")))
    for (k in c("Vv", "Sv", "CvV", "CvS")) {
        put(paste0("conv_", k), unlist(lapply(res, function(r) unname(r$out[[k]]))))
        put(paste0("conv_", k, "_len"), sapply(res, function(r) length(r$out[[k]])), type = "i4")
        put(paste0("conv_", k, "_clen"), unlist(lapply(res, function(r) attr(r$out[[k]], "clen"))))
    }

    ## safe_chol branches through Vv_to_Cv: zero, 1x1, diagonal, PD, semidefinite (pivot), NA
    sc <- list(zero = c(0, 0, 0), diag = c(4, 0, 9), pd = c(4, 1, 3), psd = c(1, 1, 1),
               psd3 = c(1, 2, 3, 4, 6, 9), na = c(1, NA, 2), one = 2.25)
    fact("safechol_cases", names(sc))
    for (k in names(sc)) {
        r <- Vv_to_Cv(sc[[k]])
        put(paste0("safechol_", k), unname(r)); fact(paste0("safechol_", k, "_clen"), attr(r, "clen"))
    }

    ## mlist2vec: lower, upper, symmetric, general, atomic single matrix, integer
    ml <- list(lower = matrix(c(1, 2, 0, 3), 2), upper = matrix(c(1, 0, 2, 3), 2),
               sym = matrix(c(1, .5, .5, 2), 2), gen = matrix(c(1, 2, 3, 4), 2),
               mixed = list(matrix(c(1, 2, 0, 3), 2), matrix(5), matrix(c(1, 0, 0, 2, 3, 0, 4, 5, 6), 3)))
    fact("mlist2vec_cases", names(ml))
    for (k in names(ml)) {
        r <- mlist2vec(ml[[k]])
        put(paste0("mlist2vec_", k), unname(r)); fact(paste0("mlist2vec_", k, "_clen"), attr(r, "clen"))
    }

    ## vec2mlist / vec2STlist
    v <- c(1, 0.5, 2, 3, -1, 0.25, 0.75, 1.5, 4, 2)   # n = c(2, 1, 3)
    for (symm in c(TRUE, FALSE)) {
        L <- vec2mlist(v, n = c(2, 1, 3), symm = symm)
        fact(paste0("vec2mlist_", symm, "_names"), names(L))
        put(paste0("vec2mlist_", symm), unlist(L))
    }
    L1 <- vec2mlist(c(1, 0.5, 2)); fact("vec2mlist_noN_names", names(L1)); put("vec2mlist_noN", unlist(L1))
    vc <- c(1, 0.5, 2, 3, -1, 0.25, 0.75, 1.5, 4, 2)
    ST <- vec2STlist(vc, n = c(2, 1, 3)); fact("vec2STlist_names", names(ST)); put("vec2STlist", unlist(ST))
    ## R's misuse behaviour (warnings, no error)
    for (k in list(list("vec2mlist_bad", quote(vec2mlist(1:2))),
                   list("cv2sv_bad", quote(Cv_to_Sv(c(1, 2, 3), n = 3))))) {
        r <- catch(eval(k[[2]]))
        fact(paste0(k[[1]], "_warnings"), r$warnings)
        fact(paste0(k[[1]], "_error"), if (is.null(r$error)) "" else r$error)
    }
    finish("vcconv")
}

## ---- formulas: findbars, nobars, subbars, expandDoubleVerts, reOnly (lme4 exports) ----
## lme4's findbars/nobars/subbars/expandDoubleVerts/isNested warn once per session that
## they moved to reformulas (not ported, DESIGN Z2-2): warnings are muffled here.
FORMULAS <- c(
    "Reaction ~ Days + (Days | Subject)", "y ~ x + (1 | g) + (0 + x | h)", "y ~ (x || g)",
    "y ~ x + (x + z || g) + (1 | h)", "y ~ 1 + (1 | a/b)", "y ~ (1 | a:b)", "y ~ (1 | a * b)",
    "y ~ (1 | a/b/c)", "y ~ (x || a/b)", "y ~ x + diag(x | g)", "y ~ diag(x || g)",
    "y ~ x + cs(1 | g) + ar1(0 + f | g, hom = TRUE) + diag(x | a/b)", "y ~ x", "~(1 | g)",
    "y ~ (1 | g)", "~x + (1 | g)", "y ~ x * z + (x | g) + offset(w)",
    "log(y) ~ poly(x, 2) + (1 | g)", "log(y) ~ (1 | g)", "y ~ (x + I(x^2) | g) + (1 | g:h)",
    "cbind(incidence, size - incidence) ~ period + (1 | herd)",
    "x + (1 | g)", "(1 | g)", "(x | g) + (1 | h)", "x",
    "y ~ a + b + c + d + e + f + g + h + i + j + k + l + m + n + o + p + (1 | grp1) + (1 | grp2)")
formulas <- function() {
    start("formulas")
    fact("formulas", FORMULAS)
    dep <- function(x) if (is.null(x)) "NULL" else deparse1(x)
    for (k in seq_along(FORMULAS)) {
        f <- str2lang(FORMULAS[k])
        if (is.call(f) && identical(f[[1]], quote(`~`))) f <- eval(f)
        one <- function(key, expr) {
            r <- suppressWarnings(catch(expr))
            if (!is.null(r$error)) fact(paste0(key, "_error"), r$error)
            else if (is.list(r$value)) fact(key, vapply(r$value, dep, ""))
            else fact(key, dep(r$value))
            if (!is.null(r$value) && !is.list(r$value) && is.null(r$error) && is.language(r$value))
                fact(paste0(key, "_lines"), deparse(r$value))
        }
        one(paste0(k, "_findbars"), findbars(f))
        one(paste0(k, "_nobars"), nobars(f))
        one(paste0(k, "_subbars"), subbars(f))
        one(paste0(k, "_expandDoubleVerts"), expandDoubleVerts(f))
        if (inherits(f, "formula")) {
            one(paste0(k, "_reOnly"), reOnly(f))
            one(paste0(k, "_reOnly_response"), reOnly(f, response = TRUE))
        }
    }
    finish("formulas")
}

## ---- datasets: columns with R's classes (facts: column<TAB>class; factor levels) ------
dump_data <- function(d) {
    fact("columns", names(d))
    for (nm in names(d)) {
        v <- d[[nm]]
        cls <- if (is.factor(v)) "factor" else if (is.character(v)) "character" else typeof(v)
        fact(paste0("class_", nm), c(cls, if (is.ordered(v)) "ordered"))
        if (is.factor(v)) {
            put(paste0("data_", nm), as.integer(v) - 1L, type = "i4")
            fact(paste0("levels_", nm), levels(v))
        } else if (is.character(v)) fact(paste0("data_", nm), v)
        else if (is.integer(v)) put(paste0("data_", nm), v, type = "i4")
        else put(paste0("data_", nm), v)
    }
}
DATASETS <- list(sleepstudy = sleepstudy, cbpp = cbpp, grouseticks = grouseticks,
                 Penicillin = Penicillin, Pastes = Pastes)
datasets <- function() {
    for (nm in names(DATASETS)) {
        start(file.path("data", nm)); dump_data(DATASETS[[nm]]); finish(file.path("data", nm))
    }
    set.seed(7)
    mixed <- data.frame(y = rnorm(12), x = rep(c(3, 1, 2), 4), g = rep(c("b", "a", "c"), each = 4),
                        h = factor(rep(c("u", "v"), 6), levels = c("v", "u")), k = rep(1:2, 6),
                        stringsAsFactors = FALSE)
    start(file.path("data", "mixed")); dump_data(mixed); finish(file.path("data", "mixed"))
    DATASETS$mixed <<- mixed
}

## ---- nested: isNested, factorize ----------------------------------------------------
nested <- function() {
    start("nested")
    cases <- list(c("Pastes", "sample", "batch"), c("Pastes", "cask", "batch"),
                  c("Pastes", "batch", "sample"), c("Penicillin", "plate", "sample"),
                  c("sleepstudy", "Days", "Subject"), c("sleepstudy", "Subject", "Days"),
                  c("cbpp", "herd", "period"), c("grouseticks", "INDEX", "BROOD"),
                  c("grouseticks", "BROOD", "LOCATION"), c("grouseticks", "BROOD", "YEAR"),
                  c("grouseticks", "LOCATION", "YEAR"), c("mixed", "g", "h"), c("mixed", "x", "g"))
    fact("isNested_cases", vapply(cases, paste, "", collapse = ":"))
    fact("isNested", vapply(cases, function(k)
        suppressWarnings(isNested(DATASETS[[k[1]]][[k[2]]], DATASETS[[k[1]]][[k[3]]])), NA))
    r <- suppressWarnings(catch(isNested(sleepstudy$Days, cbpp$herd)))
    fact("isNested_lengths_error", r$error)
    ## factorize(x, frloc, char.only): columns that changed class, their levels and codes
    fz <- list(list("sleepstudy", "~ Days + (1 | Subject)", FALSE),
               list("sleepstudy", "Reaction ~ Days + (Days | Subject)", TRUE),
               list("mixed", "y ~ x + (1 | g) + (1 | h) + (1 | k)", FALSE),
               list("mixed", "y ~ x + (1 | g) + (1 | h) + (1 | k)", TRUE),
               list("mixed", "y ~ log(x) + (1 | g:k)", FALSE),
               list("Pastes", "strength ~ (1 | batch/cask) + nothere", FALSE))
    fact("factorize_cases", vapply(fz, function(k) paste(k[[1]], k[[2]], k[[3]], sep = "|"), ""))
    for (i in seq_along(fz)) {
        k <- fz[[i]]; d <- DATASETS[[k[[1]]]]
        out <- lme4:::factorize(as.formula(k[[2]]), d, char.only = k[[3]])
        fact(paste0("factorize_", i, "_names"), names(out))
        for (nm in names(out)) {
            v <- out[[nm]]
            fact(paste0("factorize_", i, "_class_", nm), class(v)[1])
            if (is.factor(v)) {
                fact(paste0("factorize_", i, "_levels_", nm), levels(v))
                put(paste0("factorize_", i, "_codes_", nm), as.integer(v) - 1L, type = "i4")
            }
        }
    }
    finish("nested")
}

## ---- models: getData, fortify.merMod, as.data.frame(VarCorr), rstandard, mkVarCorr,
##      getL, getReCovs, anyStructured, glFormula ------------------------------------
MODELS <- list(
    ss = quote(lmer(Reaction ~ Days + (Days | Subject), sleepstudy)),
    ss_ml_diag = quote(lmer(Reaction ~ Days + diag(Days | Subject), sleepstudy, REML = FALSE)),
    pen = quote(lmer(diameter ~ 1 + (1 | plate) + (1 | sample), Penicillin)),
    pas = quote(lmer(strength ~ 1 + (1 | batch/cask), Pastes)),
    cbpp = quote(glmer(cbind(incidence, size - incidence) ~ period + (1 | herd), cbpp, binomial)),
    gt = quote(glmer(TICKS ~ YEAR + (1 | BROOD), grouseticks, poisson)))
models <- function() {
    for (nm in names(MODELS)) {
        start(file.path("models", nm))
        expr <- MODELS[[nm]]
        fact("call", deparse(expr))
        m <- suppressWarnings(eval(expr))
        put("theta", getME(m, "theta")); put("fixef", fixef(m)); put("sigma", sigma(m))
        fact("getData_identical", identical(getData(m), eval(expr$data %||% expr[[3]])))
        fo <- fortify.merMod(m)
        fact("fortify_names", names(fo)); fact("fortify_class", class(fo))
        for (k in c(".fitted", ".resid", ".scresid")) put(paste0("fortify", k), fo[[k]])
        for (ord in c("cov.last", "lower.tri")) {
            vd <- as.data.frame(VarCorr(m), order = ord)
            for (k in c("grp", "var1", "var2"))
                fact(paste0("vcdf_", ord, "_", k), ifelse(is.na(vd[[k]]), "<NA>", vd[[k]]))
            put(paste0("vcdf_", ord, "_vcov"), vd$vcov); put(paste0("vcdf_", ord, "_sdcor"), vd$sdcor)
        }
        for (ty in c("pearson", "deviance")) {
            r <- catch(rstandard(m, type = ty))
            fact(paste0("rstandard_", ty, "_warnings"), r$warnings)
            if (is.null(r$error)) put(paste0("rstandard_", ty), r$value)
            else fact(paste0("rstandard_", ty, "_error"), r$error)
        }
        r <- catch(rstandard(m))
        if (is.null(r$error)) put("rstandard_default", r$value) else fact("rstandard_default_error", r$error)
        if (isGLMM(m)) {
            r <- catch(rstudent(m)); put("rstudent", r$value); fact("rstudent_warnings", r$warnings)
        }
        ## mkVarCorr from the fit's pieces (us terms only: reCovs = NULL)
        rc <- lme4:::getReCovs(m)
        fact("reCovs_class", vapply(rc, function(x) class(x)[1], ""))
        fact("reCovs_nc", vapply(rc, function(x) x@nc, 0L))
        put("reCovs_par", unlist(lapply(rc, getPar)))
        fact("reCovs_hom", vapply(rc, function(x) if (.hasSlot(x, "hom")) x@hom else NA, NA))
        fact("anyStructured", anyStructured(m))
        if (!anyStructured(m)) {
            vc <- mkVarCorr(sigma(m), cnms = m@cnms, theta = m@theta,
                            nms = names(m@flist)[attr(m@flist, "assign")])
            fact("mkVarCorr_names", names(vc)); put("mkVarCorr_sc", attr(vc, "sc"))
            for (g in seq_along(vc)) {
                put(paste0("mkVarCorr_", g, "_cov"), unclass(vc[[g]])[, ])
                put(paste0("mkVarCorr_", g, "_stddev"), attr(vc[[g]], "stddev"))
                put(paste0("mkVarCorr_", g, "_correlation"), attr(vc[[g]], "correlation"))
            }
            vc2 <- mkVarCorr(2.5, cnms = m@cnms, theta = m@theta, relReCovs = FALSE)
            put("mkVarCorr_unrel_1_cov", unclass(vc2[[1]])[, ])
        }
        r <- catch(mkVarCorr(1, cnms = m@cnms, nc = lengths(m@cnms) + 1L, theta = m@theta))
        fact("mkVarCorr_nc_error", r$error)
        r <- catch(getL(m))
        fact("getL_warnings", r$warnings)
        put("getL_x", r$value@x); put("getL_perm", r$value@perm, type = "i4")
        finish(file.path("models", nm))
    }
}

## ---- glFormula ------------------------------------------------------------------------
GLF <- list(
    cbpp = quote(glFormula(cbind(incidence, size - incidence) ~ period + (1 | herd), cbpp, binomial)),
    gt = quote(glFormula(TICKS ~ YEAR + (1 | BROOD) + (1 | LOCATION), grouseticks, "poisson")),
    gt_gauss = quote(glFormula(TICKS ~ YEAR + (1 | BROOD), grouseticks)))
glformula <- function() {
    for (nm in names(GLF)) {
        start(file.path("glFormula", nm))
        expr <- GLF[[nm]]
        fact("call", deparse(expr))
        lf <- eval(expr)
        fact("names", names(lf))
        if (!is.null(lf$family)) fact("family", c(lf$family$family, lf$family$link))
        if (!is.null(lf$REML)) fact("REML", lf$REML)
        put("X", lf$X, dim(lf$X)); fact("X_colnames", colnames(lf$X))
        y <- model.response(lf$fr); put("y", y, if (is.matrix(y)) dim(y) else length(y))
        Zt <- lf$reTrms$Zt
        put("Zt.x", Zt@x); put("Zt.i", Zt@i, type = "i4"); put("Zt.p", Zt@p, type = "i4")
        W$manifest <- c(W$manifest, paste("Zt", "csc", nrow(Zt), ncol(Zt)))
        put("theta", lf$reTrms$theta); put("lower", lf$reTrms$lower)
        put("Lind", lf$reTrms$Lind, type = "i4")
        fact("cnms_names", names(lf$reTrms$cnms))
        fact("flist_names", names(lf$reTrms$flist))
        fact("formula", deparse(lf$formula))
        finish(file.path("glFormula", nm))
    }
    start("glFormula/errors")
    r <- catch(glFormula(TICKS ~ YEAR + (1 | BROOD), grouseticks, quasipoisson))
    fact("quasi_error", r$error)
    finish("glFormula/errors")
}

## ---- lmList (+ coef, fixef, ranef, sigma, print, summary, confint) ------------------
set.seed(11)
ss_w <- sleepstudy; ss_w$w <- runif(nrow(ss_w), 0.5, 2)
LMLIST <- list(
    ss = list(quote(lmList(Reaction ~ Days | Subject, sleepstudy)), "sleepstudy"),
    ss_w = list(quote(lmList(Reaction ~ Days | Subject, ss_w, weights = w)), "ss_w"),
    ss_off = list(quote(lmList(Reaction ~ Days + offset(2 * Days) | Subject, sleepstudy)), "sleepstudy"),
    pen = list(quote(lmList(diameter ~ 1 | plate, Penicillin)), "Penicillin"),
    pas = list(quote(lmList(strength ~ cask | batch, Pastes)), "Pastes"),
    gt_rank = list(quote(lmList(TICKS ~ cHEIGHT | LOCATION, grouseticks)), "grouseticks"),
    gt_fail = list(quote(lmList(TICKS ~ YEAR | LOCATION, grouseticks)), "grouseticks"),
    cbpp_glm = list(quote(lmList(cbind(incidence, size - incidence) ~ period | herd, cbpp,
                                 family = binomial)), "cbpp"),
    gt_glm = list(quote(lmList(TICKS ~ cHEIGHT | YEAR, grouseticks, family = poisson)), "grouseticks"),
    ss_subset = list(quote(lmList(Reaction ~ Days | Subject, sleepstudy, subset = Days > 2)),
                     "sleepstudy"))
putarr <- function(name, a) {
    put(name, as.vector(a), dim(a))
    dn <- dimnames(a)
    for (k in seq_along(dn)) fact(paste0(name, "_dimnames", k), dn[[k]])
}
lmlist <- function() {
    for (nm in names(LMLIST)) {
        start(file.path("lmList", nm))
        expr <- LMLIST[[nm]][[1]]
        fact("call", deparse(expr)); fact("dataset", LMLIST[[nm]][[2]])
        r <- catch(eval(expr)); x <- r$value
        fact("warnings", r$warnings); fact("warningMsg", attr(x, "warningMsg") %||% "")
        fact("names", names(x)); fact("null", vapply(x, is.null, NA))
        fact("origOrder", x@origOrder); fact("groups_levels", levels(x@groups))
        put("groups_codes", as.integer(x@groups) - 1L, type = "i4")
        fact("pool", x@pool); fact("groupsForm", deparse(attr(x, "groupsForm")))
        cf <- coef(x); fact("coef_class", class(cf))
        putarr("coef", as.matrix(cf))
        fe <- fixef(x); put("fixef", fe); fact("fixef_names", names(fe))
        re <- ranef(x); fact("ranef_class", class(re)); fact("ranef_row_names", attr(re, "row.names"))
        put("ranef", do.call(cbind, unclass(re)), c(nrow(cf), ncol(cf))); fact("ranef_names", names(re))
        put("sigma", sigma(x))
        writeLines(capture.output(print(x)), file.path(W$out, "print.txt"))
        sm <- catch(summary(x)); s <- sm$value
        fact("summary_warnings", sm$warnings)
        fact("summary_names", names(s))
        putarr("summary_coefficients", s$coefficients)
        if (!is.null(s$cov.unscaled)) putarr("summary_cov_unscaled", s$cov.unscaled)
        if (is.numeric(s$sigma)) put("summary_sigma", s$sigma)
        if (is.numeric(s$r.squared)) put("summary_r_squared", s$r.squared)
        if (!is.null(s$adj.r.squared)) put("summary_adj_r_squared", unlist(s$adj.r.squared))
        if (is.matrix(s$df)) putarr("summary_df", s$df)
        if (is.matrix(s$fstatistic)) putarr("summary_fstatistic", s$fstatistic)
        if (!is.null(s$RSE)) { put("summary_RSE", s$RSE); put("summary_df_residual", s$df.residual) }
        writeLines(capture.output(print(s)), file.path(W$out, "summary.txt"))
        if (!lme4:::isGLMlist(x)) {
            for (k in list(list("confint", quote(confint(x))),
                           list("confint_pool", quote(confint(x, pool = TRUE))),
                           list("confint_90", quote(confint(x, level = 0.9))))) {
                ci <- catch(eval(k[[2]])); fact(paste0(k[[1]], "_warnings"), ci$warnings)
                if (!is.null(ci$error)) { fact(paste0(k[[1]], "_error"), ci$error); next }
                putarr(k[[1]], as(ci$value, "array"))
                if (k[[1]] == "confint")
                    writeLines(capture.output(print(ci$value)), file.path(W$out, "confint.txt"))
            }
        }
        finish(file.path("lmList", nm))
    }
    start("data/ss_w"); dump_data(ss_w); finish("data/ss_w")
    start("lmList/errors")
    errs <- list(onesided = quote(lmList(~ Days | Subject, sleepstudy)),
                 nobar = quote(lmList(Reaction ~ Days, sleepstudy)),
                 nested = quote(lmList(strength ~ 1 | batch/cask, Pastes)))
    fact("cases", names(errs))
    for (k in names(errs)) fact(k, catch(eval(errs[[k]]))$error)
    finish("lmList/errors")
}

## ---- nmath pt / qt / dt (summary.lm p-values, confint.lm quantiles) ------------------
nmath_t <- function() {
    start("nmath_t")
    set.seed(5)
    df <- c(0.3, 0.5, 0.9, 1, 1.5, 2, 2.5, 3:40, 50, 75, 100, 144, 150, 200, 500, 1e3, 1e4, 1e6,
            runif(30, 0.2, 60))
    x <- c(0, 1e-8, 0.001, 0.1, 0.5, 1, 1.5, 2, 3, 5, 10, 30, 100, 1e3, 1e5, rexp(40, 0.3))
    x <- c(x, -x[-1])
    g <- expand.grid(x = x, df = df)
    put("pt_x", g$x); put("pt_df", g$df)
    put("pt_lower", pt(g$x, g$df)); put("pt_upper", pt(g$x, g$df, lower.tail = FALSE))
    put("dt", dt(g$x, g$df))
    p <- c(0.005, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975, 0.995, 1e-6, 1 - 1e-6,
           runif(20))
    gq <- expand.grid(p = p, df = df)
    put("qt_p", gq$p); put("qt_df", gq$df); put("qt", qt(gq$p, gq$df))
    finish("nmath_t")
}

## ---- GQdk: sparse Gauss quadrature grids from lme4's internal GQN table ----------------
gqdk <- function() {
    start("GQdk")
    cases <- list(c(2, 2), c(2, 5), c(2, 25), c(3, 4), c(3, 10), c(4, 3), c(5, 2), c(6, 4), c(7, 2))
    fact("cases", vapply(cases, paste, "", collapse = ","))
    for (k in cases) {
        tag <- paste(k, collapse = "_")
        G <- lme4:::GQN[[k[1]]][[k[2]]]
        put(paste0("GQN_", tag), G, dim(G))
        r <- GQdk(k[1], k[2])
        put(paste0("GQdk_", tag), r, dim(r))
    }
    fact("GQN_lengths", lengths(lme4:::GQN))
    tf <- tempfile(); writeBin(as.double(unlist(lapply(lme4:::GQN, function(l)
        unlist(lapply(l, as.double))))), tf, size = 8, endian = "little")
    fact("GQN_md5", unname(tools::md5sum(tf))); unlink(tf)
    fact("GQN_2_1", lme4:::GQN[[2]][[1]])
    for (k in list(c("vec", "GQdk(2, 1)"), c("d21", "GQdk(21, 1)"), c("k26", "GQdk(2, 26)"),
                   c("d0", "GQdk(0, 1)")))
        fact(paste0("error_", k[1]), catch(eval(str2lang(k[2])))$error)
    finish("GQdk")
}

vcconv()
formulas()
datasets()
nested()
nmath_t()
gqdk()
models()
glformula()
lmlist()
cat("done\n")
