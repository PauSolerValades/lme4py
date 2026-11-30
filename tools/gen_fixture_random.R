# Track J: R fixtures for random-effects breadth (WP-RE), one dir per case:
# tests/fixtures/random/<case>/ (format DESIGN D8; text facts in facts.txt,
# list items TAB-separated) and new input data tests/data/<dataset>.csv.
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_random.R
#
# Per case (ML fits, REML = FALSE, as tools/gen_fixture_shapes.R):
#  1. data: the formula's columns, written with write.csv (existing CSVs are only
#     checked), read back with explicit colClasses; must round-trip exactly.
#  2. (full cases) lFormula arrays, every devfun call of a genuine lmer() traced
#     with base::trace() exactly as tools/gen_fixture_shapes.R (helpers copied),
#     the fit; the traced fit is identical() to an untraced one and to a fit on
#     the CSV read-back.
#  3. accessors of that genuine fit: ranef(condVar = FALSE), VarCorr,
#     as.data.frame(VarCorr) (both orders), fitted, residuals.
# Accessor-only cases ("acc_<shape>") reuse the formula/data of
# tests/fixtures/shapes/<shape> (lFormula and trace are there already).
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)
stopifnot(packageVersion("lme4") == "2.1.0", packageVersion("nloptr") == "2.2.1",
          packageVersion("reformulas") == "0.4.4")
OUT <- "tests/fixtures/random"
DATA <- "tests/data"

ss <- sleepstudy
## sleepstudy + a character factor and a second covariate (exact in a CSV)
ss_x <- transform(sleepstudy, Half = ifelse(Days < 5, "a", "b"), x2 = (Days - 4.5)^2 / 10,
                  Phase = paste0("p", Days %/% 3), fDays = paste0("d", Days))
asInt <- function(f) { stopifnot(identical(levels(f), as.character(seq_along(levels(f)))))
                       as.integer(as.character(f)) }
CASES <- list(
    ## accessors of the tests/fixtures/shapes fits (one per shape)
    list(case = "acc_intercept",  data = "sleepstudy", form = Reaction ~ Days + (1|Subject), full = FALSE),
    list(case = "acc_dyestuff",   data = "Dyestuff",   form = Yield ~ 1 + (1|Batch), full = FALSE),
    list(case = "acc_penicillin", data = "Penicillin", form = diameter ~ 1 + (1|plate) + (1|sample), full = FALSE),
    list(case = "acc_pastes",     data = "Pastes",     form = strength ~ 1 + (1|batch/cask), full = FALSE),
    list(case = "acc_doublebar",  data = "sleepstudy", form = Reaction ~ Days + (Days||Subject), full = FALSE),
    list(case = "acc_cake",       data = "cake",       form = angle ~ recipe + temp + (1|replicate),
         conv = list(replicate = asInt), full = FALSE),
    ## item 1: several terms, mixed sizes; repeated factor names (make.names)
    list(case = "crossed_slope",  data = "sleepstudy", form = Reaction ~ Days + (Days|Subject) + (1|Days)),
    list(case = "repeated_names", data = "sleepstudy_x", ds = ss_x,
         form = Reaction ~ Days + (Days||Subject) + (1|Subject:Half)),
    ## item 2: no intercept, three columns, numeric transforms
    list(case = "zero_slope",     data = "sleepstudy", form = Reaction ~ Days + (0 + Days|Subject)),
    list(case = "three_cols",     data = "sleepstudy_x", ds = ss_x, form = Reaction ~ Days + (Days + x2|Subject)),
    list(case = "transform_log",  data = "sleepstudy", form = Reaction ~ Days + (log(Days+1)|Subject)),
    list(case = "transform_dbl",  data = "sleepstudy", form = Reaction ~ Days + (I(Days^2/10) + sqrt(Days)||Subject)),
    ## item 3: factors inside random terms
    list(case = "factor_slope",   data = "cake", form = angle ~ temp + (recipe|replicate),
         conv = list(replicate = asInt)),
    list(case = "factor_full",    data = "cake", form = angle ~ temp + (0 + recipe|replicate),
         conv = list(replicate = asInt)),
    list(case = "factor_double",  data = "cake", form = angle ~ temp + (recipe||replicate),
         conv = list(replicate = asInt)),
    list(case = "factor_numeric", data = "sleepstudy_x", ds = ss_x, form = Reaction ~ Days + (0 + Days + Half|Subject)),
    ## WP-RE item 5: dummy() in random terms
    list(case = "dummy_one",      data = "cake", form = angle ~ temp + (1|replicate) + (0 + dummy(recipe, "B")|replicate),
         conv = list(replicate = asInt)),
    list(case = "dummy_default",  data = "cake", form = angle ~ temp + (dummy(recipe)|replicate),
         conv = list(replicate = asInt)),
    list(case = "dummy_two",      data = "cake", form = angle ~ temp + (0 + dummy(recipe, c("C", "A"))|replicate),
         conv = list(replicate = asInt)),
    ## item 4: covariance structures (lme4 2.x specials)
    list(case = "diag_slope",     data = "sleepstudy", form = Reaction ~ Days + diag(Days|Subject)),
    list(case = "diag_hom",       data = "sleepstudy", form = Reaction ~ Days + diag(Days|Subject, hom = TRUE)),
    list(case = "cs_slope",       data = "sleepstudy", form = Reaction ~ Days + cs(Days|Subject)),
    list(case = "cs_factor",      data = "cake", form = angle ~ temp + cs(0 + recipe|replicate),
         conv = list(replicate = asInt)),
    list(case = "cs_hom",         data = "cake", form = angle ~ temp + cs(0 + recipe|replicate, hom = TRUE),
         conv = list(replicate = asInt)),
    list(case = "ar1_hom",        data = "sleepstudy_x", ds = ss_x, form = Reaction ~ Days + ar1(0 + Phase|Subject)),
    list(case = "ar1_het",        data = "sleepstudy_x", ds = ss_x, form = Reaction ~ Days + ar1(0 + Phase|Subject, hom = FALSE)),
    list(case = "mixed_structs",  data = "sleepstudy_x", ds = ss_x,
         form = Reaction ~ Days + (1|Subject:Half) + cs(Days|Subject) + diag(1|Phase)),
    ## par ends on a bound: restart_edge runs mkPar on a mixed us + diag model
    list(case = "edge_structured", data = "sleepstudy_x", ds = ss_x,
         form = Reaction ~ Days + diag(1|Half) + (Days|Subject))
)

## ---- tracing (copied from tools/gen_fixture_shapes.R) -----------------------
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

## ---- writers -------------------------------------------------------------------
mkPut <- function(out) {
    manifest <- character()
    put <- function(name, v, dtype = "f8", dims = length(v)) {
        f <- file.path(out, paste0(name, ".", dtype))
        if (dtype == "f8") { v <- as.double(v); writeBin(v, f, size = 8, endian = "little") }
        else               { v <- as.integer(v); writeBin(v, f, size = 4, endian = "little") }
        back <- readBin(f, if (dtype == "f8") "double" else "integer",
                        n = length(v), size = if (dtype == "f8") 8 else 4, endian = "little")
        stopifnot(identical(back, v), file.size(f) == length(v) * (if (dtype == "f8") 8 else 4))
        manifest <<- c(manifest, paste(name, dtype, paste(dims, collapse = " ")))
    }
    putcsc <- function(name, M) {
        stopifnot(is(M, "dgCMatrix"))
        put(paste0(name, ".x"), M@x, "f8"); put(paste0(name, ".i"), M@i, "i4")
        put(paste0(name, ".p"), M@p, "i4")
        manifest <<- c(manifest, paste(name, "csc", nrow(M), ncol(M)))
    }
    list(put = put, putcsc = putcsc, manifest = function() manifest)
}
## text facts: key<TAB>item<TAB>item...; NA written as the literal NA (no item is "NA")
tabs <- function(v) { v <- as.character(v); stopifnot(!grepl("[\t\n]", v[!is.na(v)]), !any(v %in% "NA"))
                      paste(ifelse(is.na(v), "NA", v), collapse = "\t") }
rclass <- function(v) if (is.factor(v)) "factor" else class(v)[1]

## ---- accessors of a fit --------------------------------------------------------------
accessors <- function(m, put) {
    txt <- character()
    fact <- function(key, v) txt <<- c(txt, paste0(key, "\t", tabs(v)))
    re <- ranef(m, condVar = FALSE)
    vc <- VarCorr(m)
    fi <- fitted(m); rs <- residuals(m)
    stopifnot(class(re) == "ranef.mer", class(vc) == "VarCorr.merMod", identical(names(fi), names(rs)))
    fact("ranef_names", names(re))
    for (i in seq_along(re)) {
        df <- re[[i]]
        stopifnot(is.data.frame(df), is.null(attr(df, "postVar")))
        put(paste0("ranef_", i), as.matrix(df), "f8", dim(df))
        fact(paste0("ranef_", i, "_rownames"), rownames(df))
        fact(paste0("ranef_", i, "_colnames"), colnames(df))
    }
    ## ranef(drop = TRUE): one-column frames become named vectors; whichel subsets
    rd <- ranef(m, condVar = FALSE, drop = TRUE)
    for (i in seq_along(rd)) {
        el <- rd[[i]]
        fact(paste0("ranefdrop_", i, "_kind"), if (is.data.frame(el)) "data.frame" else class(el))
        if (!is.data.frame(el)) {
            stopifnot(identical(unname(el), re[[i]][[1]]))
            fact(paste0("ranefdrop_", i, "_names"), names(el))
        }
    }
    wh <- rev(names(re))[1]
    fact("ranef_whichel_last", names(ranef(m, condVar = FALSE, whichel = wh)))
    fact("VarCorr_names", names(vc))
    fact("VarCorr_useSc", attr(vc, "useSc"))
    put("VarCorr_sc", attr(vc, "sc"))
    for (i in seq_along(vc)) {
        S <- vc[[i]]
        stopifnot(identical(dimnames(S), dimnames(attr(S, "correlation"))),
                  identical(rownames(S), colnames(S)), identical(names(attr(S, "stddev")), rownames(S)))
        put(paste0("VarCorr_", i, "_cov"), unclass(S)[, ], "f8", dim(S))
        put(paste0("VarCorr_", i, "_stddev"), attr(S, "stddev"))
        put(paste0("VarCorr_", i, "_correlation"), attr(S, "correlation"), "f8", dim(S))
        fact(paste0("VarCorr_", i, "_class"), class(S))
        fact(paste0("VarCorr_", i, "_dimnames"), rownames(S))
    }
    for (o in c("cov.last", "lower.tri")) {
        d <- as.data.frame(vc, order = o)
        stopifnot(identical(names(d), c("grp", "var1", "var2", "vcov", "sdcor")),
                  identical(rownames(d), as.character(seq_len(nrow(d)))))
        k <- paste0("vcdf_", sub(".", "_", o, fixed = TRUE))
        for (col in c("grp", "var1", "var2")) fact(paste0(k, "_", col), d[[col]])
        put(paste0(k, "_vcov"), d$vcov)
        put(paste0(k, "_sdcor"), d$sdcor)
    }
    put("fitted", fi); put("residuals", rs)
    fact("fitted_names", names(fi)); fact("residuals_names", names(rs))
    txt
}

## ---- one case ------------------------------------------------------------------------
run <- function(cs) {
    form <- cs$form; out <- file.path(OUT, cs$case); full <- !isFALSE(cs$full)
    ds <- cs$ds %||% get(cs$data, envir = asNamespace("lme4"))
    vars <- all.vars(form)
    ## 1. data file + round trip
    d <- ds[vars]
    for (nm in names(cs$conv)) d[[nm]] <- cs$conv[[nm]](d[[nm]])
    csv <- file.path(DATA, paste0(cs$data, ".csv"))
    if (is.null(cs$ds)) {                                  # an lme4 dataset: CSV exists
        stopifnot(file.exists(csv))
        if (cs$data == "sleepstudy") d <- ds
    } else { d <- ds; write.csv(d, csv, row.names = FALSE) }
    allc <- vapply(d, rclass, "")
    back <- read.csv(csv, colClasses = ifelse(allc == "factor", "character", allc))
    stopifnot(all(names(d) %in% names(back)))
    back <- back[names(d)]
    for (nm in names(d))
        stopifnot(identical(back[[nm]], if (is.factor(d[[nm]])) as.character(d[[nm]]) else d[[nm]]))
    ## 2. fits: untraced, on the read-back data, traced
    m0 <- lmer(form, ds, REML = FALSE)
    mb <- lmer(form, back, REML = FALSE)
    stopifnot(identical(unname(fixef(mb)), unname(fixef(m0))),
              identical(getME(mb, "theta"), getME(m0, "theta")), identical(mb@optinfo, m0@optinfo))
    dir.create(out, showWarnings = FALSE, recursive = TRUE)
    unlink(list.files(out, pattern = "[.](f8|i4|txt)$", full.names = TRUE))
    w <- mkPut(out); put <- w$put
    txt <- c(paste0("formula\t", deparse1(form, collapse = " ")), paste0("data\t", basename(csv)),
             paste0("col_class_", names(allc), "\t", allc))
    m <- m0
    if (full) {
        install_traces()
        tr$phase <- NA_integer_; tr$theta <- list(); tr$dev <- numeric(); tr$ph <- integer()
        m <- lmer(form, ds, REML = FALSE)
        for (f in TRACED) untrace(f, where = ns)
        stopifnot(identical(fixef(m), fixef(m0)), identical(getME(m, "theta"), getME(m0, "theta")),
                  identical(m@optinfo, m0@optinfo), !anyNA(tr$ph))
        th <- do.call(cbind, tr$theta)
        cat(cs$case, ": calls", length(tr$dev), "feval", m@optinfo$feval, "\n")
        lf <- lFormula(form, ds, REML = FALSE)
        lfb <- lFormula(form, back, REML = FALSE)
        rt <- lf$reTrms
        for (k in c("Zt", "Lambdat", "Lind", "theta", "par", "lower", "upper", "cnms", "nl"))
            stopifnot(identical(rt[[k]], lfb$reTrms[[k]]))
        stopifnot(identical(unname(lf$X), unname(lfb$X)), identical(colnames(lf$X), colnames(lfb$X)))
        put("X", lf$X, "f8", dim(lf$X))
        put("y", model.response(lf$fr))
        w$putcsc("Zt", rt$Zt)
        w$putcsc("Lambdat", rt$Lambdat)
        put("Lind", rt$Lind, "i4")
        put("theta0", rt$theta)
        put("par0", rt$par)
        put("lower", rt$lower)
        put("upper", rt$upper)
        put("trace_theta", th, "f8", dim(th))
        put("trace_deviance", tr$dev)
        put("trace_phase", tr$ph, "i4")
        oi <- m@optinfo
        put("optinfo_feval", oi$feval, "i4")
        put("optinfo_conv_opt", oi$conv$opt, "i4")
        put("optinfo_val", oi$val)
        if (!is.null(oi$derivs)) {
            put("optinfo_derivs_gradient", oi$derivs$gradient)
            put("optinfo_derivs_Hessian", oi$derivs$Hessian, "f8", dim(oi$derivs$Hessian))
        }
        put("fixef", fixef(m)); put("theta", getME(m, "theta"))
        put("sigma", sigma(m)); put("logLik", as.numeric(logLik(m))); put("deviance", deviance(m))
        txt <- c(txt,
            paste0("X_colnames\t", tabs(colnames(lf$X))),
            paste0("cnms_names\t", tabs(names(rt$cnms))),
            paste0("cnms_", seq_along(rt$cnms), "\t", vapply(rt$cnms, tabs, "")),
            paste0("term_names\t", tabs(names(rt$Ztlist))),
            paste0("flist\t", tabs(names(rt$flist))),
            paste0("flist_assign\t", tabs(attr(rt$flist, "assign"))),
            paste0("nl\t", tabs(rt$nl)),
            paste0("levels_", seq_along(rt$flist), "\t", vapply(rt$flist, function(f) tabs(levels(f)), "")),
            paste0("reCovs_class\t", tabs(vapply(rt$reCovs, function(r) class(r)[1], ""))),
            paste0("optinfo_message\t", oi$message),
            paste0("optinfo_conv_lme4\t", paste(names(unlist(oi$conv$lme4)), unlist(oi$conv$lme4),
                                               sep = "=", collapse = " | ")),
            paste0("optinfo_warnings_count\t", length(oi$warnings)))
    }
    txt <- c(txt, accessors(m, put))
    writeLines(c(
        paste0("# ", cs$case, ": ", deparse(form), " on ", cs$data,
               ", ML, lme4 2.1-0, reformulas 0.4.4, nloptr 2.2.1 (NLopt 2.11.0), R 4.5.3; tools/gen_fixture_random.R"),
        w$manifest()), file.path(out, "manifest.txt"))
    writeLines(txt, file.path(out, "facts.txt"))
}

for (cs in CASES) run(cs)

## Covariance.{us,diag,cs,ar1} methods on random par (lme4 2.0-6 R/covariance.R):
## per class/hom/nc: initial par, lower, upper, thetaIndex, Lambdat dp/i; per
## draw: par -> theta (getTheta), theta -> par (setTheta), getLambda after
## setTheta (what VarCorr uses), and mkPar/mkTheta. The last draws hit setTheta's
## fallback branch (l21 = l22 = 0: second sd 0).
L <- asNamespace("lme4")
out <- file.path(OUT, "covariance")
dir.create(out, showWarnings = FALSE, recursive = TRUE)
unlink(list.files(out, pattern = "[.](f8|i4|txt)$", full.names = TRUE))
w <- mkPut(out); txt <- character()
set.seed(3)
for (kind in c("us", "diag", "cs", "ar1")) for (hom in if (kind == "us") NA else c(FALSE, TRUE))
for (nc in 1:4) {
    key <- paste0(kind, if (!is.na(hom)) if (hom) "_hom" else "_het", "_nc", nc)
    obj <- if (is.na(hom)) new(paste0("Covariance.", kind), nc = nc)
           else new(paste0("Covariance.", kind), nc = nc, hom = hom)
    p0 <- obj@par; lo <- L$getLower(obj); up <- L$getUpper(obj)
    w$put(paste0(key, "_par0"), p0); w$put(paste0(key, "_lower"), lo); w$put(paste0(key, "_upper"), up)
    w$put(paste0(key, "_thetaIndex"), L$getThetaIndex(obj), "i4")
    w$put(paste0(key, "_dp"), L$`getLambdat.dp`(obj), "i4")
    w$put(paste0(key, "_i"), L$`getLambdat.i`(obj), "i4")
    nd <- 40L
    P <- matrix(0, length(p0), nd)
    for (k in seq_len(nd)) {
        p <- if (kind == "us") { q <- rnorm(length(p0)); q[is.finite(lo) & lo == 0] <- abs(q[is.finite(lo) & lo == 0]); q }
             else { q <- rlnorm(length(p0))       # sds; cs/ar1 nc > 1: last is rho in (lower, 1)
                    if (up[length(up)] == 1) q[length(q)] <- runif(1, lo[length(lo)], 1); q }
        if (k > nd - 3L && kind %in% c("cs", "ar1") && !isTRUE(hom) && nc > 2) {   # fallback branch
            p[2L] <- 0; p[length(p)] <- abs(p[length(p)]) }  # ar1: rho < 0 gives NaN^(1/k), an R error
        P[, k] <- p
    }
    TH <- sapply(seq_len(nd), function(k) L$getTheta(L$setPar(obj, P[, k])))
    TH <- matrix(TH, ncol = nd)
    PB <- matrix(sapply(seq_len(nd), function(k) L$setTheta(obj, TH[, k])@par), ncol = nd)
    LA <- matrix(sapply(seq_len(nd), function(k) c(L$getLambda(L$setTheta(obj, TH[, k])))), ncol = nd)
    mkPar <- L$mkMkPar(list(obj)); mkTheta <- L$mkMkTheta(list(obj))
    stopifnot(identical(matrix(sapply(seq_len(nd), function(k) mkTheta(P[, k])), ncol = nd), TH),
              identical(matrix(sapply(seq_len(nd), function(k) mkPar(TH[, k])), ncol = nd), PB))
    w$put(paste0(key, "_par"), P, "f8", dim(P))
    w$put(paste0(key, "_theta"), TH, "f8", dim(TH))
    w$put(paste0(key, "_parback"), PB, "f8", dim(PB))
    w$put(paste0(key, "_Lambda"), LA, "f8", dim(LA))
    txt <- c(txt, key)
}
writeLines(c("# Covariance methods on random par (set.seed(3)); keys: <kind>[_het|_hom]_nc<nc>; tools/gen_fixture_random.R",
             w$manifest()), file.path(out, "manifest.txt"))
writeLines(txt, file.path(out, "keys.txt"))

## R facts (no files): with a covariance structure lFormula skips check.nobs.vs.nRE
## (.anyStructured): 180 random effects for 180 observations pass with diag(), not with us
lf <- lFormula(Reaction ~ Days + diag(0 + fDays|Subject), ss_x)
stopifnot(nrow(lf$reTrms$Zt) == nrow(ss_x))
err <- tryCatch(lFormula(Reaction ~ Days + (0 + fDays|Subject), ss_x), error = conditionMessage)
stopifnot(startsWith(err, "number of observations (=180) <= number of random effects (=180) for term (0 + fDays | Subject)"))

## setTheta fallback (sigma[2] == 0), lme4 2.1-0 .rhoFallback: the closest pair of nonzero
## rows (ar1: signed k-th root, so rho < 0 over two lags works; 2.0-6 gave NaN^(1/2) and
## an error), and NA + a warning when no pair of nonzero sds exists (2.0-6: an error).
## Written to cov/fallback.txt: key<TAB>value (D8), values %.17g, NA as "NA".
fb <- character()
for (cs in list(list("ar1", 4L, c(1, 0, 1, 2, -0.5)), list("ar1", 4L, c(1, 0, 0, 2, -0.5)),
                list("ar1", 4L, c(0, 0, 0, 2, 0.3)), list("ar1", 3L, c(1, 0, 2, -0.7)),
                list("cs", 3L, c(0, 0, 1, 0.5)), list("cs", 4L, c(1, 0, 2, 0, -0.2)),
                list("cs", 4L, c(0, 0, 0, 0, 0.4)))) {
    o <- new(paste0("Covariance.", cs[[1]]), nc = cs[[2]], hom = FALSE)
    key <- paste0(cs[[1]], "_nc", cs[[2]], "_", paste(cs[[3]], collapse = "_"))
    th <- L$getTheta(L$setPar(o, cs[[3]]))
    ws <- character()
    pb <- withCallingHandlers(L$setTheta(o, th)@par,
                              warning = function(w) { ws <<- c(ws, conditionMessage(w))
                                                      invokeRestart("muffleWarning") })
    fmt <- function(v) paste(ifelse(is.na(v), "NA", sprintf("%.17g", v)), collapse = " ")
    fb <- c(fb, paste0(key, "_par\t", fmt(cs[[3]])), paste0(key, "_theta\t", fmt(th)),
            paste0(key, "_parback\t", fmt(pb)), paste0(key, "_warnings\t", paste(ws, collapse = "\\n")))
}
writeLines(c("# setTheta fallback (sigma[2] == 0), lme4 2.1-0; tools/gen_fixture_random.R", fb),
           file.path(out, "fallback.txt"))

## deparse() of calls in random terms (the column names R gives transforms)
ex <- c("log(x+1)", "I(x^2)", "exp(x/2)", "sqrt( x )", "I(x*2-1)", "I(-x)", "I(x - (1+x))",
        "I(1e5*x)", "I(123456*x)", "I(0.0001*x)", "I(x^-1)", "I(2^x)", "abs(x - 2.50)", "I(1L+x)",
        "I(.5+x)", "I(1e-15+x)", "I(100+x)", "I(1234567890123456+x)", "I(0.1+x)", "I(1/3+x)",
        "I(1e200*x)", "I(-2^x)", "I(+x)", "log10(x*-1)", "I(2.5e-7 + x)", "I(1234.5678*x)")
writeLines(paste0(ex, "\t", vapply(ex, function(e) deparse(str2lang(e)), "")),
           file.path(OUT, "deparse.txt"))

## tcrossprod(Li) as mkVarCorr computes it, for nc = 3, 4 (Track E checked nc = 2,
## tests/fixtures/sleepstudy_accessors/tcrossprod): 3000 random lower-triangular Li each.
out <- file.path(OUT, "tcrossprod")
dir.create(out, showWarnings = FALSE, recursive = TRUE)
unlink(list.files(out, pattern = "[.](f8|i4|txt)$", full.names = TRUE))
w <- mkPut(out)
set.seed(2)
for (nc in 3:4) {
    nt <- nc * (nc + 1) / 2
    th <- matrix(rnorm(nt * 3000), nt)
    tc <- apply(th, 2, function(t) { L <- matrix(0, nc, nc); L[lower.tri(L, diag = TRUE)] <- t
                                      c(tcrossprod(L)) })
    w$put(paste0("theta_nc", nc), th, "f8", dim(th))
    w$put(paste0("tcrossprod_nc", nc), tc, "f8", dim(tc))
}
writeLines(c("# column k: theta = Li[lower.tri(Li, diag = TRUE)], tcrossprod = c(tcrossprod(Li)); set.seed(2), rnorm; tools/gen_fixture_random.R",
             w$manifest()), file.path(out, "manifest.txt"))
cat("done\n")
