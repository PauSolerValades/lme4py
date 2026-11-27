# Track K: R fixtures for data handling (WP-DATA), one dir per case:
# tests/fixtures/data/<case>/ (format DESIGN D8; text facts in facts.txt, list
# items TAB-separated, the literal NA for R's NA) and the input data
# tests/data/<dataset>.csv (R's NA written as NA).
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_data.R
#
# Per case: lmer()/lFormula() called with the case's subset / weights /
# na.action / offset / control arguments as R *expressions* (built into the call,
# as a user types them), on the dataset and on its CSV read-back (identical fits).
#  1. lFormula arrays (X, y, Zt, Lambdat, Lind, theta0, lower), the model frame's
#     row names, na.action attribute, model.weights / model.offset;
#  2. every devfun call of a genuine lmer(), traced with base::trace() exactly as
#     tools/gen_fixture_random.R (helpers copied); the traced fit is identical()
#     to an untraced one;
#  3. the fit, devcomp, logLik(REML = TRUE/FALSE) (devCrit and its ldW), nobs,
#     weights(), and the accessors (ranef, VarCorr, fitted, residuals with names).
# Error cases record R's error message only.
suppressMessages(library(lme4))
stopifnot(packageVersion("lme4") == "2.0.6", packageVersion("nloptr") == "2.2.1",
          packageVersion("reformulas") == "0.4.4")
OUT <- "tests/fixtures/data"
DATA <- "tests/data"

## ---- data ------------------------------------------------------------------------
ss <- sleepstudy
ss$Subject <- as.character(ss$Subject)
ss$obs <- seq_len(nrow(ss))
ss$w <- 0.5 + (ss$obs %% 7) / 4            # exact in a CSV
ss$off <- (ss$obs %% 5) * 1.5
stopifnot(identical(unique(ss$Subject[11:20]), "309"))
ss_na <- ss
ss_na$Reaction[c(5, 50, 11:20)] <- NA      # rows 11:20 = all of Subject 309: level dropped
ss_na$Days[100] <- NA
ss_na$Subject[150] <- NA
ss_na$w[170] <- NA
ss_na$junk <- ifelse(ss$obs %% 2 == 1, NA, 1.0)   # NA but not a model variable
DATASETS <- list(sleepstudy_k = ss, sleepstudy_na = ss_na)

F1 <- Reaction ~ Days + (Days|Subject)
CASES <- list(
    ## item 1: missing values
    list(case = "na_omit",            data = "sleepstudy_na", form = F1, REML = FALSE),
    list(case = "na_exclude",         data = "sleepstudy_na", form = F1, REML = FALSE,
         args = alist(na.action = na.exclude)),
    list(case = "na_omit_intercept",  data = "sleepstudy_na", form = Reaction ~ Days + (1|Subject),
         REML = FALSE, args = alist(na.action = "na.omit")),
    ## item 2: subset (evaluated in data), offset argument
    list(case = "subset_expr",        data = "sleepstudy_k", form = F1, REML = FALSE,
         args = alist(subset = obs > 15)),
    list(case = "subset_na_exclude",  data = "sleepstudy_na", form = F1, REML = FALSE,
         args = alist(subset = obs > 15, na.action = na.exclude)),
    list(case = "subset_scale",       data = "sleepstudy_k", form = Reaction ~ scale(Days) + (1|Subject),
         REML = FALSE, args = alist(subset = obs > 15)),
    list(case = "offset_arg",         data = "sleepstudy_k", form = F1, REML = FALSE,
         args = alist(offset = off)),
    list(case = "offset_both",        data = "sleepstudy_k", form = Reaction ~ Days + offset(Days) + (Days|Subject),
         REML = TRUE, args = alist(offset = off)),
    ## item 3: prior weights
    list(case = "weights_ml",         data = "sleepstudy_k", form = F1, REML = FALSE,
         args = alist(weights = w)),
    list(case = "weights_reml",       data = "sleepstudy_k", form = F1, REML = TRUE,
         args = alist(weights = w)),
    list(case = "weights_intercept",  data = "sleepstudy_na", form = Reaction ~ Days + (1|Subject),
         REML = FALSE, args = alist(weights = w)),
    list(case = "weights_na_exclude", data = "sleepstudy_na", form = F1, REML = TRUE,
         args = alist(weights = w, na.action = na.exclude)),
    ## errors
    list(case = "na_fail",            data = "sleepstudy_na", form = F1, REML = FALSE,
         args = alist(na.action = na.fail), error = TRUE),
    list(case = "weights_negative",   data = "sleepstudy_k", form = F1, REML = FALSE,
         args = alist(weights = w - 1), error = TRUE)
)

## ---- tracing (copied from tools/gen_fixture_random.R) -----------------------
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

## ---- writers (copied from tools/gen_fixture_random.R) ------------------------------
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
tabs <- function(v) { v <- as.character(v); stopifnot(!grepl("[\t\n]", v[!is.na(v)]), !any(v %in% "NA"))
                      paste(ifelse(is.na(v), "NA", v), collapse = "\t") }
rclass <- function(v) if (is.factor(v)) "factor" else class(v)[1]

## ---- accessors of a fit (copied from tools/gen_fixture_random.R; fitted and
## residuals keep NA padding, so names are compared separately) -------------------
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
        put(paste0("ranef_", i), as.matrix(df), "f8", dim(df))
        fact(paste0("ranef_", i, "_rownames"), rownames(df))
        fact(paste0("ranef_", i, "_colnames"), colnames(df))
    }
    rd <- ranef(m, condVar = FALSE, drop = TRUE)
    for (i in seq_along(rd)) {
        el <- rd[[i]]
        fact(paste0("ranefdrop_", i, "_kind"), if (is.data.frame(el)) "data.frame" else class(el))
        if (!is.data.frame(el)) fact(paste0("ranefdrop_", i, "_names"), names(el))
    }
    fact("ranef_whichel_last", names(ranef(m, condVar = FALSE, whichel = rev(names(re))[1])))
    fact("VarCorr_names", names(vc))
    fact("VarCorr_useSc", attr(vc, "useSc"))
    put("VarCorr_sc", attr(vc, "sc"))
    for (i in seq_along(vc)) {
        S <- vc[[i]]
        put(paste0("VarCorr_", i, "_cov"), unclass(S)[, ], "f8", dim(S))
        put(paste0("VarCorr_", i, "_stddev"), attr(S, "stddev"))
        put(paste0("VarCorr_", i, "_correlation"), attr(S, "correlation"), "f8", dim(S))
        fact(paste0("VarCorr_", i, "_class"), class(S))
        fact(paste0("VarCorr_", i, "_dimnames"), rownames(S))
    }
    for (o in c("cov.last", "lower.tri")) {
        d <- as.data.frame(vc, order = o)
        k <- paste0("vcdf_", sub(".", "_", o, fixed = TRUE))
        for (col in c("grp", "var1", "var2")) fact(paste0(k, "_", col), d[[col]])
        put(paste0(k, "_vcov"), d$vcov)
        put(paste0(k, "_sdcor"), d$sdcor)
    }
    put("fitted", fi); put("residuals", rs)
    fact("fitted_names", names(fi)); fact("residuals_names", names(rs))
    txt
}

## the call a user would type: lmer(form, data = D, REML = ., <args>)
mkcall <- function(fun, cs, dname)
    as.call(c(list(as.name(fun), cs$form, data = as.name(dname), REML = cs$REML), cs$args))

## ---- one case ------------------------------------------------------------------------
run <- function(cs) {
    out <- file.path(OUT, cs$case)
    ds <- DATASETS[[cs$data]]
    csv <- file.path(DATA, paste0(cs$data, ".csv"))
    allc <- vapply(ds, rclass, "")
    write.csv(ds, csv, row.names = FALSE)
    back <- read.csv(csv, colClasses = allc)
    stopifnot(identical(back, ds))
    env <- list2env(list(D = ds, B = back))
    dir.create(out, showWarnings = FALSE, recursive = TRUE)
    unlink(list.files(out, pattern = "[.](f8|i4|txt)$", full.names = TRUE))
    w <- mkPut(out); put <- w$put
    argtxt <- vapply(cs$args, function(a) paste(deparse(a), collapse = " "), "")
    txt <- c(paste0("formula\t", deparse1(cs$form, collapse = " ")), paste0("data\t", basename(csv)),
             paste0("REML\t", cs$REML),
             paste0("col_class_", names(allc), "\t", allc),
             if (length(argtxt)) paste0("arg_", names(argtxt), "\t", argtxt))
    if (isTRUE(cs$error)) {
        err <- tryCatch({ eval(mkcall("lmer", cs, "D"), env); NULL }, error = conditionMessage)
        stopifnot(is.character(err))
        txt <- c(txt, paste0("error\t", gsub("\n", "\\\\n", err)))
        cat(cs$case, ": error", err, "\n")
    } else {
        m0 <- eval(mkcall("lmer", cs, "D"), env)
        mb <- eval(mkcall("lmer", cs, "B"), env)
        stopifnot(identical(fixef(mb), fixef(m0)), identical(getME(mb, "theta"), getME(m0, "theta")),
                  identical(mb@optinfo, m0@optinfo))
        install_traces()
        tr$phase <- NA_integer_; tr$theta <- list(); tr$dev <- numeric(); tr$ph <- integer()
        m <- eval(mkcall("lmer", cs, "D"), env)
        for (f in TRACED) untrace(f, where = ns)
        stopifnot(identical(fixef(m), fixef(m0)), identical(getME(m, "theta"), getME(m0, "theta")),
                  identical(m@optinfo, m0@optinfo), !anyNA(tr$ph))
        th <- do.call(cbind, tr$theta)
        cat(cs$case, ": calls", length(tr$dev), "feval", m@optinfo$feval, "nobs", nobs(m), "\n")
        lf <- eval(mkcall("lFormula", cs, "D"), env)
        rt <- lf$reTrms
        put("X", lf$X, "f8", dim(lf$X))
        put("y", model.response(lf$fr))
        w$putcsc("Zt", rt$Zt)
        w$putcsc("Lambdat", rt$Lambdat)
        put("Lind", rt$Lind, "i4")
        put("theta0", rt$theta)
        put("lower", rt$lower)
        if (!is.null(mw <- model.weights(lf$fr))) put("model_weights", mw)
        if (!is.null(mo <- model.offset(lf$fr))) put("model_offset", mo)
        na <- attr(lf$fr, "na.action")
        stopifnot(identical(na, attr(m@frame, "na.action")), identical(rownames(lf$fr), rownames(m@frame)))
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
        put("sigma", sigma(m)); put("logLik", as.numeric(logLik(m)))
        put("logLik_ML", as.numeric(logLik(m, REML = FALSE)))
        put("logLik_REML", as.numeric(logLik(m, REML = TRUE)))
        put("devcomp_cmp", m@devcomp$cmp)
        put("devcomp_dims", m@devcomp$dims, "i4")
        put("weights_prior", weights(m))
        put("frame_y", model.response(m@frame))
        txt <- c(txt,
            paste0("X_colnames\t", tabs(colnames(lf$X))),
            paste0("levels_", seq_along(rt$flist), "\t", vapply(rt$flist, function(f) tabs(levels(f)), "")),
            paste0("frame_names\t", tabs(names(m@frame))),
            paste0("frame_rownames\t", tabs(rownames(m@frame))),
            paste0("nobs\t", nobs(m)),
            paste0("devcomp_cmp_names\t", tabs(names(m@devcomp$cmp))),
            paste0("devcomp_dims_names\t", tabs(names(m@devcomp$dims))),
            paste0("na_action_class\t", if (is.null(na)) "NULL" else class(na)),
            if (!is.null(na)) c(paste0("na_action\t", tabs(unclass(unname(na)))),
                                paste0("na_action_names\t", tabs(names(na)))),
            paste0("optinfo_message\t", oi$message),
            paste0("optinfo_conv_lme4\t", paste(names(unlist(oi$conv$lme4)), unlist(oi$conv$lme4),
                                               sep = "=", collapse = " | ")),
            paste0("optinfo_warnings_count\t", length(oi$warnings)))
        txt <- c(txt, accessors(m, put))
    }
    writeLines(c(
        paste0("# ", cs$case, ": ", deparse1(mkcall("lmer", cs, cs$data), collapse = " "),
               "; lme4 2.0-6, reformulas 0.4.4, nloptr 2.2.1 (NLopt 2.11.0), R 4.5.3; tools/gen_fixture_data.R"),
        w$manifest()), file.path(out, "manifest.txt"))
    writeLines(txt, file.path(out, "facts.txt"))
}

for (cs in CASES) run(cs)
cat("done\n")
