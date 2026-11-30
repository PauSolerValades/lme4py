# Track R: R fixtures for large models (genuine lmer() calls), one dir per case:
# tests/fixtures/large/<case>/ (format DESIGN D8; text facts in facts.txt) and the
# input data tests/data/<dataset>.csv.gz (gzip: R writes mtime 0, so re-running
# gives identical bytes).
# Run: OPENBLAS_NUM_THREADS=1 PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_large.R
#
# OpenBLAS threads: these factors are supernodal, so CHOLMOD calls BLAS/LAPACK
# (dsyrk, dgemm, dtrsm, dpotrf), and OpenBLAS's results depend on its thread count:
# R's own fits differ between 1, 4 and 128 threads (this machine's default) in L@x
# and, at 1 vs 128, in theta. The fixtures pin 1 thread (the same bits on any
# machine with this OpenBLAS kernel); tests/test_large.py pins it too.
#
# Per case (ML unless the case says REML = TRUE):
#  1. data: the formula's columns, write.csv to gzip, read back with explicit
#     colClasses and checked identical; factors as labels, their R levels (in R's
#     order) go to facts.txt (levels_<column>), R's column classes too.
#  2. a genuine lmer(), traced with base::trace() as tools/gen_fixture_shapes.R
#     (Track F, copied from Track C); identical() to an untraced fit and to a fit on
#     the read-back data.
#  3. kept small: no X/Zt arrays (they are rebuilt from the data); the CHOLMOD
#     factor's type/perm/colcount/super (+ SHA-256 of L@x and of the lFormula
#     arrays) are facts, compared bitwise; wall times of the untraced fit.
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)
stopifnot(packageVersion("lme4") == "2.1.0", packageVersion("nloptr") == "2.2.1",
          packageVersion("reformulas") == "0.4.4", packageVersion("Matrix") == "1.7.5")
stopifnot(Sys.getenv("OPENBLAS_NUM_THREADS") == "1")
OUT <- "tests/fixtures/large"
DATA <- "tests/data"

## crossed_metis: two crossed factors of 2000 levels, 40000 random pairs. CHOLMOD's
## AMD fill is poor (fl/lnz >= 500 and lnz/nnz(A) >= 5), so it also tries METIS and
## keeps it (R's L@type[1] == 3). y is integral (exact in CSV).
mkCrossed <- function() {
    set.seed(20240501)
    n <- 40000L; na <- 2000L; nb <- 2000L
    a <- sample(na, n, TRUE); b <- sample(nb, n, TRUE)
    ua <- rnorm(na, sd = 2); ub <- rnorm(nb, sd = 1)
    y <- round(10 + ua[a] + ub[b] + rnorm(n, sd = 3)) + 0   # + 0: no -0 (CSV loses its sign)
    data.frame(y = y, a = factor(a), b = factor(b))
}
IEVARS <- c("y", "service", "s", "d", "dept")    # one InstEval.csv.gz for both cases
CASES <- list(
    list(case = "insteval", data = "InstEval", vars = IEVARS,
         form = y ~ service + (1|s) + (1|d) + (1|dept:service)),
    list(case = "crossed_metis", data = "crossed2000",
         form = y ~ 1 + (1|a) + (1|b), mk = mkCrossed),
    ## lmer's default REML; vector-valued (2x2) random effects; R's CHOLMOD picks METIS
    list(case = "insteval_slope", data = "InstEval", REML = TRUE, vars = IEVARS,
         form = y ~ service + (1|s) + (service|d)))

rclass <- function(v) if (is.factor(v)) "factor" else class(v)[1]
getData <- function(cs) {
    ds <- if (is.null(cs$mk)) get(cs$data, envir = asNamespace("lme4")) else cs$mk()
    ds[if (is.null(cs$vars)) all.vars(cs$form) else cs$vars]
}

## ---- 1. data ---------------------------------------------------------------------
writeData <- function(cs) {
    d <- getData(cs)
    csv <- file.path(DATA, paste0(cs$data, ".csv.gz"))
    con <- gzfile(csv, "w"); write.csv(d, con, row.names = FALSE); close(con)
    cls <- vapply(d, rclass, "")
    back <- read.csv(gzfile(csv), colClasses = ifelse(cls == "factor", "character", cls))
    for (nm in names(d)) {
        stopifnot(identical(back[[nm]], if (is.factor(d[[nm]])) as.character(d[[nm]]) else d[[nm]],
                            num.eq = FALSE))      # bitwise (-0 != 0)
        if (is.factor(d[[nm]])) back[[nm]] <- factor(back[[nm]], levels = levels(d[[nm]]))
    }
    stopifnot(identical(back, d, num.eq = FALSE))
    list(d = d, csv = csv, cls = cls)
}

## ---- tracing (copied from tools/gen_fixture_shapes.R) ------------------------------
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

## ---- writers (as tools/gen_fixture_shapes.R) + md5 of large arrays --------------------
mkPut <- function(out) {
    manifest <- character()
    put <- function(name, v, dtype, dims = length(v)) {
        f <- file.path(out, paste0(name, ".", dtype))
        if (dtype == "f8") { v <- as.double(v); writeBin(v, f, size = 8, endian = "little") }
        else               { v <- as.integer(v); writeBin(v, f, size = 4, endian = "little") }
        back <- readBin(f, if (dtype == "f8") "double" else "integer",
                        n = length(v), size = if (dtype == "f8") 8 else 4, endian = "little")
        stopifnot(identical(back, v), file.size(f) == length(v) * (if (dtype == "f8") 8 else 4))
        manifest <<- c(manifest, paste(name, dtype, paste(dims, collapse = " ")))
    }
    list(put = put, manifest = function() manifest)
}
## md5 of the bytes put() would write (f8: double, i4: int32, little-endian);
## Python: hashlib.md5(np.asarray(v, "<f8" or "<i4").tobytes()).
md5 <- function(v, dtype) {
    f <- tempfile()
    if (dtype == "f8") writeBin(as.double(v), f, size = 8, endian = "little")
    else writeBin(as.integer(v), f, size = 4, endian = "little")
    on.exit(unlink(f))
    unname(tools::md5sum(f))
}
fmt <- function(v) if (is.numeric(v)) paste(sprintf("%.17g", v), collapse = " ") else paste(v, collapse = " ")

## ---- one case ---------------------------------------------------------------------
run <- function(cs) {
    form <- cs$form; out <- file.path(OUT, cs$case)
    REML <- isTRUE(cs$REML)
    w <- writeData(cs); d <- w$d
    back <- read.csv(gzfile(w$csv), colClasses = ifelse(w$cls == "factor", "character", w$cls))
    for (nm in names(d)) if (is.factor(d[[nm]])) back[[nm]] <- factor(back[[nm]], levels = levels(d[[nm]]))
    ## lFormula arrays (md5 only: rebuilt from the data by the Python test)
    lf <- lFormula(form, d, REML = REML); rt <- lf$reTrms
    ## untraced fit (timed), fit on read-back data, traced fit; RNG state untouched
    set.seed(1); seed0 <- .Random.seed
    tm <- system.time(m0 <- lmer(form, d, REML = REML))[["elapsed"]]
    stopifnot(identical(.Random.seed, seed0))      # no R RNG draw inside lmer (CHOLMOD/METIS)
    set.seed(2)
    mb <- lmer(form, back, REML = REML)
    stopifnot(identical(fixef(mb), fixef(m0)), identical(getME(mb, "theta"), getME(m0, "theta")),
              identical(mb@optinfo, m0@optinfo), identical(getME(mb, "L"), getME(m0, "L")))
    install_traces()
    tr$phase <- NA_integer_; tr$theta <- list(); tr$dev <- numeric(); tr$ph <- integer()
    tr$opts <- NULL
    m <- lmer(form, d, REML = REML)
    for (f in TRACED) untrace(f, where = ns)
    stopifnot(identical(fixef(m), fixef(m0)), identical(getME(m, "theta"), getME(m0, "theta")),
              identical(m@optinfo, m0@optinfo), identical(getME(m, "L"), getME(m0, "L")), !anyNA(tr$ph))
    th <- do.call(cbind, tr$theta)
    L <- getME(m, "L")
    cc <- as.numeric(L@colcount)
    cat(cs$case, ": n", nrow(d), "q", nrow(L), "type", L@type, "calls", length(tr$dev), "feval",
        m@optinfo$feval, "R lmer() wall time", tm, "s\n")

    dir.create(out, showWarnings = FALSE, recursive = TRUE)
    unlink(list.files(out, pattern = "[.](f8|i4|txt)$", full.names = TRUE))
    wr <- mkPut(out); put <- wr$put
    put("trace_theta", th, "f8", dim(th))
    put("trace_deviance", tr$dev, "f8")
    put("trace_phase", tr$ph, "i4")
    oi <- m@optinfo
    put("optinfo_feval", oi$feval, "i4")
    put("optinfo_conv_opt", oi$conv$opt, "i4")
    put("optinfo_val", oi$val, "f8")
    if (!is.null(oi$derivs)) {
        put("optinfo_derivs_gradient", oi$derivs$gradient, "f8")
        put("optinfo_derivs_Hessian", oi$derivs$Hessian, "f8", dim(oi$derivs$Hessian))
    }
    put("fixef", fixef(m), "f8")
    put("theta", getME(m, "theta"), "f8")
    put("sigma", sigma(m), "f8")
    put("logLik", as.numeric(logLik(m)), "f8")
    put("deviance", deviance(m, REML = FALSE), "f8")   # REML: m@devcomp$cmp[["dev"]]
    put("REMLcrit", REMLcrit(m), "f8")
    put("L_type", L@type, "i4")
    put("L_perm", L@perm, "i4")
    writeLines(c(
        paste0("# ", cs$case, ": ", deparse(form), " on ", cs$data,
               if (REML) ", REML" else ", ML", ", lme4 2.1-0, reformulas 0.4.4, Matrix 1.7-5, nloptr 2.2.1 (NLopt 2.11.0), R 4.5.3; tools/gen_fixture_large.R"),
        "# trace_*: every devfun call of a genuine lmer(); L_*: getME(m, \"L\") slots (0-based perm)",
        paste0("# trace_phase codes: ", paste(PHASES, names(PHASES), sep = "=", collapse = " ")),
        wr$manifest()), file.path(out, "manifest.txt"))
    Lslots <- if (L@type[3] == 1L) c("colcount", "super", "pi", "px", "s") else c("colcount", "p", "i", "nz", "nxt", "prv")
    txt <- c(
        paste0("formula\t", deparse(form)),
        paste0("data\t", basename(w$csv)),
        paste0("REML\t", REML),
        paste0("nrow\t", nrow(d)),
        paste0("col_class_", names(w$cls), "\t", w$cls),
        paste0("levels_", names(d)[w$cls == "factor"], "\t",
               vapply(d[w$cls == "factor"], function(f) paste(levels(f), collapse = " "), "")),
        paste0("X_colnames\t", paste(colnames(lf$X), collapse = " ")),
        paste0("cnms\t", paste(names(rt$cnms), vapply(rt$cnms, paste, "", collapse = ","),
                               sep = "=", collapse = " ")),
        paste0("nl\t", paste(rt$nl, collapse = " ")),
        paste0("md5_X\t", md5(lf$X, "f8")),
        paste0("md5_y\t", md5(model.response(lf$fr), "f8")),
        paste0("md5_Zt.", c("x", "i", "p"), "\t",
               c(md5(rt$Zt@x, "f8"), md5(rt$Zt@i, "i4"), md5(rt$Zt@p, "i4"))),
        paste0("Zt_dim\t", paste(dim(rt$Zt), collapse = " ")),
        paste0("md5_Lind\t", md5(rt$Lind, "i4")),
        paste0("md5_theta0\t", md5(rt$theta, "f8")),
        paste0("md5_lower\t", md5(rt$lower, "f8")),
        ## CHOLMOD: lnz = sum(colcount), fl = sum(colcount^2) (cholmod_rowcolcounts.c)
        paste0("L_lnz\t", sprintf("%.17g", sum(cc))),
        paste0("L_fl\t", sprintf("%.17g", sum(cc^2))),
        paste0("md5_L.x\t", md5(L@x, "f8")),
        paste0("md5_L.", Lslots, "\t", vapply(Lslots, function(s) md5(slot(L, s), "i4"), "")),
        paste0("optinfo_message\t", oi$message),
        paste0("optinfo_optimizer\t", oi$optimizer),
        paste0("optinfo_conv_lme4\t", paste(names(unlist(oi$conv$lme4)), unlist(oi$conv$lme4),
                                           sep = "=", collapse = " | ")),
        paste0("optinfo_conv_lme4_is_null\t", is.null(oi$conv$lme4)),
        paste0("optinfo_warnings_count\t", length(oi$warnings)))
    writeLines(txt, file.path(out, "facts.txt"))
}

## ---- the core's runtime errors (C API LME4_ERR_RUNTIME; DESIGN D6) ---------------------
## 1. lmer() with an exactly duplicated X column kept (check.rankX = "ignore"): the
##    C++ updateDecomp throws "Downdated VtV is not positive definite" when
##    mkLmerDevfun builds pp (merPredD$initializePtr, before any devfun call).
## 2. merPredD's constructor (merPredDCreate) with an LamtUt whose cancelling
##    entries were dropped (drop0; theta = (1, -1, 1) cancels them): updateLamtUt throws
##    "logic error in updateLamtUt" (pitfall 15).
runtimeErrors <- function() {
    out <- file.path(OUT, "runtime_error")
    d <- sleepstudy; d$Days2 <- d$Days
    form <- Reaction ~ Days + Days2 + (Days|Subject)
    ctrl <- lmerControl(check.rankX = "ignore")
    lmerErr <- function(REML) {
        stack <- NULL
        e <- tryCatch(withCallingHandlers(lmer(form, d, REML = REML, control = ctrl),
                          error = function(e) stack <<- vapply(sys.calls(), function(cl) deparse(cl[[1]])[1], "")),
                      error = identity)
        stopifnot(inherits(e, "error"), "initializePtr" %in% stack, !"devfun" %in% stack)
        paste0(class(e)[1], ": ", conditionMessage(e))
    }
    lf <- lFormula(Reaction ~ Days + (Days|Subject), sleepstudy)
    th <- c(1, -1, 1)                               # LamtUt[1, j] = 1 - Days_j = 0 if Days_j = 1
    Lt <- lf$reTrms$Lambdat; Lt@x <- th[lf$reTrms$Lind]
    pp <- merPredD$new(X = lf$X, Zt = lf$reTrms$Zt, Lambdat = Lt, Lind = lf$reTrms$Lind,
                       theta = th, n = nrow(lf$X))
    LamtUt <- drop0(pp$LamtUt)                     # fields are locked: initializePtr's .Call
    e <- tryCatch(.Call(lme4:::merPredDCreate, pp$X, pp$Lambdat, LamtUt, pp$Lind, pp$RZX, pp$Ut,
                        pp$Utr, pp$V, pp$VtV, pp$Vtr, pp$Xwts, pp$Zt, pp$beta0, pp$delb, pp$delu,
                        pp$theta, pp$u0),
                  error = identity)
    stopifnot(inherits(e, "error"), length(LamtUt@x) < length(pp$LamtUt@x))
    dir.create(out, showWarnings = FALSE, recursive = TRUE)
    writeLines(c(
        "lmer_formula\tReaction ~ Days + Days2 + (Days | Subject)",
        "lmer_data\tsleepstudy.csv, Days2 = Days",
        "lmer_control\tcheck.rankX = ignore",
        paste0("lmer_error_REML\t", lmerErr(TRUE)),
        paste0("lmer_error_ML\t", lmerErr(FALSE)),
        "lmer_error_in\tmerPredD initializePtr (merPredDupdateDecomp), before any devfun call",
        "create_formula\tReaction ~ Days + (Days | Subject)",
        "create_theta\t1 -1 1",
        paste0("create_LamtUt_nnz\t", length(pp$LamtUt@x)),
        paste0("create_LamtUt_nnz_drop0\t", length(LamtUt@x)),
        paste0("create_error\t", class(e)[1], ": ", conditionMessage(e))), file.path(out, "facts.txt"))
    cat("runtime_error:", readLines(file.path(out, "facts.txt")), sep = "\n  ")
}

if (sys.nframe() == 0L) { for (cs in CASES) run(cs); runtimeErrors() }
