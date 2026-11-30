# Track F: R fixtures for more lmer model shapes (ML), one dir per case:
# tests/fixtures/shapes/<case>/ (format DESIGN D8; text facts in facts.txt) and
# the input data tests/data/<dataset>.csv.
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_shapes.R
#
# Per case:
#  1. data: the formula's columns of an lme4 dataset, written with write.csv
#     (sleepstudy: the existing tests/data/sleepstudy.csv is only checked) and
#     read back with explicit colClasses; every column must round-trip exactly
#     (factors as their labels). The R class of each CSV column goes to facts.txt
#     (col_class_<name>) so the Python side types columns as R does.
#  2. lFormula(form, <dataset>, REML = FALSE): X, y, Zt, Lambdat, Lind, theta0,
#     lower; identical to lFormula on the CSV read-back.
#  3. every devfun call of a genuine lmer(form, <dataset>, REML = FALSE), traced
#     with base::trace() exactly as tools/gen_fixture_opt_sleepstudy.R (Track C;
#     its helpers are copied, that script runs its own cases when sourced). The
#     traced fit is identical() to an untraced one and to a fit on the CSV
#     read-back data.
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)
stopifnot(packageVersion("lme4") == "2.1.0", packageVersion("nloptr") == "2.2.1",
          packageVersion("reformulas") == "0.4.4")
OUT <- "tests/fixtures/shapes"
DATA <- "tests/data"

## cake$replicate is a factor with levels "1".."15" in numeric order, not
## code-point order (D9 B2): it is written as the integer it labels; R's
## factor() of that integer has the same levels (checked by the read-back fit).
asInt <- function(f) { stopifnot(identical(levels(f), as.character(seq_along(levels(f)))))
                       as.integer(as.character(f)) }
CASES <- list(
    list(case = "intercept",  data = "sleepstudy", form = Reaction ~ Days + (1|Subject)),
    list(case = "dyestuff",   data = "Dyestuff",   form = Yield ~ 1 + (1|Batch)),
    list(case = "penicillin", data = "Penicillin", form = diameter ~ 1 + (1|plate) + (1|sample)),
    list(case = "pastes",     data = "Pastes",     form = strength ~ 1 + (1|batch/cask)),
    list(case = "doublebar",  data = "sleepstudy", form = Reaction ~ Days + (Days||Subject)),
    list(case = "cake",       data = "cake",       form = angle ~ recipe + temp + (1|replicate),
         conv = list(replicate = asInt)))

## ---- tracing (copied from tools/gen_fixture_opt_sleepstudy.R) ---------------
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

## ---- writers ---------------------------------------------------------------------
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
    putcsc <- function(name, M) {
        stopifnot(is(M, "dgCMatrix"))
        put(paste0(name, ".x"), M@x, "f8"); put(paste0(name, ".i"), M@i, "i4")
        put(paste0(name, ".p"), M@p, "i4")
        manifest <<- c(manifest, paste(name, "csc", nrow(M), ncol(M)))
    }
    list(put = put, putcsc = putcsc, manifest = function() manifest)
}
fmt <- function(v) if (is.numeric(v)) paste(sprintf("%.17g", v), collapse = " ") else paste(v, collapse = " ")
rclass <- function(v) if (is.factor(v)) "factor" else class(v)[1]

## ---- one case ------------------------------------------------------------------------
run <- function(cs) {
    form <- cs$form; out <- file.path(OUT, cs$case)
    ds <- get(cs$data, envir = asNamespace("lme4"))
    vars <- all.vars(form)
    ## 1. data file + round trip
    d <- ds[vars]
    for (nm in names(cs$conv)) d[[nm]] <- cs$conv[[nm]](d[[nm]])
    csv <- file.path(DATA, paste0(cs$data, ".csv"))
    if (cs$data == "sleepstudy") {
        stopifnot(file.exists(csv))                 # Track B's input file, only checked
        allc <- vapply(ds, rclass, "")
        d <- ds
    } else {
        allc <- vapply(d, rclass, "")
        write.csv(d, csv, row.names = FALSE)
    }
    back <- read.csv(csv, colClasses = ifelse(allc == "factor", "character", allc))
    for (nm in names(d))
        stopifnot(identical(back[[nm]], if (is.factor(d[[nm]])) as.character(d[[nm]]) else d[[nm]]))
    ## 2. lFormula arrays (original dataset); identical on the read-back data
    lf <- lFormula(form, ds, REML = FALSE)
    lfb <- lFormula(form, back, REML = FALSE)
    rt <- lf$reTrms
    for (k in c("Zt", "Lambdat", "Lind", "theta", "lower", "cnms", "nl"))
        stopifnot(identical(rt[[k]], lfb$reTrms[[k]]))
    stopifnot(identical(unname(lf$X), unname(lfb$X)), identical(colnames(lf$X), colnames(lfb$X)),
              identical(as.double(model.response(lf$fr)), as.double(model.response(lfb$fr))))
    ## 3. untraced fit, fit on read-back data, traced fit
    m0 <- lmer(form, ds, REML = FALSE)
    mb <- lmer(form, back, REML = FALSE)
    stopifnot(identical(unname(fixef(mb)), unname(fixef(m0))),
              identical(getME(mb, "theta"), getME(m0, "theta")), identical(mb@optinfo, m0@optinfo))
    install_traces()
    tr$phase <- NA_integer_; tr$theta <- list(); tr$dev <- numeric(); tr$ph <- integer()
    tr$opts <- NULL
    m <- lmer(form, ds, REML = FALSE)
    for (f in TRACED) untrace(f, where = ns)
    stopifnot(identical(fixef(m), fixef(m0)), identical(getME(m, "theta"), getME(m0, "theta")),
              identical(m@optinfo, m0@optinfo), !anyNA(tr$ph))
    th <- do.call(cbind, tr$theta)
    cat(cs$case, ": calls", length(tr$dev), "feval", m@optinfo$feval, "phases",
        { tb <- table(factor(names(PHASES)[tr$ph], levels = names(PHASES)))
          paste(names(tb), tb, sep = "=", collapse = " ") }, "\n")

    dir.create(out, showWarnings = FALSE, recursive = TRUE)
    unlink(list.files(out, pattern = "[.](f8|i4|txt)$", full.names = TRUE))
    w <- mkPut(out); put <- w$put
    put("X", lf$X, "f8", dim(lf$X))
    put("y", model.response(lf$fr), "f8")
    w$putcsc("Zt", rt$Zt)
    w$putcsc("Lambdat", rt$Lambdat)
    put("Lind", rt$Lind, "i4")
    put("theta0", rt$theta, "f8")
    put("lower", rt$lower, "f8")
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
    put("deviance", deviance(m), "f8")
    writeLines(c(
        paste0("# ", cs$case, ": ", deparse(form), " on ", cs$data,
               ", ML, lme4 2.1-0, reformulas 0.4.4, nloptr 2.2.1 (NLopt 2.11.0), R 4.5.3; tools/gen_fixture_shapes.R"),
        "# X, y, Zt, Lambdat, Lind, theta0, lower: lFormula(); trace_*: every devfun call of a genuine lmer()",
        paste0("# trace_phase codes: ", paste(PHASES, names(PHASES), sep = "=", collapse = " ")),
        w$manifest()), file.path(out, "manifest.txt"))
    txt <- c(
        paste0("formula\t", deparse(form)),
        paste0("data\t", basename(csv)),
        paste0("col_class_", names(allc), "\t", allc),
        paste0("X_colnames\t", paste(colnames(lf$X), collapse = " ")),
        paste0("cnms\t", paste(names(rt$cnms), vapply(rt$cnms, paste, "", collapse = ","),
                               sep = "=", collapse = " ")),
        paste0("flist\t", paste(names(rt$flist), collapse = " ")),
        paste0("nl\t", paste(rt$nl, collapse = " ")),
        paste0("levels_", names(rt$flist), "\t",
               vapply(rt$flist, function(f) paste(levels(f), collapse = " "), "")),
        paste0("optinfo_message\t", oi$message),
        paste0("optinfo_optimizer\t", oi$optimizer),
        paste0("optinfo_conv_lme4\t", paste(names(unlist(oi$conv$lme4)), unlist(oi$conv$lme4),
                                           sep = "=", collapse = " | ")),
        paste0("optinfo_warnings_count\t", length(oi$warnings)))
    writeLines(txt, file.path(out, "facts.txt"))
}

for (cs in CASES) run(cs)

## ---- R facts the Python tests rely on (no files written) ---------------------------
## term order does not matter: mkReTrms orders terms by decreasing nl (rev(order(nl)))
a <- lFormula(diameter ~ 1 + (1|plate) + (1|sample), Penicillin, REML = FALSE)$reTrms
b <- lFormula(diameter ~ 1 + (1|sample) + (1|plate), Penicillin, REML = FALSE)$reTrms
for (k in c("Zt", "Lambdat", "Lind", "theta", "lower", "cnms", "nl")) stopifnot(identical(a[[k]], b[[k]]))
## a rank-deficient X is reduced by R (a message), which we do not port
cake2 <- transform(cake, temp2 = 2 * temp)
msg <- tryCatch(lFormula(angle ~ recipe + temp + temp2 + (1|replicate), cake2, REML = FALSE),
                message = function(m) conditionMessage(m))
stopifnot(identical(msg, "fixed-effect model matrix is rank deficient so dropping 1 column / coefficient\n"))
## an interaction grouping factor with as many levels as observations: R stops
err <- tryCatch(lFormula(Reaction ~ Days + (Days|Subject:Days), sleepstudy, REML = FALSE),
                error = function(e) conditionMessage(e))
stopifnot(identical(err, "number of levels of each grouping factor must be < number of observations (problems: Subject:Days)"))
## ties in nl: rev(order(nl)) puts the LATER of two tied terms first (not a stable
## decreasing sort): nl = 5, 10, 5 -> terms b, c, a
i <- 0:99
dt <- data.frame(y = sin(i + 1), a = i %/% 20 + 1, b = i %% 10 + 1, c = i %% 5 + 1)
stopifnot(identical(names(lFormula(y ~ (1|a) + (1|b) + (1|c), dt, REML = FALSE)$reTrms$cnms),
                    c("b", "c", "a")))
cat("R facts checked\n")
