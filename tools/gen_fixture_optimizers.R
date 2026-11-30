# Track P (WP-OPT): traced genuine R lmer() fits with other optimizers, start=, verbose=.
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_optimizers.R
# Out: tests/fixtures/optimizers/<case>/ (format D8: manifest.txt + .f8/.i4;
#      facts.txt: key<TAB>v1<TAB>v2..., doubles %.17g, NA as the literal NA;
#      verbose.txt: the fit's console output, capture.output()).
# Data: tests/data/<file>.csv read with the column classes recorded by Track J in
#      tests/fixtures/random/<case>/facts.txt (the input the Python tests load).
#
# Trace (as tools/gen_fixture_opt_sleepstudy.R, base::trace() inserts code only):
# every devfun call (pp$theta after the call, deviance, phase). Phases:
# 1 init (mkLmerDevfun), 2 nloptr's x0 probes, 3 optimizer (set at optwrap entry
# and at nloptr's `num.evals <- 0`; for bobyqa it includes minqa's check call and
# rval's final call, for Nelder_Mead every fn(nM$xeval())), 4 deriv12, 5 optwrap's
# reset fn(opt$par), 6 optimizeLmer's restart_edge block, 7 check.boundary.
# Genuineness: the traced fit is identical() (fixef, theta, devcomp, optinfo) to an
# untraced lmer() call with the same arguments.
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)
stopifnot(packageVersion("lme4") == "2.1.0", packageVersion("nloptr") == "2.2.1",
          packageVersion("minqa") == "1.2.8", getRversion() == "4.5.3")
OUT <- "tests/fixtures/optimizers"

## ---- data: CSV + Track J's recorded column classes --------------------------------
rfacts <- function(case) {
    l <- strsplit(readLines(file.path("tests/fixtures/random", case, "facts.txt")), "\t", fixed = TRUE)
    setNames(lapply(l, `[`, -1L), vapply(l, `[`, "", 1L))
}
loadData <- function(src) {
    F <- rfacts(src)
    cls <- unlist(F[startsWith(names(F), "col_class_")])
    names(cls) <- sub("^col_class_", "", names(cls))
    read.csv(file.path("tests/data", F$data), colClasses = cls)
}

## ---- writers -------------------------------------------------------------------
W <- new.env()
open_case <- function(case) {
    W$out <- file.path(OUT, case); W$manifest <- character(); W$facts <- character()
    dir.create(W$out, showWarnings = FALSE, recursive = TRUE)
    unlink(list.files(W$out, full.names = TRUE))
}
put <- function(name, v, dims = length(v), type = "f8") {
    f <- file.path(W$out, paste0(name, ".", type))
    v <- if (type == "f8") as.double(v) else as.integer(v)
    writeBin(v, f, size = if (type == "f8") 8 else 4, endian = "little")
    back <- readBin(f, if (type == "f8") "double" else "integer", n = length(v),
                    size = if (type == "f8") 8 else 4, endian = "little")
    stopifnot(identical(back, v))
    W$manifest <- c(W$manifest, paste(name, type, paste(dims, collapse = " ")))
}
fmt <- function(v) if (is.double(v)) ifelse(is.na(v), "NA", sprintf("%.17g", v)) else
                       ifelse(is.na(v), "NA", as.character(v))
fact <- function(key, v) {
    v <- fmt(v); stopifnot(!any(grepl("\t", v)))
    W$facts <- c(W$facts, paste(c(key, gsub("\n", "\\\\n", v)), collapse = "\t"))
}
close_case <- function(header) {
    writeLines(c(paste0("# ", header, "; lme4 2.1-0, R 4.5.3; tools/gen_fixture_optimizers.R"),
                 W$manifest), file.path(W$out, "manifest.txt"))
    writeLines(W$facts, file.path(W$out, "facts.txt"))
    cat("wrote", W$out, ":", length(W$manifest), "arrays,", length(W$facts), "facts\n")
}

## ---- tracing (phase markers, devfun recorder) -------------------------------------
PHASES <- c(init = 1L, nloptr_x0 = 2L, optimizer = 3L, derivs = 4L, reset = 5L,
            restart_edge = 6L, check_boundary = 7L)
tr <- new.env()
setPhase <- function(p) tr$phase <- PHASES[[p]]
stepOf <- function(f, expr) {
    b <- as.list(body(f)); i <- which(vapply(b, function(e) identical(e, expr), NA))
    stopifnot(length(i) == 1L); i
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
trace_on <- function() {
    tr$phase <- NA_integer_; tr$theta <- list(); tr$dev <- numeric(); tr$ph <- integer()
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
        if (!exists("ret", inherits = FALSE)) setPhase("nloptr_x0") else setPhase("optimizer")))
    trace("deriv12", where = ns, print = FALSE, tracer = quote(setPhase("derivs")))
    ## optwrap: entry (no `opt` yet) -> optimizer; before the reset fn(opt$par) -> reset
    trace("optwrap", where = ns, at = c(1L, at_reset), print = FALSE, tracer = quote(
        if (!exists("opt", inherits = FALSE)) setPhase("optimizer") else setPhase("reset")))
    trace("optimizeLmer", where = ns, at = at_edge, print = FALSE,
          tracer = quote(setPhase("restart_edge")))
    trace("check.boundary", where = ns, print = FALSE, tracer = quote(setPhase("check_boundary")))
}
trace_off <- function() for (f in TRACED) untrace(f, where = ns)

## ---- one case ------------------------------------------------------------------------
## the call: lmer(form, dat, REML, control = do.call(lmerControl, ctrl), start, verbose)
fit <- function(cs, dat) {
    args <- list(cs$form, dat, REML = cs$REML, control = do.call(lmerControl, cs$ctrl))
    if (!is.null(cs$start)) args$start <- cs$start
    if (!is.null(cs$verbose)) args$verbose <- cs$verbose
    conds <- character()
    out <- capture.output(m <- withCallingHandlers(do.call(lmer, args),
        warning = function(w) { conds <<- c(conds, paste0("warning: ", conditionMessage(w))); invokeRestart("muffleWarning") },
        message = function(mm) { conds <<- c(conds, paste0("message: ", sub("\n$", "", conditionMessage(mm)))); invokeRestart("muffleMessage") }))
    list(m = m, conds = conds, out = out)
}
run_case <- function(cs) {
    dat <- loadData(cs$src)
    if (!is.null(cs$y)) dat$y <- cs$y(dat)
    ref <- fit(cs, dat)
    suppressMessages({ trace_on(); r <- fit(cs, dat); trace_off() })
    m <- r$m; m0 <- ref$m
    stopifnot(identical(fixef(m), fixef(m0)), identical(getME(m, "theta"), getME(m0, "theta")),
              identical(m@devcomp, m0@devcomp), identical(m@optinfo, m0@optinfo),
              identical(r$conds, ref$conds), identical(r$out, ref$out), !anyNA(tr$ph))
    open_case(cs$case)
    fact("src", cs$src); fact("formula", deparse1(cs$form)); fact("REML", cs$REML)
    fact("ctrl", paste0(names(cs$ctrl), "=", vapply(cs$ctrl, function(v) deparse1(v), "")))
    if (!is.null(cs$y)) put("y", dat$y)
    put("trace_phase", tr$ph, type = "i4")
    put("trace_theta", do.call(cbind, tr$theta), c(length(tr$theta[[1]]), length(tr$dev)))
    put("trace_deviance", tr$dev)
    put("fixef", fixef(m)); put("theta", getME(m, "theta")); put("sigma", sigma(m))
    put("logLik", logLik(m))
    dc <- m@devcomp
    put("cmp", dc$cmp); fact("cmp_names", names(dc$cmp))
    fact("dims", dc$dims); fact("dims_names", names(dc$dims))
    oi <- m@optinfo
    fact("optimizer", oi$optimizer); fact("feval", oi$feval); fact("conv_opt", oi$conv$opt)
    fact("message", oi$message)
    if (length(oi$control))
        fact("control", paste0(names(oi$control), "=", vapply(oi$control, function(v)
            paste(fmt(v), collapse = ","), "")))
    else fact("control", character(0))
    fact("control_types", vapply(oi$control, typeof, ""))
    fact("optwarnings", unlist(oi$warnings))
    fact("lme4conv_null", is.null(oi$conv$lme4))
    fact("lme4conv_messages", unlist(oi$conv$lme4$messages))
    fact("lme4conv_code", if (is.null(oi$conv$lme4$code)) "NULL" else oi$conv$lme4$code)
    put("optinfo_val", oi$val)
    if (!is.null(oi$derivs)) {
        put("gradient", oi$derivs$gradient)
        put("Hessian", oi$derivs$Hessian, dim(oi$derivs$Hessian))
    }
    fact("conditions", r$conds)
    if (length(r$out)) writeLines(r$out, file.path(W$out, "verbose.txt"))
    print(table(names(PHASES)[tr$ph]))
    close_case(paste0("lmer(", deparse1(cs$form), ", REML = ", cs$REML, ", ", fmt(cs$ctrl), ")"))
}

## singular response (as gen_fixture_opt_sleepstudy.R): each subject's own OLS Days
## slope replaced by the mean slope, so the Days variance is 0 (theta[3] on its bound)
ySingular <- function(d) {
    b <- sapply(split(d, d$Subject), function(s) unname(coef(lm(Reaction ~ Days, s))[2]))
    d$Reaction - (b[as.character(d$Subject)] - mean(b)) * d$Days
}
## Track G's restart_edge response (tools/gen_fixture_branches.R yslope): singular base
## plus a random per-subject slope s * z_i
ySlope <- function(d, seed, s) {
    set.seed(seed); z <- rnorm(18); ySingular(d) + s * z[as.integer(d$Subject)] * d$Days
}
SLEEP <- Reaction ~ Days + (Days | Subject)

CASES <- list(
    ## ---- item 1: optimizer = "bobyqa" (minqa) -------------------------------------
    list(case = "bobyqa_sleepstudy_ml", src = "acc_intercept", form = SLEEP, REML = FALSE,
         ctrl = list(optimizer = "bobyqa")),
    list(case = "bobyqa_sleepstudy_reml", src = "acc_intercept", form = SLEEP, REML = TRUE,
         ctrl = list(optimizer = "bobyqa")),
    list(case = "bobyqa_penicillin_reml", src = "acc_penicillin", REML = TRUE,
         form = diameter ~ 1 + (1 | plate) + (1 | sample), ctrl = list(optimizer = "bobyqa")),
    list(case = "bobyqa_singular_ml", src = "acc_intercept", form = y ~ Days + (Days | Subject),
         REML = FALSE, y = ySingular, ctrl = list(optimizer = "bobyqa")),
    ## optCtrl reaches minqa (rhobeg/rhoend/npt), maxfun exhausted (ierr 1 -> warnings)
    list(case = "bobyqa_optctrl", src = "acc_intercept", form = SLEEP, REML = FALSE,
         ctrl = list(optimizer = "bobyqa", optCtrl = list(rhobeg = 0.5, rhoend = 1e-9, npt = 6))),
    list(case = "bobyqa_maxfun", src = "acc_intercept", form = SLEEP, REML = TRUE,
         ctrl = list(optimizer = "bobyqa", optCtrl = list(maxfun = 20))),
    ## ---- item 2: optimizer = "Nelder_Mead" (lme4's C++ Nelder-Mead) ------------------
    list(case = "nm_sleepstudy_ml", src = "acc_intercept", form = SLEEP, REML = FALSE,
         ctrl = list(optimizer = "Nelder_Mead")),
    list(case = "nm_sleepstudy_reml", src = "acc_intercept", form = SLEEP, REML = TRUE,
         ctrl = list(optimizer = "Nelder_Mead")),
    list(case = "nm_penicillin_reml", src = "acc_penicillin", REML = TRUE,
         form = diameter ~ 1 + (1 | plate) + (1 | sample), ctrl = list(optimizer = "Nelder_Mead")),
    list(case = "nm_singular_ml", src = "acc_intercept", form = y ~ Days + (Days | Subject),
         REML = FALSE, y = ySingular, ctrl = list(optimizer = "Nelder_Mead")),
    ## optCtrl: FtolAbs/FtolRel (both reach ftol_rel, upstream), xst, xt
    list(case = "nm_optctrl", src = "acc_intercept", form = SLEEP, REML = FALSE,
         ctrl = list(optimizer = "Nelder_Mead",
                     optCtrl = list(FtolAbs = 1e-8, FtolRel = 1e-10, xst = c(0.1, 0.05, 0.1),
                                    xt = c(1e-6, 1e-6, 1e-6)))),
    ## maxfun reached: NM.result -4 -> warning, convergence 4
    list(case = "nm_maxfun", src = "acc_intercept", form = SLEEP, REML = TRUE,
         ctrl = list(optimizer = "Nelder_Mead", optCtrl = list(maxfun = 40))),
    ## three-term model (6 parameters)
    list(case = "nm_crossed_slope_ml", src = "crossed_slope", REML = FALSE,
         form = Reaction ~ Days + (Days | Subject) + (1 | Days), ctrl = list(optimizer = "Nelder_Mead")),
    ## ---- optimizer = NULL: no optimization (one devfun call at the start) ---------------
    list(case = "none_start", src = "acc_intercept", form = SLEEP, REML = TRUE,
         ctrl = list(optimizer = NULL), start = c(0.9, 0.02, 0.2)),
    ## ---- item 4: start= ---------------------------------------------------------------
    list(case = "start_num_nloptwrap", src = "acc_intercept", form = SLEEP, REML = FALSE,
         ctrl = list(), start = c(0.8, 0.1, 0.3)),
    list(case = "start_theta_bobyqa_reml", src = "acc_intercept", form = SLEEP, REML = TRUE,
         ctrl = list(optimizer = "bobyqa"), start = list(theta = c(0.5, -0.2, 0.4))),
    list(case = "start_par_and_theta_nm", src = "acc_intercept", form = SLEEP, REML = FALSE,
         ctrl = list(optimizer = "Nelder_Mead"),
         start = list(theta = c(1, 0, 1), par = c(0.9, 0.02, 0.2))),
    ## (1|f) terms: a given start skips mkLmerDevfun's variance-based start values
    list(case = "start_penicillin", src = "acc_penicillin", REML = TRUE,
         form = diameter ~ 1 + (1 | plate) + (1 | sample), ctrl = list(), start = c(0.5, 2)),
    ## ---- item 4: verbose= (console output in verbose.txt) -------------------------------
    list(case = "verbose_nloptwrap_1", src = "acc_intercept", form = SLEEP, REML = FALSE,
         ctrl = list(), verbose = 1L),
    list(case = "verbose_nloptwrap_3", src = "acc_penicillin", REML = TRUE,
         form = diameter ~ 1 + (1 | plate) + (1 | sample), ctrl = list(), verbose = 3L),
    ## verbose > 10: optwrap's "computing derivatives"
    list(case = "verbose_nloptwrap_11", src = "acc_penicillin", REML = FALSE,
         form = diameter ~ 1 + (1 | plate) + (1 | sample), ctrl = list(), verbose = 11L),
    ## restart_edge restart (Track G's restart data): optimizeLmer's verbose message
    list(case = "verbose_restart", src = "acc_intercept", form = y ~ Days + (Days | Subject),
         REML = FALSE, y = function(d) ySlope(d, 37, 3), ctrl = list(), verbose = 1L),
    list(case = "verbose_bobyqa_1", src = "acc_intercept", form = SLEEP, REML = FALSE,
         ctrl = list(optimizer = "bobyqa"), verbose = 1L),
    list(case = "verbose_bobyqa_2", src = "acc_intercept", form = SLEEP, REML = TRUE,
         ctrl = list(optimizer = "bobyqa"), verbose = 2L),
    list(case = "verbose_bobyqa_3", src = "acc_penicillin", REML = TRUE,
         form = diameter ~ 1 + (1 | plate) + (1 | sample), ctrl = list(optimizer = "bobyqa"),
         verbose = 3L),
    ## user iprint (kept by optwrap): calfun prints every 5th evaluation
    list(case = "verbose_bobyqa_iprint5", src = "acc_intercept", form = SLEEP, REML = FALSE,
         ctrl = list(optimizer = "bobyqa", optCtrl = list(iprint = 5L))),
    list(case = "verbose_nm_1", src = "acc_intercept", form = SLEEP, REML = FALSE,
         ctrl = list(optimizer = "Nelder_Mead"), verbose = 1L),
    list(case = "verbose_nm_2", src = "acc_penicillin", REML = TRUE,
         form = diameter ~ 1 + (1 | plate) + (1 | sample), ctrl = list(optimizer = "Nelder_Mead"),
         verbose = 2L),
    list(case = "verbose_nm_3", src = "acc_penicillin", REML = TRUE,
         form = diameter ~ 1 + (1 | plate) + (1 | sample), ctrl = list(optimizer = "Nelder_Mead"),
         verbose = 3L)
)
for (cs in CASES) run_case(cs)

## ---- item 4: start= errors (getStart's stop() messages) --------------------------------
open_case("start_errors")
dat <- loadData("acc_intercept")
ERR <- list(length = c(1, 2), unnamed = list(1, 2, 3), invalid = list(fixef = 1),
            invalid2 = list(theta = c(1, 0, 1), foo = 1, bar = 2),
            nonnumeric = list(theta = "a"), character = "abc")
for (nm in names(ERR)) {
    e <- tryCatch(suppressMessages(lmer(SLEEP, dat, start = ERR[[nm]])),
                  error = function(e) conditionMessage(e))
    stopifnot(is.character(e))
    fact(nm, e)
}
fact("optimizer_none", tryCatch(lmer(SLEEP, dat, control = lmerControl(optimizer = "none")),
                                error = function(e) conditionMessage(e)))
close_case("lmer(start = <bad>) errors; lmerControl(optimizer = \"none\")")

## ---- item 5: allFit(m) ---------------------------------------------------------------
## Per fit (R's order, names): status, fixef, theta, logLik, feval, optinfo, the optCtrl
## allFit passed; summary(allFit) names; console output (verbose = TRUE) in verbose.txt;
## print(allFit) text in print.txt. Data must be global: update() inside allFit
## evaluates the fit's call (data = dat) from allFit's frames.
ALLFIT <- list(
    list(case = "allfit_sleepstudy_reml", src = "acc_intercept", form = SLEEP, REML = TRUE, ctrl = NULL),
    list(case = "allfit_penicillin_ml", src = "acc_penicillin", REML = FALSE,
         form = diameter ~ 1 + (1 | plate) + (1 | sample), ctrl = NULL),
    ## a fit with a control: allFit keeps its other settings, replaces optimizer and
    ## optCtrl (sanitized per optimizer: xtol_rel kept only for nloptwrap)
    list(case = "allfit_control_ml", src = "acc_intercept", form = SLEEP, REML = FALSE,
         ctrl = quote(lmerControl(optimizer = "bobyqa", calc.derivs = FALSE,
                                  optCtrl = list(xtol_rel = 1e-6, maxfun = 500))))
)
for (cs in ALLFIT) {
    dat <<- loadData(cs$src)
    m <- if (is.null(cs$ctrl)) eval(bquote(lmer(.(cs$form), dat, REML = .(cs$REML))))
         else eval(bquote(lmer(.(cs$form), dat, REML = .(cs$REML), control = .(cs$ctrl))))
    out <- capture.output(af <- allFit(m))
    open_case(cs$case)
    fact("src", cs$src); fact("formula", deparse1(cs$form)); fact("REML", cs$REML)
    fact("ctrl", if (is.null(cs$ctrl)) "NULL" else deparse1(cs$ctrl))
    fact("fit_names", names(af))
    for (i in seq_along(af)) {
        f <- af[[i]]; k <- paste0("fit", i, "_")
        fact(paste0(k, "optCtrl"), paste0(names(attr(f, "optCtrl")), "=",
                                          vapply(attr(f, "optCtrl"), function(v) paste(fmt(v), collapse = ","), "")))
        if (inherits(f, "error")) { fact(paste0(k, "error"), conditionMessage(f)); next }
        put(paste0(k, "fixef"), fixef(f)); put(paste0(k, "theta"), getME(f, "theta"))
        put(paste0(k, "logLik"), logLik(f)); put(paste0(k, "sigma"), sigma(f))
        oi <- f@optinfo
        fact(paste0(k, "optinfo"), c(oi$optimizer, fmt(oi$feval), oi$conv$opt, oi$message))
        fact(paste0(k, "control"), paste0(names(oi$control), "=", vapply(oi$control, function(v)
            paste(fmt(v), collapse = ","), "")))
        fact(paste0(k, "lme4conv_messages"), unlist(oi$conv$lme4$messages))
        put(paste0(k, "sdcor"), as.data.frame(VarCorr(f))[["sdcor"]])
    }
    s <- summary(af)
    fact("which_OK", s$which.OK); fact("fixef_colnames", colnames(s$fixef))
    fact("sdcor_names", names(s$sdcor)); fact("theta_colnames", colnames(s$theta))
    put("llik", s$llik); put("feval", s$feval)
    put("sdcor", as.matrix(s$sdcor), dim(s$sdcor)); put("theta", s$theta, dim(s$theta))
    put("fixef", s$fixef, dim(s$fixef))
    writeLines(out, file.path(W$out, "verbose.txt"))
    writeLines(capture.output(print(af)), file.path(W$out, "print.txt"))
    ## print.allFit of R's own fits without nlminbwrap (the optimizers we have)
    af4 <- structure(af[names(af) != "nlminbwrap"], class = "allFit", fit = m)
    writeLines(capture.output(print(af4)), file.path(W$out, "print_without_nlminbwrap.txt"))
    close_case(paste0("allFit(lmer(", deparse1(cs$form), "))"))
}

## ---- optwrap(adj = TRUE): the bobyqa / Nelder_Mead control tweaks (nlmer/glmer's
## second round; never reached by lmer) on a genuine lmer devfun (devFunOnly = TRUE).
## Every fn call of optwrap is recorded (theta after the call, deviance).
for (opt_name in c("bobyqa", "Nelder_Mead")) {
    dat <- loadData("acc_intercept")
    devfun <- lmer(SLEEP, dat, REML = FALSE, devFunOnly = TRUE)
    rho <- environment(devfun)
    rec <- new.env(); rec$th <- list(); rec$dev <- numeric()
    rho$.orig <- devfun; rho$.rec <- rec
    fn <- function(par) { d <- .orig(par); .rec$th[[length(.rec$th) + 1L]] <- pp$theta + 0
                          .rec$dev <- c(.rec$dev, d); d }
    environment(fn) <- rho
    opt <- lme4:::optwrap(opt_name, fn, rho$pp$theta + 0, lower = rho$lower, upper = rho$upper,
                          adj = TRUE)
    open_case(paste0("adj_", opt_name))
    put("trace_theta", do.call(cbind, rec$th), c(3L, length(rec$dev)))
    put("trace_deviance", rec$dev)
    put("par", opt$par); put("fval", opt$fval)
    ctl <- attr(opt, "control")
    fact("control", paste0(names(ctl), "=", vapply(ctl, function(v) paste(fmt(v), collapse = ","), "")))
    fact("feval", opt$feval)
    close_case(paste0("optwrap(\"", opt_name, "\", devfun, adj = TRUE)"))
}
