# Track S (WP-OPT): R's stats::nlminb (PORT library) on test problems, and traced
# genuine lmer(control = lmerControl(optimizer = "nlminbwrap")) fits.
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_nlminb.R
# Out: tests/fixtures/nlminb/<case>/ (format D8: manifest.txt + .f8/.i4;
#      facts.txt: key<TAB>v1<TAB>v2..., doubles %.17g, NA as the literal NA, \n escaped;
#      console.txt / verbose.txt: the call's console output, capture.output()).
#
# Part 1, nlminb cases: every objective call -> its x and value (trace, R's NA kept
# as NA), and the PORT state R's C code left at that moment: nlminb's live `iv` and
# `v` vectors (the .Call writes them in place; the objective, evaluated in `rho`
# whose parent is nlminb's frame, reads them there). Plus the result list, the
# warnings in order, console output. Objectives use only + - * / and exp/log/sqrt/abs
# (x^2 written x*x: R's sum() accumulates in long double, Python cannot).
# Genuineness: each traced call gives a result identical() to an untraced one.
stopifnot(getRversion() == "4.5.3")
OUT <- "tests/fixtures/nlminb"

## ---- writers (as tools/gen_fixture_optimizers.R) -------------------------------------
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
    writeLines(c(paste0("# ", header, "; R 4.5.3, lme4 2.1-0; tools/gen_fixture_nlminb.R"),
                 W$manifest), file.path(W$out, "manifest.txt"))
    writeLines(W$facts, file.path(W$out, "facts.txt"))
    cat("wrote", W$out, ":", length(W$manifest), "arrays,", length(W$facts), "facts\n")
}

## ---- part 1: stats::nlminb on test problems -----------------------------------------
rosen <- function(x) { a <- x[2] - x[1] * x[1]; b <- 1 - x[1]; 100 * (a * a) + b * b + exp(x[3] - 0.5) - x[3] }
boxed <- function(x) { c0 <- c(1.3, -0.2, 0.4, 0.9); s <- 0
                       for (i in 1:4) { d <- x[i] - c0[i]; s <- s + i * d * d }; s + x[1] * x[2] }
quart <- function(x) { s <- 0; for (i in 1:6) { d <- x[i] - i / 3; s <- s + d * d * d * d + 0.1 * d * d }
                       s + x[1] * x[6] * 0.05 }
bound <- function(x) { s <- (x[1] + 0.5) * (x[1] + 0.5) + (x[2] - 1) * (x[2] - 1) + (x[3] - 1) * (x[3] - 1)
                       s + x[1] * x[2] * x[3] }
quad1 <- function(x) { a <- x[1] - 1; b <- x[2] - 1; a * a + b * b + 1 }
R3 <- list(par = c(-1.2, 1, 3), lower = c(-2, -Inf, 0), upper = c(Inf, 2, Inf), fn = rosen)
rc <- function(control = list(), ...) modifyList(c(R3, list(control = control)), list(...))
NLM <- list(
    ## the lmer shape: some bounds finite, some infinite
    rosen3 = rc(),
    ## optimum outside the box: bounds become active (DD7DGB's bound loop, DQ7RSH, I7SHFT)
    boxed4 = list(par = rep(0.5, 4), lower = rep(0, 4), upper = rep(1, 4), fn = boxed),
    quart6 = list(par = c(1, 2, 3, -1, 0.5, 2), lower = rep(-Inf, 6), upper = c(rep(Inf, 5), 1), fn = quart),
    one_dim = list(par = 2, lower = 0, upper = Inf, fn = function(x) (x - 0.3) * (x - 0.3) + log(1 + x)),
    on_bound = list(par = c(0, 1, 2), lower = c(0, 0, 0), upper = rep(Inf, 3), fn = bound),
    ## start outside the bounds: PORT moves x into the box before the first call
    outside = rc(par = c(-3, 5, 1)),
    ## every variable on a bound, gradient pointing out (no free variable, PC = 0)
    corner = list(par = c(0, 0), lower = c(0, 0), upper = c(5, 5), fn = function(x) x[1] + 2 * x[2]),
    ## non-smooth: false convergence (8)
    nonsmooth = list(par = c(1, 1), lower = c(-5, -5), upper = c(5, 5),
                     fn = function(x) abs(x[1] - 0.3) + abs(x[2] + 0.2)),
    ## NA objective values: R warns and uses +Inf
    nan_region = list(par = c(-3, 1), lower = c(-5, -5), upper = c(5, 5),
                      fn = function(x) { if (x[1] > 0.9) NA else (x[1] - 1) * (x[1] - 1) + x[2] * x[2] }),
    flat = list(par = c(3, 3), lower = c(-5, -5), upper = c(5, 5), fn = function(x) 1),
    ## limits: eval.max (9), iter.max (10)
    maxeval = rc(list(eval.max = 30)),
    maxiter = rc(list(iter.max = 5)),
    ## absolute function convergence (6)
    abs_tol = list(par = c(3, 3), lower = c(-5, -5), upper = c(5, 5), control = list(abs.tol = 1e-20),
                   fn = function(x) { a <- x[1] - 1; b <- x[2] + 0.5; a * a * a * a + b * b * b * b }),
    ## every other control element reaches its v[] slot
    options = rc(list(rel.tol = 1e-12, x.tol = 1e-10, xf.tol = 1e-12, step.min = 0.5,
                      step.max = 2, sing.tol = 1e-12, diff.g = 1e-10)),
    scale = rc(scale = c(1, 10, 0.5)),
    scale_init = rc(list(scale.init = 2)),
    ## errors reported through the message
    bad_control = list(par = c(3, 3), lower = c(-5, -5), upper = c(5, 5), fn = quad1,
                       control = list(rel.tol = 1)),
    lower_gt_upper = list(par = c(3, 3), lower = c(5, -5), upper = c(-5, 5), fn = quad1),
    ## pmatch()ed names, an unknown name (warning)
    partial_names = list(par = c(3, 3), lower = c(-5, -5), upper = c(5, 5), fn = quad1,
                         control = list(foo = 1, rel = 1e-3, eval = 3)),
    ## ditsum's iteration lines
    trace = rc(list(trace = 1)),
    trace3 = list(par = rep(0.5, 4), lower = rep(0, 4), upper = rep(1, 4), fn = boxed,
                  control = list(trace = 3, iter.max = 40)),
    ## branch coverage (inputs found with the port, fixtures from R): a fixed variable
    ## (lower == upper), DS3GRD's step flips near an upper bound, no room for a
    ## difference step (TOOBIG -> code 65), eval limit after an improving step,
    ## singular convergence with goodx FALSE
    fixed_var = rc(lower = c(-2, 1, 0), upper = c(Inf, 1, Inf)),
    flip_upper = list(par = c(-2.31, 2.31, -2.76, -1.56), lower = c(-Inf, -Inf, -1, -Inf),
                      upper = c(1, Inf, Inf, 0.9), fn = boxed, control = list(eval.max = 42)),
    narrow_box = list(par = c(-0.5, 0.31, -1.23), lower = c(0, 0, -1), upper = c(0.9, 0 + 1e-7, Inf),
                      fn = rosen, control = list(rel.tol = 1e-14)),
    no_room = list(par = c(-1.61, -1.69, -0.24, -1.26), lower = c(-Inf, 0.5, -2, 0),
                   upper = c(0.9, 0.5 + 1e-7, 2, 1), fn = boxed, control = list(x.tol = 1e-4)),
    maxeval_improving = list(par = c(-2.19, -0.66, 2.92), lower = c(-2, -2, 0.5), upper = c(Inf, Inf, 2),
                             fn = rosen, control = list(eval.max = 16)),
    singular_goodx = list(par = c(-0.17, -0.72, -1.74), lower = c(0.5, -Inf, -1), upper = c(Inf, 0.9, 0.9),
                          fn = rosen, control = list(rel.tol = 1e-14))
)
run_nlminb <- function(b, f) {
    w <- character()
    out <- capture.output(r <- withCallingHandlers(
        nlminb(b$par, f, lower = b$lower, upper = b$upper, control = b$control %||% list(),
               scale = b$scale %||% 1),
        warning = function(c) { w <<- c(w, conditionMessage(c)); invokeRestart("muffleWarning") }))
    list(r = r, w = w, out = out)
}
for (nm in names(NLM)) {
    b <- NLM[[nm]]
    tr <- new.env(); tr$x <- list(); tr$f <- numeric(); tr$iv <- list(); tr$v <- list()
    f <- function(x) {
        e <- parent.env(parent.frame())         # nlminb's frame: live iv and v
        tr$iv[[length(tr$iv) + 1L]] <- e$iv[seq_along(e$iv)]   # a copy; `+ 0` would turn -0 into +0
        tr$v[[length(tr$v) + 1L]] <- e$v[seq_along(e$v)]
        val <- b$fn(x)
        tr$x[[length(tr$x) + 1L]] <- x[seq_along(x)]; tr$f <- c(tr$f, val); val
    }
    traced <- run_nlminb(b, f)
    plain <- run_nlminb(b, b$fn)
    stopifnot(identical(traced, plain))
    r <- traced$r
    open_case(nm)
    fact("call", c(fmt(b$par), "|", fmt(b$lower), "|", fmt(b$upper)))
    fact("control", paste0(names(b$control), "=", vapply(b$control %||% list(), fmt, "")))
    nc <- length(tr$f)
    V <- do.call(cbind, tr$v)
    ## v[6] (NREDUC) after DD7DGB ran with no free variable holds DD7DGB's
    ## uninitialised local NRED: a heap pointer read as a double, different in every
    ## R process (ASLR). Not reproducible, so: check it is a positive subnormal,
    ## record the calls, write NA there.
    garb <- which(V[6, ] > 0 & V[6, ] < .Machine$double.xmin)
    stopifnot(!any(V[6, ] < 0 & V[6, ] > -.Machine$double.xmin))
    V[6, garb] <- NA_real_
    fact("nreduc_uninitialised_calls", garb - 1L)          # 0-based call indices
    put("trace_x", do.call(cbind, tr$x), c(length(b$par), nc))
    put("trace_f", tr$f)
    put("trace_iv", do.call(cbind, tr$iv), c(length(tr$iv[[1]]), nc), type = "i4")
    put("trace_v", V, c(length(tr$v[[1]]), nc))
    put("par", r$par); put("objective", r$objective)
    fact("convergence", r$convergence); fact("iterations", r$iterations)
    fact("evaluations", r$evaluations); fact("message", r$message)
    fact("warnings", traced$w)
    if (length(traced$out)) writeLines(traced$out, file.path(W$out, "console.txt"))
    close_case(paste0("nlminb test problem ", nm))
}

## ---- part 2: traced genuine lmer(control = lmerControl(optimizer = "nlminbwrap")) ----
## As tools/gen_fixture_optimizers.R (Track P): every devfun call (pp$theta after the
## call, deviance, phase: 1 init, 3 optimizer (from optwrap's entry), 4 deriv12,
## 5 optwrap's reset, 6 restart_edge, 7 check.boundary); fit, devcomp, optinfo,
## conditions, console output; traced fit identical() to an untraced one. Also, for
## optimizer-phase calls made by nlminb, its live v[6] (NREDUC): the calls where it
## is DD7DGB's uninitialised NRED (a positive subnormal) are listed (see part 1).
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)
stopifnot(packageVersion("lme4") == "2.1.0")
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
PHASES <- c(init = 1L, optimizer = 3L, derivs = 4L, reset = 5L, restart_edge = 6L,
            check_boundary = 7L)
tr <- new.env()
setPhase <- function(p) tr$phase <- PHASES[[p]]
stepOf <- function(f, expr) {
    b <- as.list(body(f)); i <- which(vapply(b, function(e) identical(e, expr), NA))
    stopifnot(length(i) == 1L); i
}
ns <- asNamespace("lme4")
at_init <- stepOf(ns$mkLmerDevfun,
                  quote(if (length(rho$resp$y) > 0) devfun(rho$mkPar(rho$pp$theta))))
at_reset <- stepOf(ns$optwrap, quote(if (!use.last.params) { fn(opt$par) }))
at_edge <- which(vapply(as.list(body(ns$optimizeLmer)), function(e)
    is.call(e) && identical(e[[1]], as.name("if")) && identical(e[[2]], as.name("restart_edge")), NA))
stopifnot(length(at_edge) == 1L)
TRACED <- c("mkLmerDevfun", "deriv12", "optwrap", "optimizeLmer", "check.boundary")
trace_on <- function() {
    tr$phase <- NA_integer_; tr$theta <- list(); tr$dev <- numeric(); tr$ph <- integer()
    tr$v6 <- numeric()
    trace("mkLmerDevfun", where = ns, at = at_init, print = FALSE, tracer = quote({
        rho$.orig_devfun <- devfun
        rho$.rec <- function(d, v6) {
            tr$theta[[length(tr$theta) + 1L]] <- rho$pp$theta + 0
            tr$dev <- c(tr$dev, d); tr$ph <- c(tr$ph, tr$phase); tr$v6 <- c(tr$v6, v6)
        }
        devfun <- function(par) {
            pf <- parent.frame()          # nlminb's rho when called by nlminb
            v6 <- if (exists(".par", envir = pf, inherits = FALSE)) parent.env(pf)$v[6] else NA_real_
            d <- .orig_devfun(par); .rec(d, v6); d
        }
        environment(devfun) <- rho
        setPhase("init")
    }))
    trace("deriv12", where = ns, print = FALSE, tracer = quote(setPhase("derivs")))
    trace("optwrap", where = ns, at = c(1L, at_reset), print = FALSE, tracer = quote(
        if (!exists("opt", inherits = FALSE)) setPhase("optimizer") else setPhase("reset")))
    trace("optimizeLmer", where = ns, at = at_edge, print = FALSE,
          tracer = quote(setPhase("restart_edge")))
    trace("check.boundary", where = ns, print = FALSE, tracer = quote(setPhase("check_boundary")))
}
trace_off <- function() for (f in TRACED) untrace(f, where = ns)
fit <- function(cs, dat) {
    args <- list(cs$form, dat, REML = cs$REML, control = do.call(lmerControl, cs$ctrl))
    if (!is.null(cs$verbose)) args$verbose <- cs$verbose
    if (!is.null(cs$start)) args$start <- cs$start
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
    fact("start", if (is.null(cs$start)) character(0) else cs$start)
    if (!is.null(cs$y)) put("y", dat$y)
    put("trace_phase", tr$ph, type = "i4")
    put("trace_theta", do.call(cbind, tr$theta), c(length(tr$theta[[1]]), length(tr$dev)))
    put("trace_deviance", tr$dev)
    stopifnot(!any(tr$v6 < 0 & tr$v6 > -.Machine$double.xmin, na.rm = TRUE))
    fact("nreduc_uninitialised_calls", which(tr$v6 > 0 & tr$v6 < .Machine$double.xmin) - 1L)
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
    print(table(names(PHASES)[match(tr$ph, PHASES)]))
    close_case(paste0("lmer(", deparse1(cs$form), ", REML = ", cs$REML, ", ", fmt(cs$ctrl), ")"))
}
## responses as tools/gen_fixture_optimizers.R: Days slope variance 0 (theta[3] on its
## bound); and a subject-mean-free response for (1 | Subject) (theta on its bound)
ySingular <- function(d) {
    b <- sapply(split(d, d$Subject), function(s) unname(coef(lm(Reaction ~ Days, s))[2]))
    d$Reaction - (b[as.character(d$Subject)] - mean(b)) * d$Days
}
yNoSubject <- function(d) d$Reaction - ave(d$Reaction, d$Subject) + mean(d$Reaction)
SLEEP <- Reaction ~ Days + (Days | Subject)
NB <- list(optimizer = "nlminbwrap")
LMER <- list(
    list(case = "lmer_sleepstudy_ml", src = "acc_intercept", form = SLEEP, REML = FALSE, ctrl = NB),
    list(case = "lmer_sleepstudy_reml", src = "acc_intercept", form = SLEEP, REML = TRUE, ctrl = NB),
    list(case = "lmer_penicillin_reml", src = "acc_penicillin", REML = TRUE,
         form = diameter ~ 1 + (1 | plate) + (1 | sample), ctrl = NB),
    list(case = "lmer_crossed_slope_ml", src = "crossed_slope", REML = FALSE,
         form = Reaction ~ Days + (Days | Subject) + (1 | Days), ctrl = NB),
    list(case = "lmer_singular_ml", src = "acc_intercept", form = y ~ Days + (Days | Subject),
         REML = FALSE, y = ySingular, ctrl = NB),
    list(case = "lmer_intercept_bound_reml", src = "acc_intercept", form = y ~ Days + (1 | Subject),
         REML = TRUE, y = yNoSubject, ctrl = NB),
    ## from start = 1 the step reaches the bound: an iteration with no free variable
    ## (DD7DGB's uninitialised NRED decides "both X-convergence and relative convergence")
    list(case = "lmer_intercept_bound_start", src = "acc_intercept", form = y ~ Days + (1 | Subject),
         REML = FALSE, y = yNoSubject, ctrl = NB, start = 1),
    ## optCtrl: maxfun -> eval.max (limit reached: convergence code 1 warning)
    list(case = "lmer_maxfun", src = "acc_intercept", form = SLEEP, REML = FALSE,
         ctrl = c(NB, list(optCtrl = list(maxfun = 10)))),
    list(case = "lmer_optctrl", src = "acc_intercept", form = SLEEP, REML = TRUE,
         ctrl = c(NB, list(optCtrl = list(rel.tol = 1e-12, iter.max = 300, eval.max = 500)))),
    ## an unknown control name: nlminb's warning reaches optinfo$warnings
    list(case = "lmer_unknown_ctrl", src = "acc_intercept", form = SLEEP, REML = FALSE,
         ctrl = c(NB, list(optCtrl = list(xtol_rel = 1e-6)))),
    ## verbose is not passed to nlminbwrap (optwrap's warning); trace is (ditsum lines)
    list(case = "lmer_verbose", src = "acc_intercept", form = SLEEP, REML = FALSE, ctrl = NB,
         verbose = 1L),
    list(case = "lmer_trace", src = "acc_penicillin", REML = FALSE,
         form = diameter ~ 1 + (1 | plate) + (1 | sample), ctrl = c(NB, list(optCtrl = list(trace = 1))))
)
for (cs in LMER) run_case(cs)
