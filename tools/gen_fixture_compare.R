# Track M (WP-CMP + WP-INF multi-term): R fixtures from genuine R calls.
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_compare.R
# Out: tests/fixtures/compare/<case>/ (format D8: manifest.txt + .f8/.i4;
#      facts.txt: key<TAB>v1<TAB>v2..., doubles %.17g, NA as the literal NA;
#      *.txt printed text = capture.output(), R's default options width 80 / digits 7).
# Data: tests/data/<file>.csv read with the column classes recorded by Track J in
#      tests/fixtures/random/<case>/facts.txt (the same input the Python tests load).
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)
stopifnot(packageVersion("lme4") == "2.1.0", packageVersion("reformulas") == "0.4.4",
          packageVersion("Matrix") == "1.7.5", packageVersion("nloptr") == "2.2.1",
          packageVersion("minqa") == "1.2.8",
          getOption("width") == 80L, getOption("digits") == 7L)
OUT <- "tests/fixtures/compare"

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
    v <- fmt(v); stopifnot(!grepl("[\t\n]", v))
    W$facts <- c(W$facts, paste(c(key, v), collapse = "\t"))
}
text <- function(name, expr) writeLines(capture.output(expr), file.path(W$out, paste0(name, ".txt")))
close_case <- function(header) {
    writeLines(c(paste0("# ", header, "; lme4 2.1-0, R 4.5.3; tools/gen_fixture_compare.R"),
                 W$manifest), file.path(W$out, "manifest.txt"))
    writeLines(W$facts, file.path(W$out, "facts.txt"))
    cat("wrote", W$out, ":", length(W$manifest), "arrays,", length(W$facts), "facts\n")
}
put_fit <- function(m, prefix = "") {
    put(paste0(prefix, "fixef"), fixef(m)); put(paste0(prefix, "theta"), getME(m, "theta"))
    put(paste0(prefix, "sigma"), sigma(m))
}

## ==== 0. multi-term summary / print / coef / theta names (WP-INF leftover) ========
MULTI <- list(
    list(case = "multi_penicillin_reml", src = "acc_penicillin", REML = TRUE,
         form = diameter ~ 1 + (1 | plate) + (1 | sample)),
    list(case = "multi_pastes_ml", src = "acc_pastes", REML = FALSE,
         form = strength ~ 1 + (1 | batch/cask)),
    list(case = "multi_doublebar_reml", src = "acc_doublebar", REML = TRUE,
         form = Reaction ~ Days + (Days || Subject)),
    list(case = "multi_crossed_slope_ml", src = "crossed_slope", REML = FALSE,
         form = Reaction ~ Days + (Days | Subject) + (1 | Days)),
    list(case = "multi_repeated_names_reml", src = "repeated_names", REML = TRUE,
         form = Reaction ~ Days + (Days || Subject) + (1 | Subject:Half)),
    list(case = "multi_mixed_structs_ml", src = "mixed_structs", REML = FALSE,
         form = Reaction ~ Days + (1 | Subject:Half) + cs(Days | Subject) + diag(1 | Phase)),
    list(case = "multi_factor_slope_reml", src = "factor_slope", REML = TRUE,
         form = angle ~ temp + (recipe | replicate)),
    list(case = "multi_three_cols_ml", src = "three_cols", REML = FALSE,
         form = Reaction ~ Days + (Days + x2 | Subject)),
    ## one term, structured covariances (VarCorr classes vcmat_cs/homcs/ar1/hetar1/diag)
    list(case = "multi_cs_factor_ml", src = "cs_factor", REML = FALSE,
         form = angle ~ temp + cs(0 + recipe | replicate)),
    list(case = "multi_cs_hom_ml", src = "cs_hom", REML = FALSE,
         form = angle ~ temp + cs(0 + recipe | replicate, hom = TRUE)),
    list(case = "multi_ar1_hom_ml", src = "ar1_hom", REML = FALSE,
         form = Reaction ~ Days + ar1(0 + Phase | Subject)),
    list(case = "multi_ar1_het_ml", src = "ar1_het", REML = FALSE,
         form = Reaction ~ Days + ar1(0 + Phase | Subject, hom = FALSE)),
    list(case = "multi_diag_hom_ml", src = "diag_hom", REML = FALSE,
         form = Reaction ~ Days + diag(Days | Subject, hom = TRUE)),
    list(case = "multi_diag_slope_ml", src = "diag_slope", REML = FALSE,
         form = Reaction ~ Days + diag(Days | Subject))
)
run_multi <- function(cs) {
    dat <- loadData(cs$src)
    m <- suppressMessages(suppressWarnings(lmer(cs$form, dat, REML = cs$REML)))
    open_case(cs$case)
    fact("src", cs$src); fact("formula", deparse(cs$form)); fact("REML", cs$REML)
    put_fit(m)
    text("summary", print(summary(m)))
    text("print", print(m))
    cf <- coef(m)
    fact("coef_names", names(cf))
    for (i in seq_along(cf)) {
        put(paste0("coef_", i), as.matrix(cf[[i]]), dim(cf[[i]]))
        fact(paste0("coef_", i, "_rownames"), rownames(cf[[i]]))
        fact(paste0("coef_", i, "_colnames"), colnames(cf[[i]]))
    }
    for (nm in c("theta", "par", "lower")) {
        v <- getME(m, nm); put(paste0("getME_", nm), v); fact(paste0("getME_", nm, "_names"), names(v))
    }
    for (nm in c("p_i", "l_i", "q_i", "m_i", "Tp")) {
        v <- getME(m, nm); put(paste0("getME_", nm), v); fact(paste0("getME_", nm, "_names"), names(v))
    }
    fact("VarCorr_class", vapply(VarCorr(m), function(S) class(S)[1], ""))
    close_case(paste(deparse(cs$form), "REML =", cs$REML))
}
for (cs in MULTI) run_multi(cs)

## ==== R's pchisq (anova Pr(>Chisq); lme4python/pchisq.py) on random input =========
## every pgamma_raw branch: x < 1 (smallx), upper series, lower cf/series, ppois_asymp,
## integer / half-integer / arbitrary df, both tails, log.p
open_case("pchisq")
set.seed(20250101)
n <- 4000L
df <- c(sample(1:12, n / 2, TRUE), round(runif(n / 4, 0.05, 40), 3), runif(n / 4, 0.01, 400))
x <- df * exp(rnorm(n, 0, 0.6)) * sample(c(1, 1, 1, 0.01, 30), n, TRUE)
x[sample(n, 40)] <- 0
x <- c(x, 116.46, 42.139, 1e-300, 1e4, 0.999, 1, 1.0000001)
df <- c(df, 1, 2, 3, 2, 0.5, 0.5, 7.3)
big <- runif(300, 420, 20000)                   # ppois_asymp: x near a large df
x <- c(x, big * (1 + rnorm(300, 0, 0.3) / sqrt(big)) * sample(c(1, 1, 1.2), 300, TRUE)); df <- c(df, big)
put("x", x); put("df", df)
put("upper", pchisq(x, df, lower.tail = FALSE)); put("lower", pchisq(x, df))
put("upper_log", pchisq(x, df, lower.tail = FALSE, log.p = TRUE))
put("lower_log", pchisq(x, df, log.p = TRUE))
close_case("pchisq(x, df, lower.tail, log.p) on random input")

## ==== 1. anova(m1, m2, ...): LRT table + printed text ================================
## A case: model formulas/REML, the anova call, its columns (NA as NA), row names,
## heading, print text, and the conditions R signalled (warnings/messages).
ss <- loadData("acc_intercept"); pen <- loadData("acc_penicillin")
put_anova <- function(a) {
    for (k in names(a)) put(paste0("col_", gsub("[^A-Za-z0-9]", "_", k)), a[[k]])
    fact("colnames", names(a)); fact("row_names", rownames(a)); fact("heading", attr(a, "heading"))
    text("print", print(a))
}
run_anova <- function(case, models, call, note) {
    open_case(case)
    for (i in seq_along(models)) {
        m <- models[[i]]
        fact(paste0("model_", i), c(names(models)[i], deparse1(formula(m)), isREML(m)))
    }
    conds <- character()
    a <- withCallingHandlers(eval(call),
        warning = function(w) { conds <<- c(conds, paste0("warning: ", conditionMessage(w)))
                                invokeRestart("muffleWarning") },
        message = function(mm) { conds <<- c(conds, paste0("message: ", sub("\n$", "", conditionMessage(mm))))
                                 invokeRestart("muffleMessage") })
    fact("call", deparse1(call)); fact("conditions", conds)
    put_anova(a)
    close_case(note)
}
fm0 <- lmer(Reaction ~ 1 + (1 | Subject), ss, REML = FALSE)
fm1 <- lmer(Reaction ~ Days + (1 | Subject), ss, REML = FALSE)
fm2 <- lmer(Reaction ~ Days + (Days | Subject), ss, REML = FALSE)
fmd <- lmer(Reaction ~ 1 + (Days || Subject), ss, REML = FALSE)        # npar 4, as fm1
p1 <- lmer(diameter ~ 1 + (1 | plate), pen, REML = FALSE)
p2 <- lmer(diameter ~ 1 + (1 | plate) + (1 | sample), pen, REML = FALSE)
r1 <- lmer(Reaction ~ Days + (1 | Subject), ss)
r2 <- lmer(Reaction ~ Days + (Days | Subject), ss)
run_anova("anova_ml3", list(fm0 = fm0, fm1 = fm1, fm2 = fm2), quote(anova(fm0, fm2, fm1)),
          "ML fits, out of npar order")
run_anova("anova_generic_names", list(fm1 = fm1, fm2 = fm2), quote(do.call(anova, list(fm1, fm2))),
          "names not found: MODEL1, MODEL2 + warning")
run_anova("anova_df0", list(fm1 = fm1, fmd = fmd), quote(anova(fm1, fmd)),
          "equal npar: Df 0, Pr NA")
run_anova("anova_penicillin", list(p1 = p1, p2 = p2), quote(anova(p2, p1)), "crossed terms")
run_anova("anova_reml_norefit", list(r1 = r1, r2 = r2), quote(anova(r1, r2, refit = FALSE)),
          "REML fits, refit = FALSE (no refit)")
run_anova("anova_reml_refit", list(r1 = r1, r2 = r2), quote(anova(r1, r2)),
          "REML fits refitted with ML (refitML, minqa bobyqa) + message")
run_anova("anova_mixed_refit", list(r2 = r2, fm1 = fm1, fm0 = fm0), quote(anova(r2, fm1, fm0)),
          "REML + ML fits: only the REML one is refitted")
run_anova("anova_mixed_norefit", list(r1 = r1, fm2 = fm2), quote(anova(r1, fm2, refit = FALSE)),
          "REML + ML, refit = FALSE: warning")

## ==== minqa::bobyqa (refitML's optimizer; lme4python/minqa.py) on test problems ======
## each case: every fn call (x, f) incl. R's check call and rval's final call, the
## result list and the warnings. Objectives use only + - * and exp/log/sqrt (same
## libm in Python); x^2 is written x*x (R computes x^2 as x*x, Python's ** is pow()).
BOBY <- list(
    rosen3 = list(par = c(-1.2, 1, 3), lower = c(-2, -Inf, 0), upper = c(Inf, 2, Inf), control = list(),
                  fn = function(x) { a <- x[2] - x[1] * x[1]; b <- 1 - x[1]; 100 * (a * a) + b * b + exp(x[3] - 0.5) - x[3] }),
    boxed4 = list(par = c(0.5, 0.5, 0.5, 0.5), lower = rep(0, 4), upper = rep(1, 4), control = list(),
                  fn = function(x) { c0 <- c(1.3, -0.2, 0.4, 0.9); s <- 0; for (i in 1:4) { d <- x[i] - c0[i]; s <- s + i * d * d }; s + x[1] * x[2] }),
    quart6 = list(par = c(1, 2, 3, -1, 0.5, 2), lower = rep(-Inf, 6), upper = rep(Inf, 6), control = list(),
                  fn = function(x) { s <- 0; for (i in 1:6) { d <- x[i] - i / 3; s <- s + d * d * d * d + 0.1 * d * d } ; s + x[1] * x[6] * 0.05 }),
    maxfun = list(par = c(-1.2, 1, 3), lower = c(-2, -Inf, 0), upper = c(Inf, 2, Inf), control = list(maxfun = 30),
                  fn = function(x) { a <- x[2] - x[1] * x[1]; b <- 1 - x[1]; 100 * (a * a) + b * b + exp(x[3] - 0.5) - x[3] }),
    one_dim = list(par = 2, lower = 0, upper = Inf, control = list(),
                   fn = function(x) (x - 0.3) * (x - 0.3) + log(1 + x)),
    on_bound = list(par = c(0, 1, 2), lower = c(0, 0, 0), upper = rep(Inf, 3), control = list(rhobeg = 0.2, rhoend = 1e-9),
                    fn = function(x) { s <- (x[1] + 0.5) * (x[1] + 0.5) + (x[2] - 1) * (x[2] - 1) + (x[3] - 1) * (x[3] - 1); s + x[1] * x[2] * x[3] }),
    ## npt beyond lme4's default: 2n+1 (several zmat columns: updatebobyqa's rotations)
    ## and (n+1)(n+2)/2 (prelim's off-diagonal points; R warns)
    npt7 = list(par = c(-1.2, 1, 3), lower = c(-2, -Inf, 0), upper = c(Inf, 2, Inf), control = list(npt = 7),
                fn = function(x) { a <- x[2] - x[1] * x[1]; b <- 1 - x[1]; 100 * (a * a) + b * b + exp(x[3] - 0.5) - x[3] }),
    npt10 = list(par = c(-1.2, 1, 3), lower = c(-2, -Inf, 0), upper = c(Inf, 2, Inf), control = list(npt = 10),
                 fn = function(x) { a <- x[2] - x[1] * x[1]; b <- 1 - x[1]; 100 * (a * a) + b * b + exp(x[3] - 0.5) - x[3] }),
    ## optimum outside a tight box, coupled coordinates (trsbox's bound-hitting paths)
    tight5 = list(par = rep(0.15, 5), lower = rep(0, 5), upper = rep(0.3, 5), control = list(npt = 11),
                  fn = function(x) { c0 <- c(1, -1, 0.2, 2, -0.5); s <- 0; for (i in 1:5) { d <- x[i] - c0[i]; s <- s + d * d }
                                     s + 3 * x[1] * x[2] - 2 * x[3] * x[4] + x[5] * x[1] })
)
open_case("bobyqa")
for (nm in names(BOBY)) {
    b <- BOBY[[nm]]; tr <- list()
    f <- function(x) { v <- b$fn(x); tr[[length(tr) + 1L]] <<- c(x, v); v }
    w <- character()
    r <- withCallingHandlers(minqa::bobyqa(b$par, f, b$lower, b$upper, b$control),
                             warning = function(c) { w <<- c(w, conditionMessage(c)); invokeRestart("muffleWarning") })
    m <- do.call(rbind, tr)
    put(paste0(nm, "_trace"), t(m), c(ncol(m), nrow(m)))
    put(paste0(nm, "_par"), r$par); put(paste0(nm, "_fval"), r$fval)
    fact(paste0(nm, "_feval"), r$feval); fact(paste0(nm, "_ierr"), r$ierr)
    fact(paste0(nm, "_msg"), r$msg); fact(paste0(nm, "_warnings"), w)
}
close_case("minqa::bobyqa on test problems")

## ==== 2. refitML(m): traced genuine refits (minqa bobyqa) ============================
## Every devfun call of refitML's optwrap("bobyqa", ...) is recorded (phase, theta,
## deviance) by wrapping `fn` at optwrap's entry; phases: optimizer 3 (incl. bobyqa's
## check call and rval's final call), derivs 4, reset 5. The traced refit is
## identical() in its numbers to an untraced one.
ns <- asNamespace("lme4")
tr <- new.env()
stepOf <- function(f, expr) {
    b <- as.list(body(f)); i <- which(vapply(b, function(e) identical(e, expr), NA))
    stopifnot(length(i) == 1L); i
}
at_reset <- stepOf(ns$optwrap, quote(if (!use.last.params) { fn(opt$par) }))
nlo <- get("nloptr", envir = ns)
at_opt <- stepOf(nlo, quote(num.evals <- 0))
trace_refit_on <- function() {
    tr$theta <- list(); tr$dev <- numeric(); tr$ph <- integer(); tr$phase <- 3L
    ## wrap the objective at optwrap's entry (refit/refitML build devfun with
    ## mkdevfun: no init call); phase 5 before optwrap's reset fn(opt$par)
    trace("optwrap", where = ns, at = c(1L, at_reset), print = FALSE, tracer = quote(
        if (!exists(".f0", inherits = FALSE)) {
            .f0 <- fn
            fn <- function(x) { d <- .f0(x)
                                tr$theta[[length(tr$theta) + 1L]] <- environment(.f0)$pp$theta + 0
                                tr$dev <- c(tr$dev, d); tr$ph <- c(tr$ph, tr$phase); d }
            tr$phase <- 3L
        } else tr$phase <- 5L))
    trace("nloptr", where = ns, at = c(1L, at_opt), print = FALSE, tracer = quote(
        if (!exists("ret", inherits = FALSE)) tr$phase <- 2L else tr$phase <- 3L))
    trace("deriv12", where = ns, print = FALSE, tracer = quote(tr$phase <- 4L))
}
trace_refit_off <- function() { untrace("optwrap", where = ns); untrace("deriv12", where = ns)
                                untrace("nloptr", where = ns) }
put_trace <- function(prefix = "") {
    put(paste0(prefix, "trace_phase"), tr$ph, type = "i4")
    put(paste0(prefix, "trace_theta"), do.call(cbind, tr$theta), c(length(tr$theta[[1]]), length(tr$dev)))
    put(paste0(prefix, "trace_deviance"), tr$dev)
}
put_mod <- function(m, prefix = "") {
    put_fit(m, prefix)
    put(paste0(prefix, "logLik"), logLik(m))
    dc <- m@devcomp
    put(paste0(prefix, "cmp"), dc$cmp); fact(paste0(prefix, "cmp_names"), names(dc$cmp))
    fact(paste0(prefix, "dims"), dc$dims); fact(paste0(prefix, "dims_names"), names(dc$dims))
    oi <- m@optinfo
    fact(paste0(prefix, "optinfo"), c(oi$optimizer, oi$feval, oi$conv$opt, oi$message, is.null(oi$conv$lme4)))
    fact(paste0(prefix, "optinfo_control"), paste0(names(oi$control), "=", unlist(oi$control)))
    fact(paste0(prefix, "optinfo_warnings"), unlist(oi$warnings))
    put(paste0(prefix, "optinfo_val"), oi$val)
    if (!is.null(oi$derivs)) {
        put(paste0(prefix, "gradient"), oi$derivs$gradient)
        put(paste0(prefix, "Hessian"), oi$derivs$Hessian, dim(oi$derivs$Hessian))
    }
    fact(paste0(prefix, "call_REML"), isTRUE(m@call$REML)); fact(paste0(prefix, "isREML"), isREML(m))
}
REFIT <- list(
    list(case = "refitml_sleepstudy", src = "acc_intercept", form = Reaction ~ Days + (Days | Subject)),
    list(case = "refitml_dyestuff", src = "acc_dyestuff", form = Yield ~ 1 + (1 | Batch)),
    list(case = "refitml_penicillin", src = "acc_penicillin", form = diameter ~ 1 + (1 | plate) + (1 | sample)),
    list(case = "refitml_cs", src = "cs_slope", form = Reaction ~ Days + cs(Days | Subject)),
    list(case = "refitml_pastes", src = "acc_pastes", form = strength ~ 1 + (1 | batch/cask))
)
for (cs in REFIT) {
    dat <- loadData(cs$src)
    m <- lmer(cs$form, dat)
    plain <- refitML(m)
    trace_refit_on(); w <- character()
    r <- withCallingHandlers(refitML(m), warning = function(c) { w <<- c(w, conditionMessage(c)); invokeRestart("muffleWarning") })
    trace_refit_off()
    stopifnot(identical(fixef(r), fixef(plain)), identical(getME(r, "theta"), getME(plain, "theta")),
              identical(r@devcomp, plain@devcomp), identical(r@optinfo, plain@optinfo))
    open_case(cs$case)
    fact("src", cs$src); fact("formula", deparse1(cs$form)); fact("warnings", w)
    put_mod(m, "reml_"); put_mod(r); put_trace()
    text("summary", print(summary(r))); text("print", print(r))
    close_case(paste("refitML(lmer(", deparse1(cs$form), "))"))
}

## ==== 2. refit(m, newresp): traced genuine refits ===================================
## newresp: the response plus deterministic noise (set.seed), stored as newresp.f8.
REFIT2 <- list(
    list(case = "refit_ml", src = "acc_intercept", form = Reaction ~ Days + (Days | Subject), REML = FALSE, sd = 5),
    list(case = "refit_reml", src = "acc_intercept", form = Reaction ~ Days + (Days | Subject), REML = TRUE, sd = 5),
    list(case = "refit_penicillin", src = "acc_penicillin", form = diameter ~ 1 + (1 | plate) + (1 | sample), REML = TRUE, sd = 0.5),
    list(case = "refit_refitml", src = "acc_intercept", form = Reaction ~ Days + (1 | Subject), REML = TRUE, sd = 5, refitml = TRUE),
    list(case = "refit_singular", src = "acc_intercept", form = Reaction ~ Days + (Days | Subject), REML = FALSE, sd = 0, shrink = TRUE)
)
for (cs in REFIT2) {
    dat <- loadData(cs$src)
    m <- lmer(cs$form, dat, REML = cs$REML)
    if (isTRUE(cs$refitml)) m <- refitML(m)
    set.seed(42)
    y0 <- model.response(model.frame(m))
    newy <- if (isTRUE(cs$shrink)) { # random slopes removed: a singular refit
        b <- ranef(m)$Subject; fitted(m) - b[as.character(dat$Subject), "Days"] * dat$Days + (y0 - fitted(m)) * 0.3
    } else y0 + rnorm(length(y0), 0, cs$sd)
    plain <- refit(m, newy)
    trace_refit_on(); w <- character(); msg <- character()
    r <- withCallingHandlers(refit(m, newy),
        warning = function(c) { w <<- c(w, conditionMessage(c)); invokeRestart("muffleWarning") },
        message = function(c) { msg <<- c(msg, sub("\n$", "", conditionMessage(c))); invokeRestart("muffleMessage") })
    trace_refit_off()
    stopifnot(identical(fixef(r), fixef(plain)), identical(getME(r, "theta"), getME(plain, "theta")),
              identical(r@devcomp, plain@devcomp), identical(r@optinfo, plain@optinfo))
    open_case(cs$case)
    fact("src", cs$src); fact("formula", deparse1(cs$form)); fact("REML", cs$REML)
    fact("refitml", isTRUE(cs$refitml)); fact("warnings", w); fact("messages", msg)
    put("newresp", newy)
    put_mod(m, "orig_"); put_mod(r); put_trace()
    fact("lme4conv", unlist(r@optinfo$conv$lme4$messages))
    text("summary", print(summary(r))); text("print", print(r))
    close_case(paste("refit(<", deparse1(cs$form), ">, newresp)"))
}

## ==== 2. update(m, formula., ...) ====================================================
## update.formula on formula strings: old <TAB> new <TAB> deparse1(update(old, new))
UF <- list(c("Reaction ~ Days + (Days | Subject)", ". ~ . - Days"),
           c("Reaction ~ Days + (1 | Subject)", ". ~ . + (0 + Days | Subject)"),
           c("Reaction ~ Days + ((1 | Subject) + (0 + Days | Subject))", "~ . + I(Days^2)"),
           c("y ~ a + b", "log(.) ~ .:c"), c("y ~ a*b", ". ~ . - a:b - 1"),
           c("y ~ x", "~ . + offset(z)"), c("y ~ x + z", ". ~ .^2"), c("y ~ x + z", ". ~ (.)/w"),
           c("~ a + b", "~ . - b"), c("y ~ 0 + x", ". ~ . + 1"), c("y ~ x", "z ~ . * w"))
writeLines(vapply(UF, function(p) paste(c(p, deparse1(update(as.formula(p[1]), as.formula(p[2])))),
                                         collapse = "\t"), ""), file.path(OUT, "update_formula.txt"))
## model updates: the new fit (values bitwise), its formula and printed text
UPD <- list(
    list(case = "update_drop", src = "acc_intercept", form = Reaction ~ Days + (Days | Subject), REML = FALSE,
         call = quote(update(m, . ~ . - Days))),
    list(case = "update_reml", src = "acc_intercept", form = Reaction ~ Days + (Days | Subject), REML = TRUE,
         call = quote(update(m, REML = FALSE))),
    list(case = "update_add", src = "acc_intercept", form = Reaction ~ Days + (1 | Subject), REML = FALSE,
         call = quote(update(m, . ~ . + (0 + Days | Subject)))),
    list(case = "update_doublebar", src = "acc_intercept", form = Reaction ~ 1 + (Days || Subject), REML = TRUE,
         call = quote(update(m, . ~ . + Days))),
    list(case = "update_lhs", src = "acc_intercept", form = Reaction ~ Days + (1 | Subject), REML = TRUE,
         call = quote(update(m, log(.) ~ .)))
)
for (cs in UPD) {
    dat <- loadData(cs$src)
    m <- eval(bquote(lmer(.(cs$form), dat, REML = .(cs$REML))))
    u <- suppressMessages(eval(cs$call))
    open_case(cs$case)
    fact("src", cs$src); fact("formula", deparse1(cs$form)); fact("REML", cs$REML)
    fact("update_call", deparse1(cs$call)); fact("new_formula", deparse1(formula(u)))
    put_mod(u); fact("new_isREML", isREML(u))
    text("summary", print(summary(u))); text("print", print(u))
    close_case(deparse1(cs$call))
}

## ==== 3. drop1(m) and anova(m) (single model) ========================================
D1 <- list(
    list(case = "drop1_ml", src = "acc_intercept", form = Reaction ~ Days + I(Days^2) + (Days | Subject),
         REML = FALSE, call = quote(drop1(m))),
    list(case = "drop1_ml_chisq", src = "acc_intercept", form = Reaction ~ Days + I(Days^2) + (Days | Subject),
         REML = FALSE, call = quote(drop1(m, test = "Chisq"))),
    list(case = "drop1_reml_cake", src = "acc_cake", form = angle ~ recipe * temp + (1 | replicate),
         REML = TRUE, call = quote(drop1(m, test = "Chisq"))),
    list(case = "drop1_scope", src = "acc_cake", form = angle ~ recipe + temp + (1 | replicate),
         REML = TRUE, call = quote(drop1(m, scope = "temp", test = "Chisq"))),
    list(case = "anova1_ml", src = "acc_intercept", form = Reaction ~ Days + (Days | Subject),
         REML = FALSE, call = quote(anova(m))),
    list(case = "anova1_cake", src = "acc_cake", form = angle ~ recipe * temp + (1 | replicate),
         REML = TRUE, call = quote(anova(m))),
    list(case = "anova1_noint", src = "acc_cake", form = angle ~ 0 + recipe + temp + (1 | replicate),
         REML = TRUE, call = quote(anova(m)))
)
for (cs in D1) {
    dat <- loadData(cs$src)
    m <- eval(bquote(lmer(.(cs$form), dat, REML = .(cs$REML))))
    conds <- character()
    a <- withCallingHandlers(eval(cs$call),
        warning = function(w) { conds <<- c(conds, paste0("warning: ", conditionMessage(w))); invokeRestart("muffleWarning") },
        message = function(mm) { conds <<- c(conds, paste0("message: ", sub("\n$", "", conditionMessage(mm)))); invokeRestart("muffleMessage") })
    open_case(cs$case)
    fact("src", cs$src); fact("formula", deparse1(cs$form)); fact("REML", cs$REML)
    fact("call", deparse1(cs$call)); fact("conditions", conds)
    for (k in names(a)) put(paste0("col_", gsub("[^A-Za-z0-9]", "_", k)), a[[k]])
    fact("colnames", names(a)); fact("row_names", rownames(a))
    fact("heading", gsub("\n", "\\\\n", attr(a, "heading")))
    text("print", print(a))
    close_case(deparse1(cs$call))
}
