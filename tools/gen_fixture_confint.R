# Track O (WP-CI): R fixtures for confint (Wald, profile, boot) from genuine R calls.
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_confint.R
# Out: tests/fixtures/confint/<case>/ (format D8: manifest.txt + .f8/.i4;
#      facts.txt: key<TAB>v1<TAB>v2..., doubles %.17g, NA as the literal NA).
# Data: tests/data/<file>.csv with the column classes recorded by Track J in
#      tests/fixtures/random/<src>/facts.txt; Dyestuff2 (lme4's data set, singular
#      fit) is written to tests/fixtures/confint/Dyestuff2.csv.
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md); library(splines)
stopifnot(packageVersion("lme4") == "2.1.0", packageVersion("reformulas") == "0.4.4",
          packageVersion("Matrix") == "1.7.5", packageVersion("nloptr") == "2.2.1",
          packageVersion("minqa") == "1.2.8", packageVersion("boot") == "1.3.32",
          getOption("width") == 80L, getOption("digits") == 7L)
OUT <- "tests/fixtures/confint"
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)

## ---- data -----------------------------------------------------------------------
rfacts <- function(case) {
    l <- strsplit(readLines(file.path("tests/fixtures/random", case, "facts.txt")), "\t", fixed = TRUE)
    setNames(lapply(l, `[`, -1L), vapply(l, `[`, "", 1L))
}
loadData <- function(src) {
    if (src == "Dyestuff2") {
        f <- file.path(OUT, "Dyestuff2.csv")
        write.csv(Dyestuff2[, c("Yield", "Batch")], f, row.names = FALSE)
        d <- read.csv(f, colClasses = c(Yield = "numeric", Batch = "factor"))
        stopifnot(identical(d$Yield, Dyestuff2$Yield))
        return(d)
    }
    if (src == "sleepstudy_cor1") {   # Track M1: a fit at correlation 1 (profile's shiftpar)
        d <- sleepstudy
        set.seed(16)
        z <- rnorm(18); b0 <- 25 * z; b1 <- 6 * z + rnorm(18, sd = 0.3)
        i <- as.integer(d$Subject)
        d$y <- round(250 + 10 * d$Days + b0[i] + b1[i] * d$Days + rnorm(nrow(d), sd = 25), 4)
        f <- file.path(OUT, "sleepstudy_cor1.csv")
        write.csv(d[, c("y", "Days", "Subject")], f, row.names = FALSE)
        r <- read.csv(f, colClasses = c(y = "numeric", Days = "numeric", Subject = "factor"))
        stopifnot(identical(r$y, d$y))
        return(r)
    }
    F <- rfacts(src)
    cls <- unlist(F[startsWith(names(F), "col_class_")])
    names(cls) <- sub("^col_class_", "", names(cls))
    read.csv(file.path("tests/data", F$data), colClasses = cls)
}

## ---- writers (as tools/gen_fixture_compare.R) ------------------------------------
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
close_case <- function(header) {
    writeLines(c(paste0("# ", header, "; lme4 2.1-0, R 4.5.3; tools/gen_fixture_confint.R"),
                 W$manifest), file.path(W$out, "manifest.txt"))
    writeLines(W$facts, file.path(W$out, "facts.txt"))
    cat("wrote", W$out, ":", length(W$manifest), "arrays,", length(W$facts), "facts\n")
}
## a confint() matrix: values (column-major) + dimnames
put_ci <- function(name, ci) {
    put(name, ci, dim(ci))
    fact(paste0(name, "_rownames"), rownames(ci))
    fact(paste0(name, "_colnames"), colnames(ci))
}

## ---- cases ----------------------------------------------------------------------
CASES <- list(
    list(case = "sleep_ml", src = "acc_intercept", REML = FALSE,
         form = Reaction ~ Days + (Days | Subject)),
    list(case = "sleep_reml", src = "acc_intercept", REML = TRUE,
         form = Reaction ~ Days + (Days | Subject)),
    list(case = "dyestuff", src = "acc_dyestuff", REML = TRUE,
         form = Yield ~ 1 + (1 | Batch)),
    list(case = "penicillin", src = "acc_penicillin", REML = TRUE,
         form = diameter ~ 1 + (1 | plate) + (1 | sample)),
    list(case = "dyestuff2", src = "Dyestuff2", REML = TRUE,
         form = Yield ~ 1 + (1 | Batch)),
    list(case = "diag_ml", src = "diag_slope", REML = FALSE,
         form = Reaction ~ Days + diag(Days | Subject)),
    ## lme4 2.1-0: the correlation's estimate is on its bound (1): profile steps away from it
    ## (2.0-6: "missing value where TRUE/FALSE needed")
    list(case = "cor1_ml", src = "sleepstudy_cor1", REML = FALSE,
         form = y ~ Days + (Days | Subject))
)

## Wald: confint(m, method = "Wald") and parm/level variants
WALD <- list(list(), list(level = 0.9), list(parm = "beta_"), list(parm = "theta_"),
             list(parm = c(".sigma", "(Intercept)"), level = 0.99))

run_case <- function(cs) {
    dat <- loadData(cs$src)
    m <- suppressMessages(lmer(cs$form, dat, REML = cs$REML))
    open_case(cs$case)
    fact("src", cs$src); fact("formula", deparse(cs$form)); fact("REML", cs$REML)
    put("fixef", fixef(m)); put("theta", getME(m, "theta"))
    fact("wald_n", length(WALD))
    for (i in seq_along(WALD)) {
        a <- WALD[[i]]
        fact(paste0("wald", i, "_level"), if (is.null(a$level)) 0.95 else a$level)
        fact(paste0("wald", i, "_parm"), if (is.null(a$parm)) character() else a$parm)
        put_ci(paste0("wald", i), do.call(confint, c(list(m, method = "Wald"), a)))
    }
    ## profile(m): the table (numeric columns + .par), splines, bounds, conditions
    cond <- character()
    pr <- withCallingHandlers(profile(m),
        warning = function(w) { cond <<- c(cond, paste("W:", conditionMessage(w))); invokeRestart("muffleWarning") },
        message = function(w) { cond <<- c(cond, paste("M:", conditionMessage(w))); invokeRestart("muffleMessage") })
    fact("profile_conditions", gsub("\n", "\\\\n", cond))
    num <- as.matrix(pr[, names(pr) != ".par"])
    put("prof", num, dim(num)); fact("prof_colnames", colnames(num))
    fact("prof_par", as.character(pr$.par))
    fact("prof_lower", attr(pr, "lower")); fact("prof_upper", attr(pr, "upper"))
    fw <- attr(pr, "forward"); bw <- attr(pr, "backward")
    fact("spline_names", names(fw))
    for (i in seq_along(fw)) {
        put(paste0("fk", i), fw[[i]]$knots); put(paste0("fc", i), coef(fw[[i]]), dim(coef(fw[[i]])))
        if (inherits(bw[[i]], "error")) fact(paste0("bw_error", i), conditionMessage(bw[[i]])) else {
            put(paste0("bk", i), bw[[i]]$knots); put(paste0("bc", i), coef(bw[[i]]), dim(coef(bw[[i]])))
        }
    }
    put_ci("ci_prof", confint(pr))
    put_ci("ci_prof90", confint(pr, level = 0.9))
    put_ci("ci_prof_m", suppressMessages(confint(m)))     # confint.merMod default = profile
    put_ci("ci_prof_parm", suppressMessages(confint(m, parm = c(".sigma", "(Intercept)"), level = 0.9)))
    ## varianceProf / logProf: tables, splines, confint
    for (tr in c("var", "log")) {
        q <- tryCatch(if (tr == "var") varianceProf(pr) else logProf(pr), error = function(e) e)
        if (inherits(q, "error")) { fact(paste0(tr, "_error"), conditionMessage(q)); next }
        num <- as.matrix(q[, names(q) != ".par"])
        put(paste0(tr, "_prof"), num, dim(num)); fact(paste0(tr, "_colnames"), colnames(num))
        fact(paste0(tr, "_par"), as.character(q$.par))
        fw <- attr(q, "forward"); bw <- attr(q, "backward")
        fact(paste0(tr, "_spline_names"), names(fw))
        for (i in seq_along(fw)) {
            put(paste0(tr, "_fc", i), coef(fw[[i]]), dim(coef(fw[[i]])))
            if (inherits(bw[[i]], "error")) fact(paste0(tr, "_bw_error", i), conditionMessage(bw[[i]])) else {
                put(paste0(tr, "_bk", i), bw[[i]]$knots); put(paste0(tr, "_bc", i), coef(bw[[i]]), dim(coef(bw[[i]])))
            }
        }
        put_ci(paste0(tr, "_ci"), confint(q))
    }
    ## bootMer(m, FUN, nsim, seed) and confint(<bootMer>); confint(m, method = "boot")
    FUN0 <- function(x) c(fixef(x), sigma = sigma(x))
    cond <- character()
    bb <- withCallingHandlers(bootMer(m, FUN0, nsim = NSIM, seed = 101),
        warning = function(w) { cond <<- c(cond, paste("W:", conditionMessage(w))); invokeRestart("muffleWarning") })
    fact("boot_nsim", NSIM); fact("boot_conditions", cond)
    put("boot_t0", bb$t0); fact("boot_names", names(bb$t0))
    put("boot_t", bb$t, dim(bb$t)); put("boot_seed", bb$seed, type = "i4")
    for (ty in c("message", "warning", "error")) {
        tb <- attr(bb, "boot.all.msgs")[[paste0("factory-", ty)]]
        fact(paste0("boot_msgs_", ty), names(tb)); fact(paste0("boot_counts_", ty), as.integer(tb))
    }
    for (ty in c("perc", "norm", "basic")) for (lv in c(0.95, 0.9)) {
        nm <- paste0("bootci_", ty, "_", lv * 100)
        cond <- character()
        ci <- withCallingHandlers(confint(bb, type = ty, level = lv),
            warning = function(w) { cond <<- c(cond, conditionMessage(w)); invokeRestart("muffleWarning") })
        put_ci(nm, ci); fact(paste0(nm, "_warnings"), cond)
    }
    cond <- character()
    ci <- withCallingHandlers(confint(m, method = "boot", nsim = NSIM, seed = 202),
        warning = function(w) { cond <<- c(cond, paste("W:", conditionMessage(w))); invokeRestart("muffleWarning") },
        message = function(w) { cond <<- c(cond, paste("M:", conditionMessage(w))); invokeRestart("muffleMessage") })
    put_ci("ci_boot", ci); fact("ci_boot_conditions", gsub("\n", "\\\\n", cond))
    close_case(paste(deparse(cs$form), "REML =", cs$REML))
}
NSIM <- 40L
for (cs in CASES) run_case(cs)

## ---- qchisq (profile()'s cutoff; lme4python/qgamma.py) on random input ------------
## every branch of qchisq_appr (small chi-sq, Wilson-Hilferty incl. p -> 1, small nu)
## and qgamma (AS 91 iteration, its cutoffs, the final Newton step)
open_case("qchisq")
set.seed(20260101)
n <- 3000L
p <- c(runif(n / 2), 10^-runif(n / 4, 0, 12), 1 - 10^-runif(n / 4, 0, 15),
       rep(0.99, 10), 0.95, 0.5, 1e-101, 1 - 1e-15)
df <- c(sample(1:20, n / 2, TRUE), runif(n / 4, 0.01, 50), runif(n / 4, 0.001, 0.5),
        1:10, 1, 3, 2, 4)
put("p", p); put("df", df); put("q", qchisq(p, df))
close_case("qchisq(p, df) on random input")

## ---- splines: interpSpline / backSpline / predict (lme4python/splines.py) ---------
## monotone increasing and decreasing data (backSpline revKnots), 4..40 points,
## unsorted input; predictions inside and outside the knots (NA / extrapolation)
open_case("splines")
set.seed(20260102)
K <- 40L
fact("n", K)
for (k in seq_len(K)) {
    n <- if (k <= 4L) 3L + k else sample(5:40, 1)
    x <- cumsum(runif(n, 0.01, 3)) - 5
    y <- cumsum(rexp(n) * sample(c(1, 0.01), n, TRUE, prob = c(0.9, 0.1)) + 1e-3) - 2
    if (k %% 2 == 0) y <- -y
    o <- sample(n)
    x <- x[o]; y <- y[o]
    put(paste0("x", k), x); put(paste0("y", k), y)
    f <- interpSpline(x, y)
    put(paste0("fk", k), f$knots); put(paste0("fc", k), coef(f), dim(coef(f)))
    b <- backSpline(f)
    put(paste0("bk", k), b$knots); put(paste0("bc", k), coef(b), dim(coef(b)))
    xp <- c(min(x) - 1, sort(runif(20, min(x) - 0.5, max(x) + 0.5)), x[1:2], max(x) + 1)
    yp <- c(range(y) + c(-0.5, 0.5), sort(runif(20, min(y), max(y))), y[1:2], qnorm(c(0.025, 0.975)))
    put(paste0("xp", k), xp); put(paste0("fp", k), predict(f, xp)$y)
    put(paste0("fd", k), predict(f, xp, deriv = 1)$y)
    put(paste0("yp", k), yp); put(paste0("bp", k), predict(b, yp)$y)
}
close_case("interpSpline/backSpline/predict on random monotone data")

## ---- semichol (setVC of us terms; chol, or eigen + LINPACK QR when singular) ------
open_case("semichol")
set.seed(20260103)
mats <- list()
for (r in c(1, -1, 0.3, -0.9999, runif(6, -1, 1))) { S <- diag(1, 2); S[3] <- r; mats <- c(mats, list(S)) }
for (k in 1:6) {                         # 3x3 correlation matrices, some of rank 1 or 2
    v <- matrix(rnorm(3 * (1 + k %% 3)), ncol = 3)
    C <- cov2cor(crossprod(v)); C[lower.tri(C)] <- 0
    mats <- c(mats, list(C))
}
fact("n", length(mats))
for (k in seq_along(mats)) {
    put(paste0("S", k), mats[[k]], dim(mats[[k]]))
    put(paste0("R", k), lme4:::semichol(mats[[k]]), dim(mats[[k]]))
}
close_case("lme4:::semichol on correlation matrices (upper triangle)")
