# Track Z1: GLMM inference fixtures (profile, confint profile/boot, bootMer, refit with
# a new response) from genuine R lme4 2.0-6 calls.
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_glmm_inference.R
# Out: tests/fixtures/glmm_inference/<case>/ (format D8: manifest.txt + .f8/.i4;
#      facts.txt: key<TAB>v1<TAB>v2..., doubles %.17g, NA as the literal NA,
#      newlines in condition messages escaped as \n).
# Data: lme4's cbpp, grouseticks, sleepstudy and MASS's epil, i.e. the data the Python
#      tests read from tests/fixtures/glmer_opt, glmer_nb and tests/data/sleepstudy.csv.
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md); library(splines)
data(epil, package = "MASS")
stopifnot(packageVersion("lme4") == "2.1.0", packageVersion("Matrix") == "1.7.5",
          packageVersion("boot") == "1.3.32", packageVersion("MASS") == "7.3.65")
OUT <- "tests/fixtures/glmm_inference"
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)

## ---- writers (as tools/gen_fixture_confint.R) ---------------------------------------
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
    v <- gsub("\n", "\\\\n", fmt(v)); stopifnot(!grepl("\t", v))
    W$facts <- c(W$facts, paste(c(key, v), collapse = "\t"))
}
close_case <- function(header) {
    writeLines(c(paste0("# ", header, "; lme4 2.1-0, R 4.5.3; tools/gen_fixture_glmm_inference.R"),
                 W$manifest), file.path(W$out, "manifest.txt"))
    writeLines(W$facts, file.path(W$out, "facts.txt"))
    cat("wrote", W$out, ":", length(W$manifest), "arrays,", length(W$facts), "facts\n")
}
put_ci <- function(name, ci) {
    put(name, ci, dim(ci))
    fact(paste0(name, "_rownames"), rownames(ci))
    fact(paste0(name, "_colnames"), colnames(ci))
}
## run expr: value, conditions in order ("W: ..."/"M: ..."), error message, console text
capt <- function(expr) {
    cond <- character(); err <- NULL; val <- NULL
    out <- capture.output(val <- tryCatch(withCallingHandlers(expr,
        warning = function(w) { cond <<- c(cond, paste("W:", conditionMessage(w))); invokeRestart("muffleWarning") },
        message = function(w) { cond <<- c(cond, paste("M:", conditionMessage(w))); invokeRestart("muffleMessage") }),
        error = function(e) { err <<- conditionMessage(e); NULL }))
    list(value = val, cond = cond, error = err, output = out)
}
put_capt <- function(name, r) {
    fact(paste0(name, "_conditions"), r$cond)
    fact(paste0(name, "_error"), if (is.null(r$error)) character() else r$error)
    fact(paste0(name, "_output"), r$output)
}

## ---- recorded quantities --------------------------------------------------------------
put_fit <- function(pre, m) {
    put(paste0(pre, "fixef"), fixef(m)); fact(paste0(pre, "fixef_names"), names(fixef(m)))
    put(paste0(pre, "theta"), getME(m, "theta")); put(paste0(pre, "beta"), getME(m, "beta"))
    put(paste0(pre, "optval"), m@optinfo$val)
    put(paste0(pre, "logLik"), logLik(m)); put(paste0(pre, "deviance"), deviance(m))
    put(paste0(pre, "u"), getME(m, "u"))
    fact(paste0(pre, "feval"), m@optinfo$feval)
    fact(paste0(pre, "lme4_messages"), m@optinfo$conv$lme4$messages)
}
## getME(m, "devfun"): a fresh devfun; two calls (at the optimum, then at 1.1 * it)
put_devfun <- function(m) {
    d <- getME(m, "devfun"); par <- m@optinfo$val
    put("devfun_par", par); put("devfun_val", c(d(par), d(1.1 * par)))
}
put_profile <- function(pre, r, splines = FALSE) {
    put_capt(pre, r)
    pr <- r$value
    if (is.null(pr)) return(invisible())
    num <- as.matrix(pr[, names(pr) != ".par"])
    put(pre, num, dim(num)); fact(paste0(pre, "_colnames"), colnames(num))
    fact(paste0(pre, "_par"), as.character(pr$.par))
    fact(paste0(pre, "_lower"), attr(pr, "lower")); fact(paste0(pre, "_upper"), attr(pr, "upper"))
    fw <- attr(pr, "forward"); bw <- attr(pr, "backward")
    fact(paste0(pre, "_spline_names"), names(fw))
    if (splines) for (i in seq_along(fw)) {
        put(paste0(pre, "_fk", i), fw[[i]]$knots)
        put(paste0(pre, "_fc", i), coef(fw[[i]]), dim(coef(fw[[i]])))
        if (inherits(bw[[i]], "error")) fact(paste0(pre, "_bw_error", i), conditionMessage(bw[[i]])) else {
            put(paste0(pre, "_bk", i), bw[[i]]$knots)
            put(paste0(pre, "_bc", i), coef(bw[[i]]), dim(coef(bw[[i]])))
        }
    }
    put_ci(paste0(pre, "_ci"), confint(pr))
}
FUN0 <- function(x) c(fixef(x), getME(x, "theta"))
put_boot <- function(pre, r) {
    put_capt(pre, r)
    bb <- r$value
    fact(paste0(pre, "_nsim"), bb$R)
    put(paste0(pre, "_t0"), bb$t0); fact(paste0(pre, "_names"), names(bb$t0))
    put(paste0(pre, "_t"), bb$t, dim(bb$t)); put(paste0(pre, "_seed"), bb$seed, type = "i4")
    fact(paste0(pre, "_mle_beta"), bb$mle$beta); fact(paste0(pre, "_mle_theta"), bb$mle$theta)
    for (ty in c("message", "warning", "error")) {
        tb <- attr(bb, "boot.all.msgs")[[paste0("factory-", ty)]]
        fact(paste0(pre, "_msgs_", ty), names(tb)); fact(paste0(pre, "_counts_", ty), as.integer(tb))
    }
    for (ty in c("perc", "norm", "basic")) {
        q <- capt(confint(bb, type = ty))
        put_ci(paste0(pre, "_ci_", ty), q$value); fact(paste0(pre, "_ci_", ty, "_conditions"), q$cond)
    }
}
put_refit <- function(pre, m, seed) {
    s <- simulate(m, seed = seed)
    y <- s[[1]]
    put(paste0(pre, "_sim"), y, if (is.matrix(y)) dim(y) else length(y))
    r <- capt(refit(m, s))
    put_capt(pre, r)
    put_fit(paste0(pre, "_"), r$value)
}
put_ci_boot <- function(pre, m, nsim, seed, types = c("perc", "basic", "norm")) {
    for (ty in types) {
        r <- capt(confint(m, method = "boot", nsim = nsim, seed = seed, boot.type = ty))
        put_capt(paste0(pre, "_", ty), r)
        if (!is.null(r$value)) put_ci(paste0(pre, "_", ty), r$value)
    }
}

## ---- cases ----------------------------------------------------------------------------
CBPP <- cbind(incidence, size - incidence) ~ period + (1 | herd)

open_case("cbpp_nAGQ1")
m <- glmer(CBPP, cbpp, family = binomial)
put_fit("fit_", m)
put_boot("boot", capt(bootMer(m, FUN0, nsim = 20, seed = 101)))
put_boot("bootu", capt(bootMer(m, FUN0, nsim = 5, seed = 102, use.u = TRUE)))
put_ci_boot("ci_boot", m, nsim = 10, seed = 202)
put_refit("refit", m, seed = 7)
## profiles last: R's GLMM devfun2 (getME(m, "devfun")) writes into m's own Lambdat
## (shared, not copied), so after profile() m's b / simulate(use.u = TRUE) change (Z1 notes)
put_profile("prof", capt(profile(m)), splines = TRUE)
pr <- profile(m, which = "theta_")
put_profile("var_prof", capt(varianceProf(pr)))
put_profile("log_prof", capt(logProf(pr)))
put_profile("prof_beta", capt(profile(m, which = "beta_", alphamax = 0.05, maxpts = 8)))
put_profile("prof_theta", capt(profile(m, which = "theta_", delta = 0.3)))
put_profile("prof_names", capt(profile(m, which = c("period3", ".sig01"))))
r <- capt(confint(m)); put_capt("ci_prof_m", r); put_ci("ci_prof_m", r$value)
r <- capt(confint(m, parm = "beta_", level = 0.9)); put_capt("ci_prof_parm", r); put_ci("ci_prof_parm", r$value)
put_devfun(m)                 # last: it writes into m's Lambdat, as profile() does
close_case(deparse(CBPP))

open_case("grouseticks")
GT <- TICKS ~ YEAR + (1 | BROOD)
m <- glmer(GT, grouseticks, family = poisson)
put_fit("fit_", m)
put_boot("boot", capt(bootMer(m, FUN0, nsim = 20, seed = 101)))
put_ci_boot("ci_boot", m, nsim = 10, seed = 202)
put_refit("refit", m, seed = 7)
put_profile("prof", capt(profile(m)), splines = TRUE)
r <- capt(confint(m)); put_capt("ci_prof_m", r); put_ci("ci_prof_m", r$value)
close_case(deparse(GT))

open_case("cbpp_nAGQ0")
m <- glmer(CBPP, cbpp, family = binomial, nAGQ = 0)
put_fit("fit_", m)
put_profile("prof", capt(profile(m)))
put_capt("ci_prof_m", capt(confint(m)))
put_boot("boot", capt(bootMer(m, FUN0, nsim = 10, seed = 101)))
put_ci_boot("ci_boot", m, nsim = 10, seed = 202, types = "perc")
put_refit("refit", m, seed = 7)
put_devfun(m)
close_case(paste(deparse(CBPP), "nAGQ = 0"))

open_case("cbpp_nAGQ2")
m <- glmer(CBPP, cbpp, family = binomial, nAGQ = 2)
put_fit("fit_", m)
put_boot("boot", capt(bootMer(m, FUN0, nsim = 3, seed = 101)))
put_refit("refit", m, seed = 7)
put_profile("prof", capt(profile(m, which = c(".sig01", "period4"))))
close_case(paste(deparse(CBPP), "nAGQ = 2"))

open_case("cbpp_weights")
CW <- incidence / size ~ period + (1 | herd)
m <- glmer(CW, cbpp, family = binomial, weights = size)
put_fit("fit_", m)
put_boot("boot", capt(bootMer(m, FUN0, nsim = 5, seed = 101, use.u = TRUE)))
put_refit("refit", m, seed = 7)
close_case(paste(deparse(CW), "weights = size"))

open_case("epil_nb")
EP <- y ~ trt + V4 + (1 | subject)
m <- glmer.nb(EP, data = epil)
put_fit("fit_", m)
put_boot("boot", capt(bootMer(m, FUN0, nsim = 5, seed = 101)))
put_refit("refit", m, seed = 7)
put_profile("prof", capt(profile(m, which = "theta_")))
close_case(paste("glmer.nb", deparse(EP)))

open_case("sleep_gamma")
m <- glmer(Reaction ~ Days + (Days | Subject), sleepstudy, family = Gamma)
put_profile("prof", capt(profile(m)))
close_case("Reaction ~ Days + (Days | Subject), Gamma")

## ---- R's RNG and var() pieces bootMer depends on ------------------------------------
## rpois for mu >= 10 (Step Q uses Step S's uniform; repeated mu takes the cached path);
## var(): cov.c's LDOUBLE mean and LDOUBLE deviations (xx[k] - xxm, xxm long double)
open_case("rng_var")
set.seed(20260301)
mu <- c(runif(2000, 10, 60), rep(c(10.5, 25, 80), each = 200), runif(500, 0, 10))
put("rpois_mu", mu)
set.seed(11); put("rpois", rpois(length(mu), mu))
nv <- sample(2:40, 400, TRUE)
x <- unlist(lapply(nv, function(k) rnorm(k, runif(1, -100, 100), 10^runif(1, -6, 2))))
put("var_n", nv, type = "i4"); put("var_x", x)
put("var", vapply(split(x, rep(seq_along(nv), nv)), var, 0))
close_case("rpois(n, mu) and var(x) on random input")
