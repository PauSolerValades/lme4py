# Track P1: re-audit of earlier deviations against lme4 2.1-0, from genuine R calls.
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_p1.R
# Out: tests/fixtures/p1/<section>/<case>/ (format D8: manifest.txt + .f8/.i4;
#      facts.txt: key<TAB>v1<TAB>v2..., doubles %.17g, NA as the literal NA).
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)
stopifnot(packageVersion("reformulas") == "0.4.4", packageVersion("Matrix") == "1.7.5",
          getOption("width") == 80L, getOption("digits") == 7L)
OUT <- "tests/fixtures/p1"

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
    writeLines(c(paste0("# ", header, "; lme4 2.1-0, R 4.5.3; tools/gen_fixture_p1.R"),
                 W$manifest), file.path(W$out, "manifest.txt"))
    writeLines(W$facts, file.path(W$out, "facts.txt"))
    cat("wrote", W$out, ":", length(W$manifest), "arrays,", length(W$facts), "facts\n")
}
## a data frame's columns: numeric as f8, factors as 0-based codes (i4) + levels
put_data <- function(d, pre = "data") {
    fact(paste0(pre, "_columns"), names(d))
    for (nm in names(d)) {
        v <- d[[nm]]
        if (is.factor(v)) { put(paste0(pre, "_", nm), as.integer(v) - 1L, type = "i4")
                            fact(paste0(pre, "_levels_", nm), levels(v)) }
        else put(paste0(pre, "_", nm), v)
    }
}
## conditions of evaluating expr: value or error, warnings in order
cond_eval <- function(key, expr) {
    cond <- character()
    v <- tryCatch(withCallingHandlers(eval(expr, parent.frame()),
        warning = function(w) { cond <<- c(cond, conditionMessage(w)); invokeRestart("muffleWarning") }),
        error = function(e) e)
    fact(paste0(key, "_warnings"), gsub("\n", "\\\\n", cond))
    if (inherits(v, "error")) { fact(paste0(key, "_error"), conditionMessage(v)); NULL } else v
}

## ---- 1. predict(newdata) for GLMMs: non-default links, Gamma / gaussian, eta clamps ------
set.seed(1201)
n <- 200; g <- factor(rep(1:20, each = 10)); x <- rep(seq(-2, 2, length.out = 10), 20)
b <- rnorm(20, sd = 0.5)
dbin <- data.frame(y = rbinom(n, 1, plogis(-0.5 + 1.5 * x + b[g])), x = x, g = g)
dpois <- data.frame(y = rpois(n, exp(0.5 + 0.8 * x + b[g])), x = x, g = g)
ndx <- data.frame(x = c(-60, -30, -25, -20, -8, 0, 1.5, 8, 20, 25, 30, 60),
                  g = factor(c(1, 2, 3, 99, 1, 2, 3, 4, 5, 6, 99, 7)))
PRED <- list(
    bin_logit = list(quote(glmer(y ~ x + (1 | g), dbin, binomial)), "dbin", "ndx"),
    bin_probit = list(quote(glmer(y ~ x + (1 | g), dbin, binomial(link = "probit"))), "dbin", "ndx"),
    bin_cauchit = list(quote(glmer(y ~ x + (1 | g), dbin, binomial(link = "cauchit"))), "dbin", "ndx"),
    pois_log = list(quote(glmer(y ~ x + (1 | g), dpois, poisson)), "dpois", "ndx"),
    cbpp_log = list(quote(glmer(cbind(incidence, size - incidence) ~ period + (1 | herd), cbpp,
                                binomial(link = "log"))), "cbpp", "ndcbpp"),
    ss_gamma = list(quote(glmer(Reaction ~ Days + (Days | Subject), sleepstudy, Gamma)),
                    "sleepstudy", "ndss"),
    ss_gamma_log = list(quote(glmer(Reaction ~ Days + (Days | Subject), sleepstudy,
                                    Gamma(link = "log"))), "sleepstudy", "ndss"),
    ss_gauss_log = list(quote(glmer(Reaction ~ Days + (Days | Subject), sleepstudy,
                                    gaussian(link = "log"))), "sleepstudy", "ndss"),
    ss_gauss_inv = list(quote(glmer(Reaction ~ Days + (Days | Subject), sleepstudy,
                                    gaussian(link = "inverse"))), "sleepstudy", "ndss"))
ndcbpp <- data.frame(period = factor(c(1, 2, 3, 4, 1), levels = 1:4),
                     herd = factor(c(1, 5, 9, 99, 15)))
ndss <- data.frame(Days = c(0, 3, 9, 20, 5), Subject = factor(c(308, 331, 372, 999, 350)))
for (nm in names(PRED)) {
    cs <- PRED[[nm]]
    open_case(file.path("predict", nm))
    fact("call", deparse(cs[[1]])); fact("data", cs[[2]]); fact("newdata", cs[[3]])
    if (startsWith(cs[[2]], "d")) put_data(get(cs[[2]]))
    nd <- get(cs[[3]]); put_data(nd, "nd")
    m <- suppressMessages(suppressWarnings(eval(cs[[1]])))
    put("fixef", fixef(m)); put("theta", getME(m, "theta"))
    put("fitted", fitted(m))
    for (ty in c("link", "response")) {
        put(paste0("nd_", ty), predict(m, newdata = nd, type = ty, allow.new.levels = TRUE))
        put(paste0("nd_nore_", ty), predict(m, newdata = nd, type = ty, re.form = NA))
    }
    v <- cond_eval("nd_newlev", quote(predict(m, newdata = nd)))      # R's error for level 99
    close_case(deparse(cs[[1]]))
}

## ---- 2. R's errors / results for "cannot do" items ------------------------------------------
open_case("errors")
## glmerControl(restart_edge = TRUE) with nAGQ = 0: optimizeGlmer stops
v <- cond_eval("restart_edge", quote(glmer(cbind(incidence, size - incidence) ~ period + (1 | herd),
                                           cbpp, binomial, nAGQ = 0,
                                           control = glmerControl(restart_edge = TRUE))))
## links lme4 evaluates through R closures (no C++ class): R fits them (ESCALATION_P1)
for (nm in c("cloglog", "sqrt", "invgauss")) {
    ex <- switch(nm,
        cloglog = quote(glmer(cbind(incidence, size - incidence) ~ period + (1 | herd), cbpp,
                              binomial(link = "cloglog"))),
        sqrt = quote(glmer(TICKS ~ YEAR + (1 | BROOD), grouseticks, poisson(link = "sqrt"))),
        invgauss = quote(glmer(Reaction ~ Days + (Days | Subject), sleepstudy, inverse.gaussian)))
    m <- suppressMessages(cond_eval(nm, ex))
    put(paste0(nm, "_fixef"), fixef(m)); put(paste0(nm, "_theta"), getME(m, "theta"))
}
close_case("R's errors and closure-link fits")
