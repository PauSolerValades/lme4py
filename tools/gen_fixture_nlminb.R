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
    writeLines(c(paste0("# ", header, "; R 4.5.3, lme4 2.0-6; tools/gen_fixture_nlminb.R"),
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
                  control = list(trace = 3, iter.max = 40))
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
        tr$iv[[length(tr$iv) + 1L]] <- e$iv + 0L
        tr$v[[length(tr$v) + 1L]] <- e$v + 0
        val <- b$fn(x)
        tr$x[[length(tr$x) + 1L]] <- x + 0; tr$f <- c(tr$f, val); val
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
