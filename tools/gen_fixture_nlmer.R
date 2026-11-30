# Track N1: genuine R lme4 2.1-0 nlmer() fixtures (DESIGN D8, D39).
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_nlmer.R
#
# 1. models/: R 4.5.3's ten selfStart model functions (value + "gradient") on a grid.
# 2. <case>/: every devfun call of a genuine nlmer() fit (traced with base::trace(),
#    nothing lme4 computes is replaced; the traced fit must be identical() to an
#    untraced one), the construction state (devFunOnly = TRUE), the fit, conditions.
# 3. errors/: R's error messages (and the devfun calls made before an error).
#
# How the devfun calls are traced: trace("nlmer", at = ...) wraps the local `devfun`
# right after each `devfun <- mkdevfun(...)` with a recorder that calls the ORIGINAL
# devfun (environment(recorder) is the devfun's own environment, as optwrap's
# Nelder_Mead `adj` branch and mkMerMod read it); phases from trace() on optwrap,
# deriv12 and optwrap's final `fn(opt$par)` statement.
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)

root <- "tests/fixtures/nlmer"
unlink(root, recursive = TRUE); dir.create(root, recursive = TRUE)

manifest <- character()
put <- function(out, name, v, dtype, dims = length(v)) {
    f <- file.path(out, paste0(name, ".", dtype))
    if (dtype == "f8") { v <- as.double(v); writeBin(v, f, size = 8, endian = "little") }
    else               { v <- as.integer(v); writeBin(v, f, size = 4, endian = "little") }
    back <- readBin(f, if (dtype == "f8") "double" else "integer",
                    n = length(v), size = if (dtype == "f8") 8 else 4, endian = "little")
    stopifnot(identical(back, v), file.size(f) == length(v) * (if (dtype == "f8") 8 else 4))
    manifest <<- c(manifest, paste(name, dtype, paste(dims, collapse = " ")))
}
putcsc <- function(out, name, M) {
    M <- as(M, "dgCMatrix")
    put(out, paste0(name, ".x"), M@x, "f8"); put(out, paste0(name, ".i"), M@i, "i4")
    put(out, paste0(name, ".p"), M@p, "i4")
    manifest <<- c(manifest, paste(name, "csc", nrow(M), ncol(M)))
}
putvec <- function(out, name, v) put(out, name, v, "f8")
putmat <- function(out, name, M) put(out, name, M, "f8", dim(M))
esc <- function(s) gsub("\n", "\\\\n", s)
write_manifest <- function(out, head, start) {
    writeLines(c(head, manifest[(start + 1):length(manifest)]), file.path(out, "manifest.txt"))
}

## ---- 1. selfStart models on a grid ------------------------------------------------
out <- file.path(root, "models"); dir.create(out); mstart <- length(manifest)
set.seed(20261130)
n <- 200
grid <- list(
    SSasymp    = list(input = runif(n, 0, 30), Asym = runif(n, 50, 150), R0 = runif(n, -10, 10),
                      lrc = runif(n, -5, 1)),
    SSasympOff = list(input = runif(n, 0, 1000), Asym = runif(n, 10, 50), lrc = runif(n, -6, -2),
                      c0 = runif(n, 0, 100)),
    SSasympOrig = list(input = runif(n, 0, 1000), Asym = runif(n, 10, 50), lrc = runif(n, -7, -2)),
    SSbiexp    = list(input = runif(n, 0, 8), A1 = runif(n, 0, 5), lrc1 = runif(n, -1, 2),
                      A2 = runif(n, 0, 2), lrc2 = runif(n, -3, 0)),
    SSfol      = list(Dose = runif(n, 3, 6), input = runif(n, 0, 25), lKe = runif(n, -3.5, -1.5),
                      lKa = runif(n, -1, 2), lCl = runif(n, -4, -2.5)),
    SSfpl      = list(input = runif(n, -3, 3), A = runif(n, -1, 1), B = runif(n, 1, 3),
                      xmid = runif(n, -1, 2), scal = runif(n, 0.3, 2)),
    SSgompertz = list(x = runif(n, 0, 10), Asym = runif(n, 1, 10), b2 = runif(n, 0.5, 5),
                      b3 = runif(n, 0.3, 0.95)),
    SSlogis    = list(input = runif(n, 0, 1600), Asym = runif(n, 100, 300), xmid = runif(n, 500, 900),
                      scal = runif(n, 200, 500)),
    SSmicmen   = list(input = runif(n, 0, 1.2), Vm = runif(n, 100, 250), K = runif(n, 0.01, 0.2)),
    SSweibull  = list(x = runif(n, 0, 20), Asym = runif(n, 100, 200), Drop = runif(n, 50, 150),
                      lrc = runif(n, -6, -1), pwr = runif(n, 1, 4)))
## edge rows: input 0 (log(0) in SSweibull), exp overflow / underflow
grid$SSweibull$x[1:2] <- 0
grid$SSlogis$scal[1:2] <- c(1e-3, -1e-3)
grid$SSasymp$lrc[1] <- 8
grid$SSgompertz$b3[1] <- 1
txt <- character()
for (nm in names(grid)) {
    g <- grid[[nm]]
    a <- names(g)
    for (k in seq_along(a)) putvec(out, paste0(nm, "_", a[k]), g[[k]])
    ## a call with the parameter arguments as names, as nlmer evaluates it
    val <- eval(as.call(c(as.name(nm), lapply(a, as.name))), g)
    gr <- attr(val, "gradient")
    putvec(out, paste0(nm, "_value"), as.vector(val))
    putmat(out, paste0(nm, "_gradient"), unname(gr))
    txt <- c(txt, paste0(nm, "\t", paste(colnames(gr), collapse = "\t")),
             paste0(nm, "_formals\t", paste(names(formals(get(nm))), collapse = "\t")),
             paste0(nm, "_pnames\t", paste(attr(get(nm), "pnames"), collapse = "\t")))
}
writeLines(txt, file.path(out, "facts.txt"))
write_manifest(out, "# R 4.5.3 selfStart models: <model>_<arg>, _value, _gradient (n x k)", mstart)

## ---- tracing --------------------------------------------------------------------
ns <- asNamespace("lme4")
PHASES <- c(init = 0L, opt1 = 1L, opt2 = 2L, deriv = 3L, reset = 4L)
tr <- new.env()
setPhase <- function(p) tr$phase <- PHASES[[p]]
tr$rec <- function(par, d) {
    tr$par[[length(tr$par) + 1L]] <- par[seq_along(par)]   # a copy without arithmetic
    tr$dev <- c(tr$dev, d)
    tr$ph <- c(tr$ph, tr$phase)
}
wrap_devfun <- function(devfun) {
    rho <- environment(devfun)
    rho$.orig_devfun <- devfun
    rho$.tr <- tr
    ff <- function(par) { d <- .orig_devfun(par); .tr$rec(par, d); d }
    environment(ff) <- rho
    ff
}
stepOf <- function(b, expr) {
    i <- which(vapply(as.list(b), function(e) identical(e, expr), NA))
    stopifnot(length(i) == 1L)
    i
}
B <- body(ns$nlmer)
at1 <- stepOf(B, quote(devfun <- mkdevfun(rho, 0L, verbose = verbose, control = control))) + 1L
iIf <- stepOf(B, B[[which(vapply(as.list(B), function(e)
    is.call(e) && identical(e[[1]], as.name("if")) && identical(e[[2]], quote(nAGQ > 0L)), NA))]])
at2 <- stepOf(B[[iIf]][[3]], quote(devfun <- mkdevfun(rho, nAGQ, verbose = verbose,
                                                      control = control))) + 1L
at_reset <- stepOf(body(ns$optwrap), quote(if (!use.last.params) { fn(opt$par) }))
install_traces <- function() {
    trace("nlmer", where = ns, print = FALSE, at = list(at1, c(iIf, 3L, at2)),
          tracer = quote({ devfun <- wrap_devfun(devfun); setPhase("init") }))
    ## one trace() per function (a second one replaces the first): entry and reset step
    trace("optwrap", where = ns, print = FALSE, at = c(2L, at_reset), tracer = quote(
        if (!exists(".n1_in", inherits = FALSE)) {
            .n1_in <- TRUE
            setPhase(if (tr$stage == 0L) "opt1" else "opt2"); tr$stage <- tr$stage + 1L
        } else setPhase("reset")))
    trace("deriv12", where = ns, print = FALSE, tracer = quote(setPhase("deriv")))
}
remove_traces <- function() for (f in c("nlmer", "optwrap", "deriv12")) untrace(f, where = ns)
reset_tr <- function() { tr$stage <- 0L; tr$par <- list(); tr$dev <- numeric(); tr$ph <- integer() }
put_trace <- function(out) {
    put(out, "trace_par", if (length(tr$par)) unlist(tr$par) else numeric(0), "f8")
    put(out, "trace_npar", vapply(tr$par, length, 1L), "i4")
    put(out, "trace_deviance", tr$dev, "f8")
    put(out, "trace_phase", tr$ph, "i4")
}

## data columns: numeric as f8, factors as 0-based codes + levels (+ ordered flag)
dump_data <- function(out, data) {
    lev <- character()
    for (nm in names(data)) {
        v <- data[[nm]]
        if (is.factor(v)) {
            put(out, paste0("data_", nm, "_code"), as.integer(v) - 1L, "i4")
            lev <- c(lev, paste0(nm, "\t", is.ordered(v), "\t", paste(levels(v), collapse = "\t")))
        } else putvec(out, paste0("data_", nm), as.double(v))
    }
    writeLines(lev, file.path(out, "data_levels.txt"))
}
dump_pp <- function(out, pre, pp) {
    putmat(out, paste0(pre, "X"), pp$X)
    for (f in c("Lambdat", "LamtUt", "Ut", "Zt")) putcsc(out, paste0(pre, f), pp[[f]])
    put(out, paste0(pre, "Lind"), pp$Lind, "i4")
    for (f in c("RZX", "V", "VtV")) putmat(out, paste0(pre, f), pp[[f]])
    for (f in c("Utr", "Vtr", "Xwts", "beta0", "delb", "delu", "theta", "u0"))
        putvec(out, paste0(pre, f), pp[[f]])
}
dump_resp <- function(out, pre, resp) {
    for (f in c("y", "weights", "offset", "mu", "sqrtXwt", "sqrtrwt", "wtres", "gam"))
        putvec(out, paste0(pre, f), resp[[f]])
}

## one nlmer() call (a do.call() argument list, as R's formula must be a value: D39)
run_case <- function(tag, args, data_name) {
    out <- file.path(root, tag); dir.create(out, recursive = TRUE)
    mstart <- length(manifest)
    m0 <- suppressWarnings(do.call(nlmer, args))
    dump_data(out, args[[2]])
    reset_tr(); install_traces()
    warns <- character()
    m <- withCallingHandlers(do.call(ns$nlmer, args), warning = function(w) {
        warns <<- c(warns, conditionMessage(w)); invokeRestart("muffleWarning") })
    remove_traces()
    stopifnot(length(tr$dev) > 0L, identical(fixef(m), fixef(m0)), identical(m@theta, m0@theta),
              identical(m@u, m0@u), identical(m@devcomp, m0@devcomp),
              identical(m@optinfo$feval, m0@optinfo$feval))
    put_trace(out)
    ## construction state: the stage-1 devfun before its first call
    dv <- do.call(nlmer, c(args[names(args) != "nAGQ"], list(devFunOnly = TRUE, nAGQ = 0L)))
    rho <- environment(dv)
    dump_pp(out, "init_pp_", rho$pp); dump_resp(out, "init_resp_", rho$resp)
    ## the fit
    oi <- m@optinfo
    put(out, "fixef", fixef(m), "f8"); put(out, "beta", m@beta, "f8")
    put(out, "theta", m@theta, "f8"); put(out, "u", m@u, "f8")
    put(out, "b", as.vector(getME(m, "b")), "f8")
    put(out, "sigma", sigma(m), "f8"); put(out, "logLik", as.numeric(logLik(m)), "f8")
    put(out, "deviance", deviance(m), "f8")
    put(out, "devcomp_cmp", m@devcomp$cmp, "f8")
    put(out, "devcomp_dims", m@devcomp$dims, "f8")     # integer with NA: as double
    put(out, "resp_mu", m@resp$mu, "f8"); put(out, "resp_wrss", m@resp$wrss(), "f8")
    put(out, "optinfo_feval", oi$feval, "i4"); put(out, "optinfo_val", oi$val, "f8")
    put(out, "optinfo_conv_opt", oi$conv$opt, "i4")
    if (!is.null(oi$derivs)) {
        putvec(out, "optinfo_gradient", oi$derivs$gradient)
        putmat(out, "optinfo_Hessian", oi$derivs$Hessian)
    }
    facts <- c(paste0("formula\t", paste(deparse(args[[1]]), collapse = " ")),
               paste0("data\t", data_name),
               paste0("start\t", paste(names(unlist(args$start)), unlist(args$start), sep = "=", collapse = "\t")),
               paste0("fixef_names\t", paste(names(fixef(m)), collapse = "\t")),
               paste0("resp_pnames\t", paste(m@resp$pnames, collapse = "\t")),
               paste0("cmp_names\t", paste(names(m@devcomp$cmp), collapse = "\t")),
               paste0("dims_names\t", paste(names(m@devcomp$dims), collapse = "\t")),
               paste0("optimizer\t", paste(oi$optimizer, collapse = "\t")),
               paste0("optinfo_message\t", esc(oi$message)),
               paste0("optinfo_warnings\t", paste(esc(unlist(oi$warnings)), collapse = "\t")),
               paste0("warnings\t", paste(esc(warns), collapse = "\t")),
               paste0("isNLMM\t", isNLMM(m)), paste0("class\t", class(m)))
    writeLines(facts, file.path(out, "facts.txt"))
    write_manifest(out, c(paste0("# nlmer fixture: ", tag),
                          paste0("# trace_phase codes: ",
                                 paste(PHASES, names(PHASES), sep = "=", collapse = " "))),
                   mstart)
    cat(tag, ": calls", length(tr$dev), " feval", oi$feval, "\n")
}

O.start <- c(Asym = 200, xmid = 725, scal = 350)
Th.start <- c(lKe = -2.5, lKa = 0.5, lCl = -3)
## lme4's own tests: tests/nlmer.R (nm1..nm5) and tests/nlmer-conv.R (nm2 without parens)
run_case("orange_Asym", list(circumference ~ SSlogis(age, Asym, xmid, scal) ~ (Asym | Tree),
                             Orange, start = O.start), "Orange")
run_case("orange_Asym_xmid", list(circumference ~ SSlogis(age, Asym, xmid, scal) ~ Asym + xmid | Tree,
                                  Orange, start = O.start), "Orange")
run_case("orange_nAGQ0", list(circumference ~ SSlogis(age, Asym, xmid, scal) ~ Asym | Tree,
                              Orange, start = O.start, nAGQ = 0L), "Orange")
run_case("orange_bobyqa", list(circumference ~ SSlogis(age, Asym, xmid, scal) ~ Asym | Tree,
                               Orange, start = O.start,
                               control = nlmerControl(optimizer = "bobyqa")), "Orange")
run_case("orange_startlist", list(circumference ~ SSlogis(age, Asym, xmid, scal) ~ Asym | Tree,
                                  Orange, start = list(nlpars = O.start)), "Orange")
run_case("theoph_nm2", list(conc ~ SSfol(Dose, Time, lKe, lKa, lCl) ~ (lKe + lKa + lCl | Subject),
                            Theoph, start = Th.start, control = nlmerControl(tolPwrss = 1e-8)), "Theoph")
run_case("theoph_nm3", list(conc ~ SSfol(Dose, Time, lKe, lKa, lCl) ~
                                (lKe | Subject) + (lKa | Subject) + (lCl | Subject),
                            Theoph, start = Th.start), "Theoph")
run_case("theoph_nm4", list(conc ~ SSfol(Dose, Time, lKe, lKa, lCl) ~ (lKa + lCl | Subject),
                            Theoph, start = Th.start, control = nlmerControl(tolPwrss = 1e-8)), "Theoph")
run_case("theoph_nm5", list(conc ~ SSfol(Dose, Time, lKe, lKa, lCl) ~ (lKa | Subject) + (lCl | Subject),
                            Theoph, start = Th.start, control = nlmerControl(tolPwrss = 1e-8)), "Theoph")
run_case("theoph_conv_nm2", list(conc ~ SSfol(Dose, Time, lKe, lKa, lCl) ~ lKe + lKa + lCl | Subject,
                                 Theoph, start = Th.start), "Theoph")
## data arguments: an NA response row (na.omit) and subset (an expression); prior weights
## make R's PRSS fail ("step factor ..."): an error case below
O.na <- Orange; O.na$circumference[3] <- NA
run_case("orange_na_subset", list(circumference ~ SSlogis(age, Asym, xmid, scal) ~ Asym | Tree,
                                  O.na, start = O.start, subset = quote(age > 118)), "O.na")
## other selfStart models on datasets R ships
run_case("loblolly_SSasymp", list(height ~ SSasymp(age, Asym, R0, lrc) ~ Asym | Seed, Loblolly,
                                  start = c(Asym = 103, R0 = -8.5, lrc = -3.3)), "Loblolly")
run_case("puromycin_SSmicmen", list(rate ~ SSmicmen(conc, Vm, K) ~ Vm | state, Puromycin,
                                    start = c(Vm = 200, K = 0.05)), "Puromycin")
run_case("co2_SSasympOff", list(uptake ~ SSasympOff(conc, Asym, lrc, c0) ~ Asym | Plant, CO2,
                                start = c(Asym = 32, lrc = -4.6, c0 = 43)), "CO2")
run_case("co2_SSasympOrig", list(uptake ~ SSasympOrig(conc, Asym, lrc) ~ Asym | Plant, CO2,
                                 start = c(Asym = 32, lrc = -4.6)), "CO2")
run_case("indometh_SSbiexp", list(conc ~ SSbiexp(time, A1, lrc1, A2, lrc2) ~ A1 + A2 | Subject,
                                  Indometh, start = c(A1 = 2.8, lrc1 = 0.8, A2 = 0.6, lrc2 = -1.3)),
         "Indometh")
run_case("dnase_SSfpl", list(density ~ SSfpl(log(conc), A, B, xmid, scal) ~ xmid | Run, DNase,
                             start = c(A = -0.0079, B = 2.37, xmid = 1.5, scal = 1.04)), "DNase")
run_case("chickweight_SSlogis", list(weight ~ SSlogis(Time, Asym, xmid, scal) ~ Asym | Chick,
                                     ChickWeight, start = c(Asym = 937, xmid = 35, scal = 11)),
         "ChickWeight")
## a custom model from deriv() (the Python test writes the same arithmetic)
logist <- deriv(~ Asym/(1 + exp(-(input - xmid)/scal)), c("Asym", "xmid", "scal"),
                function(input, Asym, xmid, scal) {})
run_case("orange_deriv", list(circumference ~ logist(age, Asym, xmid, scal) ~ Asym | Tree,
                              Orange, start = O.start), "Orange")

## verbose = 4: the core's PRSS lines (Rprintf; captured with capture.output)
out <- file.path(root, "verbose"); dir.create(out)
txt <- capture.output(m <- do.call(nlmer, list(circumference ~ SSlogis(age, Asym, xmid, scal) ~ Asym | Tree,
                                               Orange, start = O.start, nAGQ = 0L, verbose = 4L)))
writeLines(txt, file.path(out, "orange_nAGQ0_verbose4.txt"))

## ---- 3. errors ----------------------------------------------------------------------
out <- file.path(root, "errors"); dir.create(out); mstart <- length(manifest)
err_txt <- character()
run_error <- function(tag, args, traced = FALSE) {
    if (traced) { reset_tr(); install_traces() }
    msg <- tryCatch({ do.call(if (traced) ns$nlmer else nlmer, args); NA_character_ },
                    error = function(e) conditionMessage(e))
    if (traced) {
        remove_traces()
        tdir <- file.path(out, tag); dir.create(tdir); ts <- length(manifest)
        dump_data(tdir, args[[2]]); put_trace(tdir)
        write_manifest(tdir, paste0("# devfun calls before R's error: ", tag), ts)
    }
    stopifnot(!is.na(msg))
    err_txt <<- c(err_txt, paste0(tag, "\t", esc(msg)))
}
f1 <- circumference ~ SSlogis(age, Asym, xmid, scal) ~ Asym | Tree
run_error("nAGQ2", list(f1, Orange, start = O.start, nAGQ = 2L), traced = TRUE)
run_error("nAGQ2_vector", list(circumference ~ SSlogis(age, Asym, xmid, scal) ~ Asym + xmid | Tree,
                               Orange, start = O.start, nAGQ = 2L), traced = TRUE)
run_error("weights_step_factor", list(f1, O.na, start = O.start,
                                     weights = rep(c(1, 2, 0.5), length.out = 35)), traced = TRUE)
## an offset of the frame's length fails mkRespMod's length(offset) == N (N = n * s)
run_error("offset_length_n", list(f1, Orange, start = O.start, offset = rep(0.1, 35)))
run_error("no_start", list(f1, Orange))
run_error("unnamed_start", list(f1, Orange, start = c(200, 725, 350)))
run_error("start_list_no_nlpars", list(f1, Orange, start = list(foo = O.start)))
run_error("start_extra_par", list(f1, Orange, start = c(O.start, foo = 1)))
run_error("start_length2", list(f1, Orange, start = list(nlpars = list(Asym = c(1, 2), xmid = 725, scal = 350))))
run_error("one_in_meform", list(circumference ~ SSlogis(age, Asym, xmid, scal) ~ 1 + Asym | Tree,
                                Orange, start = O.start))
run_error("no_gradient", list(circumference ~ SSlogis(age, Asym, xmid, 2 * scal) ~ Asym | Tree,
                              Orange, start = O.start))
writeLines(err_txt, file.path(out, "errors.txt"))
cat("errors:", length(err_txt), "\n")
