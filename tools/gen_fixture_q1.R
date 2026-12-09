# Track Q1: genuine R lme4 2.1-0 glmer() fits whose link lme4 evaluates through R closures
# (cloglog's linkfun; sqrt, 1/mu^2 entirely): every devfun call, the fit, summary/print
# text, R's warnings, and how often PIRLS step-halved; plus R's errors for two fits that fail.
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_q1.R
# Out: tests/fixtures/q1/<case>/ (format D8: manifest.txt + .f8/.i4; facts.txt key<TAB>values;
#      summary.txt / print.txt = capture.output(print(.))). Array names, the data dump and
#      the trace phase codes are those of tools/gen_fixture_glmer.R (its recorder, verbatim).
# Genuineness: the traced fit must be identical() to an untraced one. `halvings` = number of
# "Entering step halving loop" lines lme4's C++ prints in a separate verbose = 3 fit;
# verbose3_lines / verbose3_md5: that fit's whole capture.output text (writeLines'd);
# pirls_retried: PIRLS runs that threw after step-halving and were retried by profilePhi.
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)
stopifnot(packageVersion("reformulas") == "0.4.4", packageVersion("Matrix") == "1.7.5",
          getRversion() == "4.5.3", getOption("width") == 80L, getOption("digits") == 7L)
root <- "tests/fixtures/q1"

## ---- recorder: tools/gen_fixture_glmer.R, verbatim ----
PHASES <- c(pre = 0L, opt1 = 1L, opt2 = 2L, deriv = 3L, reset = 4L, bound = 5L)
tr <- new.env()
tr$phase <- PHASES[["pre"]]
setPhase <- function(p) tr$phase <- PHASES[[p]]
tr$rec <- function(par, d) {
    tr$par[[length(tr$par) + 1L]] <- par + 0
    tr$dev <- c(tr$dev, d)
    tr$ph <- c(tr$ph, tr$phase)
}
wrap_devfun <- function(devfun, tr) {
    rho <- environment(devfun)
    rho$.orig_devfun <- devfun
    rho$.tr <- tr
    ff <- function(par) { d <- .orig_devfun(par); .tr$rec(par, d); d }
    environment(ff) <- rho
    ff
}
ns <- asNamespace("lme4")
stepOf <- function(f, expr) {            # index of a top-level statement in body(f)
    b <- as.list(body(f))
    i <- which(vapply(b, function(e) identical(e, expr), NA))
    stopifnot(length(i) == 1L)
    i
}
try(untrace("optwrap", where = ns), silent = TRUE)
at_reset <- stepOf(ns$optwrap, quote(if (!use.last.params) { fn(opt$par) }))
install_traces <- function() {
    trace("optimizeGlmer", where = ns, print = FALSE, tracer = quote({
        devfun <- wrap_devfun(devfun, tr)
        setPhase(if (tr$stage == 0L) "opt1" else "opt2")
        tr$stage <- tr$stage + 1L
    }))
    trace("deriv12", where = ns, print = FALSE, tracer = quote(setPhase("deriv")))
    trace("optwrap", where = ns, at = at_reset, print = FALSE,
          tracer = quote(setPhase("reset")))
    trace("check.boundary", where = ns, print = FALSE, tracer = quote(setPhase("bound")))
}
remove_traces <- function() {
    for (f in c("optimizeGlmer", "deriv12", "optwrap", "check.boundary"))
        untrace(f, where = ns)
}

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
putvec <- function(out, name, v) put(out, name, v, "f8")
dump_data <- function(out, data) {
    lev <- character()
    for (nm in names(data)) {
        v <- data[[nm]]
        if (is.factor(v)) {
            put(out, paste0("data_", nm, "_code"), as.integer(v) - 1L, "i4")
            lev <- c(lev, paste0(nm, "\t", paste(levels(v), collapse = "\t")))
        } else {
            putvec(out, paste0("data_", nm), as.double(v))
        }
    }
    writeLines(lev, file.path(out, "data_levels.txt"))
}
## ---- end of the recorder ----

new_case <- function(tag) {
    out <- file.path(root, tag)
    unlink(out, recursive = TRUE); dir.create(out, recursive = TRUE)
    manifest <<- character()
    out
}
## the verbose = 3 text (optimizer + PIRLS lines): step-halving count, line count, md5
verbose3 <- function(expr) {
    v <- expr; v$verbose <- 3L
    txt <- capture.output(m <- suppressWarnings(suppressMessages(eval(v, globalenv()))))
    f <- tempfile(); writeLines(txt, f); md5 <- unname(tools::md5sum(f)); unlink(f)
    h <- grep("Entering step halving loop", txt, fixed = TRUE)
    ## a pwrssUpdate that throws (runtime_error) after halving is caught by profilePhi and
    ## restarted: its halving line is followed directly by a fresh "step 0"
    retried <- sum(txt[h + 1L] == "*** pwrssUpdate step 0", na.rm = TRUE)
    c(length(h), length(txt), md5, retried)
}

## expr: the glmer() call as a user types it (pitfall 153), evaluated in the global env
run_fit <- function(tag, expr, data) {
    out <- new_case(tag)
    m0 <- suppressWarnings(suppressMessages(eval(expr, globalenv())))
    dump_data(out, data)
    tr$stage <- 0L; tr$par <- list(); tr$dev <- numeric(); tr$ph <- integer()
    install_traces()
    warns <- character(); msgs <- character()
    m <- withCallingHandlers(eval(expr, globalenv()),
                             warning = function(w) { warns <<- c(warns, conditionMessage(w));
                                                     invokeRestart("muffleWarning") },
                             message = function(w) { msgs <<- c(msgs, conditionMessage(w));
                                                     invokeRestart("muffleMessage") })
    remove_traces()
    stopifnot(identical(fixef(m), fixef(m0)), identical(getME(m, "theta"), getME(m0, "theta")),
              identical(as.numeric(logLik(m)), as.numeric(logLik(m0))))
    put(out, "trace_par", if (length(tr$par)) unlist(tr$par) else numeric(0), "f8")
    put(out, "trace_npar", vapply(tr$par, length, 1L), "i4")
    put(out, "trace_deviance", tr$dev, "f8")
    put(out, "trace_phase", tr$ph, "i4")
    oi <- m@optinfo
    put(out, "optinfo_feval", oi$feval, "i4")
    put(out, "optinfo_val", oi$val, "f8")
    put(out, "fixef", fixef(m), "f8")
    put(out, "theta", getME(m, "theta"), "f8")
    put(out, "beta", getME(m, "beta"), "f8")
    put(out, "logLik", as.numeric(logLik(m)), "f8")
    put(out, "deviance", deviance(m), "f8")
    put(out, "sigma", sigma(m), "f8")
    put(out, "nAGQ", as.integer(m@devcomp$dims[["nAGQ"]]), "i4")
    put(out, "u", getME(m, "u"), "f8")
    put(out, "mu", getME(m, "mu"), "f8")
    put(out, "resDev", m@resp$resDev(), "f8")
    put(out, "pwrss", m@devcomp$cmp[["pwrss"]], "f8")
    put(out, "aic", m@resp$aic(), "f8")
    put(out, "devcomp_dims", m@devcomp$dims, "f8")      # integer with NA: as double
    put(out, "phi", m@resp$phi(), "f8")
    put(out, "vcov", as.matrix(vcov(m)), "f8", dim(vcov(m)))
    put(out, "AIC", AIC(m), "f8")
    put(out, "fitted", fitted(m), "f8")
    put(out, "residuals_deviance", residuals(m, type = "deviance"), "f8")
    put(out, "residuals_pearson", residuals(m, type = "pearson"), "f8")
    put(out, "residuals_response", residuals(m, type = "response"), "f8")
    put(out, "ranef", unlist(ranef(m)), "f8")
    writeLines(capture.output(print(summary(m))), file.path(out, "summary.txt"))
    writeLines(capture.output(print(m)), file.path(out, "print.txt"))
    v3 <- verbose3(expr); nh <- v3[1]
    txt <- c(paste0("call\t", paste(deparse(expr), collapse = " ")),
             paste0("family\t", m@resp$family$family),
             paste0("link\t", m@resp$family$link),
             paste0("optimizer2\t", oi$optimizer),
             paste0("optinfo_message\t", oi$message),
             paste0("devcomp_dims_names\t", paste(names(m@devcomp$dims), collapse = "\t")),
             paste0("warnings\t", paste(gsub("\n", "\\\\n", warns), collapse = "\t")),
             paste0("messages\t", paste(gsub("\n", "\\\\n", msgs), collapse = "\t")),
             paste0("halvings\t", nh),
             paste0("verbose3_lines\t", v3[2]), paste0("verbose3_md5\t", v3[3]),
             paste0("pirls_retried\t", v3[4]))
    writeLines(txt, file.path(out, "facts.txt"))
    writeLines(c(paste0("# Track Q1 glmer fixture: ", tag, "; lme4 2.1-0, R 4.5.3; tools/gen_fixture_q1.R"),
                 paste0("# trace_phase codes: ",
                        paste(PHASES, names(PHASES), sep = "=", collapse = " ")),
                 manifest), file.path(out, "manifest.txt"))
    cat(tag, ": calls", length(tr$dev), " halvings", nh, " warnings", length(warns), "\n")
}

## a fit R cannot do: its error (and warnings before it)
run_error <- function(tag, expr, data) {
    out <- new_case(tag)
    dump_data(out, data)
    warns <- character()
    e <- tryCatch(withCallingHandlers(eval(expr, globalenv()),
                      warning = function(w) { warns <<- c(warns, conditionMessage(w));
                                              invokeRestart("muffleWarning") }),
                  error = function(e) e)
    stopifnot(inherits(e, "error"))
    writeLines(c(paste0("call\t", paste(deparse(expr), collapse = " ")),
                 paste0("error\t", conditionMessage(e)),
                 paste0("warnings\t", paste(gsub("\n", "\\\\n", warns), collapse = "\t"))),
               file.path(out, "facts.txt"))
    writeLines(c(paste0("# Track Q1 R error: ", tag, "; lme4 2.1-0, R 4.5.3; tools/gen_fixture_q1.R"),
                 manifest), file.path(out, "manifest.txt"))
    cat(tag, ": error", conditionMessage(e), "\n")
}

## ---- the three closure links (ESCALATION_P1 item 1) ----
run_fit("cbpp_cloglog_nAGQ0", quote(glmer(cbind(incidence, size - incidence) ~ period + (1 | herd),
                                          cbpp, binomial(link = "cloglog"), nAGQ = 0)), cbpp)
run_fit("cbpp_cloglog_nAGQ1", quote(glmer(cbind(incidence, size - incidence) ~ period + (1 | herd),
                                          cbpp, binomial(link = "cloglog"))), cbpp)
run_fit("cbpp_cloglog_nAGQ2", quote(glmer(cbind(incidence, size - incidence) ~ period + (1 | herd),
                                          cbpp, binomial(link = "cloglog"), nAGQ = 2)), cbpp)
set.seed(101)
gt <- grouseticks
gt$wts <- runif(nrow(gt), 0.5, 2)       # as tools/gen_fixture_glmer.R grouseticks_poisson_wt
run_fit("grouseticks_sqrt_wt", quote(glmer(TICKS ~ YEAR + (1 | BROOD), gt, poisson(link = "sqrt"),
                                           offset = log(gt$HEIGHT), weights = gt$wts)), gt)
run_fit("sleepstudy_invgauss", quote(glmer(Reaction ~ Days + (Days | Subject), sleepstudy,
                                           inverse.gaussian)), sleepstudy)

## ---- PIRLS step-halving, one case per link (found by scanning verbose = 3 output) ----
ss <- sleepstudy
ss$hi <- as.numeric(ss$Reaction > 300)
run_fit("sleepstudy_cloglog_halving", quote(glmer(hi ~ Days + (Days | Subject), ss,
                                                  binomial(link = "cloglog"))), ss)
run_fit("cbpp_sqrt_halving", quote(glmer(incidence ~ period + (1 | herd) + offset(log(size)), cbpp,
                                         poisson(link = "sqrt"))), cbpp)
run_fit("cake_invgauss_halving", quote(glmer(angle ~ temp + recipe + (1 | replicate), cake,
                                             inverse.gaussian)), cake)

## ---- R's errors (PIRLS fails) ----
run_error("cbpp_cloglog_offset_error",
          quote(glmer(cbind(incidence, size - incidence) ~ period + (1 | herd) + offset(log(size)),
                      cbpp, binomial(link = "cloglog"))), cbpp)
run_error("dyestuff_invgauss_error", quote(glmer(Yield ~ 1 + (1 | Batch), Dyestuff, inverse.gaussian)),
          Dyestuff)
cat("done\n")
