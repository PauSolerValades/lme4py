# Trace every devfun call of a genuine R lmer(..., REML = TRUE) (R's default) and
# record the REML fit and what R's accessors return for it (DESIGN D8).
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_reml.R
#
# The tracing machinery (PHASES, install_traces(): base::trace() points that only
# insert code) and the singular data set `d` are Track C's: every top-level
# expression of tools/gen_fixture_opt_sleepstudy.R except its run(...) calls is
# evaluated here, so both generators trace the same points.
# Genuineness: the traced fit must be identical() to an untraced one.
for (e in parse("tools/gen_fixture_opt_sleepstudy.R"))
    if (!(is.call(e) && identical(e[[1]], as.name("run")))) eval(e)
OUT <- "tests/fixtures/sleepstudy_reml"

run_reml <- function(form, data, out, feval, extra = NULL) {
m0 <- lmer(form, data)                                  # untraced reference, REML default
install_traces()
tr$phase <- NA_integer_; tr$theta <- list(); tr$dev <- numeric(); tr$ph <- integer()
tr$opts <- NULL
m <- lmer(form, data)
for (f in c("mkLmerDevfun", "nloptr", "deriv12", "optwrap", "optimizeLmer", "check.boundary"))
    untrace(f, where = ns)
stopifnot(isREML(m), identical(fixef(m), fixef(m0)), identical(getME(m, "theta"), getME(m0, "theta")),
          identical(m@optinfo, m0@optinfo), identical(m@devcomp, m0@devcomp))
stopifnot(m@optinfo$feval == feval, !anyNA(tr$ph))
th <- do.call(cbind, tr$theta)
print(table(names(PHASES)[tr$ph])); cat("calls:", length(tr$dev), "\n")

## deviance() on a REML fit warns and returns the REML criterion; record both
dev_warn <- character()
dev <- withCallingHandlers(deviance(m), warning = function(w) {
    dev_warn <<- c(dev_warn, conditionMessage(w)); invokeRestart("muffleWarning") })
## same model by ML, for REMLcrit()/logLik(REML=TRUE) of an ML fit (devCrit's ML->REML branch)
mML <- lmer(form, data, REML = FALSE)

dir.create(out, showWarnings = FALSE, recursive = TRUE)   # keeps README.md
unlink(list.files(out, pattern = "[.](f8|i4|txt)$", full.names = TRUE))
manifest <- character()
put <- function(name, v, dtype, dims = length(v)) {
    f <- file.path(out, paste0(name, ".", dtype))
    if (dtype == "f8") { v <- as.double(v); writeBin(v, f, size = 8, endian = "little") }
    else               { v <- as.integer(v); writeBin(v, f, size = 4, endian = "little") }
    back <- readBin(f, if (dtype == "f8") "double" else "integer",
                    n = length(v), size = if (dtype == "f8") 8 else 4, endian = "little")
    stopifnot(identical(back, v))
    manifest <<- c(manifest, paste(name, dtype, paste(dims, collapse = " ")))
}
for (nm in names(extra)) put(nm, extra[[nm]], "f8")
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
put("REMLcrit", REMLcrit(m), "f8")
put("logLik", as.numeric(logLik(m)), "f8")
put("logLik_df", attr(logLik(m), "df"), "i4")
put("deviance", dev, "f8")                               # deviance(m), with its warning
put("deviance_REML_FALSE", deviance(m, REML = FALSE), "f8")
put("logLik_REML_FALSE", as.numeric(logLik(m, REML = FALSE)), "f8")
cmp <- m@devcomp$cmp; dims <- m@devcomp$dims
put("devcomp_cmp", cmp, "f8")                           # NA stored as R's NA bits
put("devcomp_dims", dims, "i4")
put("ldRX2", getME(m, "devcomp")$cmp[["ldRX2"]], "f8")
put("ML_REMLcrit", REMLcrit(mML), "f8")
put("ML_logLik_REML_TRUE", as.numeric(logLik(mML, REML = TRUE)), "f8")
put("ML_deviance", deviance(mML), "f8")
put("ML_devcomp_cmp", mML@devcomp$cmp, "f8")
writeLines(c(
    paste0("# ", deparse(form), ", REML (default), lme4 2.0-6, nloptr 2.2.1 (NLopt 2.11.0), R 4.5.3; tools/gen_fixture_reml.R"),
    "# trace_*: one entry per devfun call of a genuine lmer(), in call order; trace_theta column k = call k",
    paste0("# trace_phase codes: ", paste(PHASES, names(PHASES), sep = "=", collapse = " ")),
    paste0("# devcomp_cmp names: ", paste(names(cmp), collapse = " ")),
    paste0("# devcomp_dims names: ", paste(names(dims), collapse = " ")),
    paste0("# ML_devcomp_cmp names: ", paste(names(mML@devcomp$cmp), collapse = " ")),
    "# ML_*: the same model fitted with REML = FALSE",
    manifest), file.path(out, "manifest.txt"))
txt <- c(
    paste0("optinfo_message\t", oi$message),
    paste0("optinfo_optimizer\t", oi$optimizer),
    paste0("optinfo_conv_lme4\t", paste(names(unlist(oi$conv$lme4)), unlist(oi$conv$lme4), sep = "=", collapse = " | ")),
    paste0("optinfo_warnings_count\t", length(oi$warnings)),
    paste0("isREML\t", isREML(m)),
    paste0("resp_REML\t", m@resp$REML, " ", class(m@resp$REML)),
    paste0("deviance_warning\t", paste(dev_warn, collapse = " | ")))
writeLines(txt, file.path(out, "optinfo.txt"))
cat("wrote", length(manifest), "arrays +", length(txt), "text facts to", out, "\n")
}

## 1. sleepstudy, default REML
run_reml(Reaction ~ Days + (Days|Subject), sleepstudy, OUT, feval = 43L)

## 2. Track C's singular data `d` (built by the sourced generator), REML: theta[3]
## ends on its bound, restart_edge runs, deriv12 is skipped.
run_reml(y ~ Days + (Days|Subject), d, file.path(OUT, "singular"), feval = 52L, extra = list(y = d$y))
