# Dump R's lmer arrays for sleepstudy (ML) as binary fixtures.
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript tools/gen_fixture_arrays_sleepstudy.R
#
# Format (tests/fixtures/README.md): one raw little-endian file per array,
# float64 (.f8) or int32 (.i4), plus manifest.txt: "name dtype dim1 [dim2]".
# Sparse dgCMatrix M -> M.x (f8), M.i (i4, 0-based rows), M.p (i4, col ptrs),
# manifest line "M csc nrow ncol".
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)
out <- "tests/fixtures/sleepstudy_ml"
unlink(out, recursive = TRUE); dir.create(out, recursive = TRUE)
manifest <- character()

put <- function(name, v, dtype, dims = length(v)) {
    f <- file.path(out, paste0(name, ".", dtype))
    if (dtype == "f8") { v <- as.double(v); writeBin(v, f, size = 8, endian = "little") }
    else               { v <- as.integer(v); writeBin(v, f, size = 4, endian = "little") }
    back <- readBin(f, if (dtype == "f8") "double" else "integer",
                    n = length(v), size = if (dtype == "f8") 8 else 4, endian = "little")
    stopifnot(identical(back, v), file.size(f) == length(v) * (if (dtype == "f8") 8 else 4))
    manifest <<- c(manifest, paste(name, dtype, paste(dims, collapse = " ")))
}
putcsc <- function(name, M) {
    M <- as(M, "dgCMatrix")
    put(paste0(name, ".x"), M@x, "f8"); put(paste0(name, ".i"), M@i, "i4")
    put(paste0(name, ".p"), M@p, "i4")
    manifest <<- c(manifest, paste(name, "csc", nrow(M), ncol(M)))
}

## inputs (lFormula = what the Python glue must reproduce)
lf <- lFormula(Reaction ~ Days + (Days|Subject), sleepstudy, REML = FALSE)
rt <- lf$reTrms
put("X", lf$X, "f8", dim(lf$X))           # column-major, as R stores it
put("y", model.response(lf$fr), "f8")
putcsc("Zt", rt$Zt)
putcsc("Lambdat", rt$Lambdat)             # values are placeholders; set from theta via Lind
put("Lind", rt$Lind, "i4")                # 1-based, as in R
put("theta0", rt$theta, "f8")
put("lower", rt$lower, "f8")

## construction state: R's merPredD$new / lmerResp$new (mkLmerDevfun), BEFORE
## any devfun call. These are the arrays passed to merPredDCreate / lmer_Create.
m  <- lmer(Reaction ~ Days + (Days|Subject), sleepstudy, REML = FALSE)
dv <- lmer(Reaction ~ Days + (Days|Subject), sleepstudy, REML = FALSE, devFunOnly = TRUE)
rho <- environment(dv); pp <- rho$pp; resp <- rho$resp
for (f in c("Lambdat", "LamtUt", "Ut", "Zt")) putcsc(paste0("init_pp_", f), pp[[f]])
for (f in c("X", "RZX", "V", "VtV")) put(paste0("init_pp_", f), pp[[f]], "f8", dim(pp[[f]]))
for (f in c("Utr", "Vtr", "Xwts", "beta0", "delb", "delu", "theta", "u0"))
    put(paste0("init_pp_", f), pp[[f]], "f8")
put("init_pp_Lind", pp$Lind, "i4")
for (f in c("y", "weights", "offset", "mu", "sqrtXwt", "sqrtrwt", "wtres"))
    put(paste0("init_resp_", f), resp[[f]], "f8")
put("init_resp_REML", resp$REML, "i4")
## devfun(par) calls mkTheta(par): record whether it is the identity here
mkth <- rho$mkTheta(c(0.3, -0.7, 1.9))
put("mkTheta_probe_in", c(0.3, -0.7, 1.9), "f8"); put("mkTheta_probe_out", mkth, "f8")

## the C++ core's state after devfun(theta), at the start and at the optimum
for (k in list(list("t0", rt$theta), list("hat", getME(m, "theta")))) {
    tag <- k[[1]]; th <- k[[2]]
    d <- dv(th)
    put(paste0("theta_", tag), th, "f8")
    put(paste0("deviance_", tag), d, "f8")
    put(paste0("ldL2_", tag), pp$ldL2(), "f8")
    putcsc(paste0("LamtUt_", tag), pp$LamtUt)
    L <- pp$L()
    stopifnot(L@type[1] == 2L, L@type[2] == 1L, L@type[3] == 0L)  # AMD, LL', simplicial
    put(paste0("perm_", tag), L@perm, "i4")  # 0-based (CHOLMOD Perm)
}
stopifnot(isTRUE(all.equal(-2 * as.numeric(logLik(m)), dv(getME(m, "theta")),
                           tolerance = 1e-12)))
writeLines(c("# sleepstudy ML, lme4 2.1-0, R 4.5.3; written by tools/gen_fixture_arrays_sleepstudy.R",
             manifest), file.path(out, "manifest.txt"))
cat("wrote", length(manifest), "entries to", out, "\n")
