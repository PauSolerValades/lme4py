# Accessors of a genuine R lmer(..., REML = FALSE) fit: ranef(condVar = FALSE),
# VarCorr, fitted, residuals (default type), written as a binary fixture (D8)
# plus text facts (names) in accessors.txt (key<TAB>value).
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_accessors.R
# Cases: the two fits of tools/gen_fixture_opt_sleepstudy.R (sleepstudy; singular).
# Each fit is checked bitwise against that fixture first (same model underneath).
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)
stopifnot(packageVersion("lme4") == "2.1.0")
OUT <- "tests/fixtures/sleepstudy_accessors"
OPT <- "tests/fixtures/sleepstudy_ml_opt"

readf8 <- function(f) readBin(f, "double", n = file.size(f) / 8, size = 8, endian = "little")
nosp <- function(v) { v <- as.character(v); stopifnot(!grepl("[ \t\n]", v)); v }

W <- new.env()
start <- function(out) {
    dir.create(out, showWarnings = FALSE, recursive = TRUE)   # keeps README.md
    unlink(list.files(out, pattern = "[.](f8|i4|txt)$", full.names = TRUE))
    W$out <- out; W$manifest <- character()
}
put <- function(name, v, dims = length(v)) {
    f <- file.path(W$out, paste0(name, ".f8"))
    v <- as.double(v)
    writeBin(v, f, size = 8, endian = "little")
    stopifnot(identical(readBin(f, "double", n = length(v), size = 8, endian = "little"), v))
    W$manifest <- c(W$manifest, paste(name, "f8", paste(dims, collapse = " ")))
}

run <- function(form, data, out, opt) {
    m <- lmer(form, data, REML = FALSE)
    stopifnot(identical(unname(fixef(m)), readf8(file.path(opt, "fixef.f8"))),
              identical(unname(getME(m, "theta")), readf8(file.path(opt, "theta.f8"))))
    re <- ranef(m, condVar = FALSE)
    vc <- VarCorr(m)
    fi <- fitted(m)
    rs <- residuals(m)
    stopifnot(class(re) == "ranef.mer", class(vc) == "VarCorr.merMod",
              identical(names(fi), names(rs)))

    start(out)
    txt <- character()
    fact <- function(key, v) txt <<- c(txt, paste0(key, "\t", paste(nosp(v), collapse = " ")))

    fact("ranef_names", names(re))
    for (g in names(re)) {
        df <- re[[g]]
        stopifnot(is.data.frame(df), is.null(attr(df, "postVar")))
        mat <- as.matrix(df)
        put(paste0("ranef_", g), mat, dim(mat))
        fact(paste0("ranef_", g, "_rownames"), rownames(df))
        fact(paste0("ranef_", g, "_colnames"), colnames(df))
    }
    fact("VarCorr_names", names(vc))
    fact("VarCorr_useSc", attr(vc, "useSc"))
    put("VarCorr_sc", attr(vc, "sc"))
    for (g in names(vc)) {
        S <- vc[[g]]
        stopifnot(identical(dimnames(S), dimnames(attr(S, "correlation"))),
                  identical(rownames(S), colnames(S)), identical(names(attr(S, "stddev")), rownames(S)))
        put(paste0("VarCorr_", g, "_cov"), unclass(S)[, ], dim(S))
        put(paste0("VarCorr_", g, "_stddev"), attr(S, "stddev"))
        put(paste0("VarCorr_", g, "_correlation"), attr(S, "correlation"), dim(S))
        fact(paste0("VarCorr_", g, "_class"), class(S))
        fact(paste0("VarCorr_", g, "_dimnames"), rownames(S))
    }
    put("fitted", fi)
    put("residuals", rs)
    fact("fitted_names", names(fi))
    fact("residuals_names", names(rs))

    writeLines(c(
        paste0("# ", deparse(form), ", ML, lme4 2.1-0, R 4.5.3; tools/gen_fixture_accessors.R"),
        "# ranef_<g>: as.matrix(ranef(m, condVar=FALSE)[[g]]) (levels x terms); VarCorr_<g>_*: VarCorr(m)[[g]] and its attributes",
        W$manifest), file.path(out, "manifest.txt"))
    writeLines(txt, file.path(out, "accessors.txt"))
    cat("wrote", length(W$manifest), "arrays +", length(txt), "text facts to", out, "\n")
}

## 1. sleepstudy
run(Reaction ~ Days + (Days|Subject), sleepstudy, OUT, OPT)

## 2. singular: same data construction as tools/gen_fixture_opt_sleepstudy.R
d <- sleepstudy
b <- sapply(split(d, d$Subject), function(s) unname(coef(lm(Reaction ~ Days, s))[2]))
d$y <- d$Reaction - (b[as.character(d$Subject)] - mean(b)) * d$Days
stopifnot(identical(d$y, readf8(file.path(OPT, "singular", "y.f8"))))
run(y ~ Days + (Days|Subject), d, file.path(OUT, "singular"), file.path(OPT, "singular"))

## 3. tcrossprod(Li) as mkVarCorr computes it, on random 2x2 lower-triangular Li
## (the sleepstudy fits do not tell an FMA from a plain sum; these do).
start(file.path(OUT, "tcrossprod"))
set.seed(1)
th <- matrix(rnorm(3L * 2000L), 3L)
tc <- apply(th, 2, function(t) { L <- matrix(0, 2, 2); L[lower.tri(L, diag = TRUE)] <- t
                                  c(tcrossprod(L)) })
put("theta", th, dim(th))
put("tcrossprod", tc, dim(tc))
writeLines(c("# column k: theta = Li[lower.tri(Li, diag = TRUE)], tcrossprod = c(tcrossprod(Li)); set.seed(1), rnorm; tools/gen_fixture_accessors.R",
             W$manifest), file.path(W$out, "manifest.txt"))
cat("wrote", length(W$manifest), "arrays to", W$out, "\n")
