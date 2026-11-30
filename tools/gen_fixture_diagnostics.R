# Track N: R fixtures for diagnostics (WP-DIAG), one dir per case:
# tests/fixtures/diagnostics/<case>/ (format DESIGN D8; text facts in facts.txt,
# list items TAB-separated). Data: the existing tests/data/<dataset>.csv, read
# with the column classes recorded in facts.txt (col_class_*).
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_diagnostics.R
#
# Per case, a genuine lmer() on the CSV data (for lme4's own datasets the fit is
# identical() to the one on the package data), then:
#  - the fit (fixef, theta, sigma): the Python fit must equal it first;
#  - ranef(m) (condVar = TRUE, R's default): attr(, "postVar") per factor (an
#    array, or a named list of arrays when a factor has several terms), and
#    ranef(m, drop = TRUE)'s postVar; whichel keeps the same attribute;
#  - residuals(m, type) for every lmer type, scaled = TRUE, the "partial" error;
#  - hatvalues(m), cooks.distance(m), rstudent(m) (with names);
#  - rePCA(m): per factor sdev, rotation, and summary()'s importance matrix.
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)
stopifnot(packageVersion("lme4") == "2.1.0", packageVersion("Matrix") == "1.7.5")
OUT <- "tests/fixtures/diagnostics"
DATA <- "tests/data"

CASES <- list(
    list(case = "ss_ml",     data = "sleepstudy", form = Reaction ~ Days + (Days|Subject), REML = FALSE),
    list(case = "ss_reml",   data = "sleepstudy", form = Reaction ~ Days + (Days|Subject), REML = TRUE),
    list(case = "crossed",   data = "Penicillin", form = diameter ~ 1 + (1|plate) + (1|sample), REML = TRUE),
    list(case = "nested",    data = "Pastes",     form = strength ~ 1 + (1|batch/cask), REML = TRUE),
    list(case = "doublebar", data = "sleepstudy", form = Reaction ~ Days + (Days||Subject), REML = FALSE),
    list(case = "cs",        data = "sleepstudy", form = Reaction ~ Days + cs(Days|Subject), REML = FALSE),
    list(case = "diag_crossed", data = "sleepstudy_x", form = Reaction ~ Days + diag(Days|Subject) + (1|Phase),
         REML = TRUE),
    ## a factor with a 2-column and a 1-column term (R's sparse condVar branch, 2 x 2 blocks)
    list(case = "multi_term", data = "sleepstudy_x", form = Reaction ~ Days + (Days|Subject) + (0 + x2|Subject),
         REML = FALSE),
    ## the same with the 2-column term second: it starts at b[19], not on a block of 4
    list(case = "multi_term_shift", data = "sleepstudy_x", form = Reaction ~ Days + (1|Subject) + (0 + Days + x2|Subject),
         REML = FALSE),
    ## p = 4 fixed effects (replicate as integer: R's numeric level order, as Track F)
    list(case = "cake", data = "cake", form = angle ~ recipe + temp + (1|replicate), REML = TRUE,
         classes = c(replicate = "integer", recipe = "character", temp = "numeric", angle = "numeric")),
    ## prior weights and na.exclude (hatvalues' sqrtW, napredict / naresid)
    list(case = "weights_na", data = "sleepstudy_na", form = Reaction ~ Days + (Days|Subject), REML = FALSE,
         args = alist(weights = w, na.action = na.exclude))
)

## column classes the tracks that wrote these CSVs used (Track J, Track K)
CLASSES <- list(sleepstudy_x = c(Days = "numeric", Subject = "character"),
                sleepstudy_na = c(Days = "numeric", Subject = "character", junk = "numeric"))

## ---- writers (as tools/gen_fixture_random.R) ---------------------------------------
mkPut <- function(out) {
    manifest <- character()
    put <- function(name, v, dtype = "f8", dims = length(v)) {
        f <- file.path(out, paste0(name, ".", dtype))
        if (dtype == "f8") { v <- as.double(v); writeBin(v, f, size = 8, endian = "little") }
        else               { v <- as.integer(v); writeBin(v, f, size = 4, endian = "little") }
        back <- readBin(f, if (dtype == "f8") "double" else "integer",
                        n = length(v), size = if (dtype == "f8") 8 else 4, endian = "little")
        stopifnot(identical(back, v), file.size(f) == length(v) * (if (dtype == "f8") 8 else 4))
        manifest <<- c(manifest, paste(name, dtype, paste(dims, collapse = " ")))
    }
    list(put = put, manifest = function() manifest)
}
tabs <- function(v) { v <- as.character(v); stopifnot(!grepl("[\t\n]", v[!is.na(v)]), !any(v %in% "NA"))
                      paste(ifelse(is.na(v), "NA", v), collapse = "\t") }
rclass <- function(v) if (is.factor(v)) "factor" else class(v)[1]

run <- function(cs) {
    out <- file.path(OUT, cs$case)
    csv <- file.path(DATA, paste0(cs$data, ".csv"))
    pkg <- if (is.null(cs$classes) && exists(cs$data, envir = asNamespace("lme4")))
               get(cs$data, envir = asNamespace("lme4"))
    d <- if (is.null(pkg)) read.csv(csv, colClasses = cs$classes %||% CLASSES[[cs$data]])
         else read.csv(csv, colClasses = vapply(pkg[names(read.csv(csv, nrows = 1))], function(v)
                       if (is.factor(v)) "character" else class(v)[1], ""))
    allc <- vapply(d, rclass, "")
    stopifnot(!any(allc == "factor"))
    call <- as.call(c(list(quote(lmer), cs$form, data = quote(d), REML = cs$REML), cs$args))
    m <- eval(call)
    if (!is.null(pkg)) {                       # the CSV is the package data
        m0 <- lmer(cs$form, pkg, REML = cs$REML)
        stopifnot(identical(getME(m, "theta"), getME(m0, "theta")), identical(fixef(m), fixef(m0)),
                  identical(sigma(m), sigma(m0)))
    }
    dir.create(out, showWarnings = FALSE, recursive = TRUE)
    unlink(list.files(out, pattern = "[.](f8|i4|txt)$", full.names = TRUE))
    w <- mkPut(out); put <- w$put
    argtxt <- vapply(cs$args, function(a) paste(deparse(a), collapse = " "), "")
    txt <- c(paste0("formula\t", deparse1(cs$form, collapse = " ")), paste0("data\t", basename(csv)),
             paste0("REML\t", cs$REML), paste0("col_class_", names(allc), "\t", allc),
             if (length(argtxt)) paste0("arg_", names(argtxt), "\t", argtxt))
    fact <- function(key, v) txt <<- c(txt, paste0(key, "\t", tabs(v)))
    put("fixef", fixef(m)); put("theta", getME(m, "theta")); put("sigma", sigma(m))

    ## Matrix's sparse solve(L, Lambdat, "A") (cholmod_spsolve): checks the CHOLMOD port
    Lamt <- getME(m, "Lambdat")
    S <- as.matrix(solve(getME(m, "L"), Lamt, system = "A"))
    put("solveA_Lambdat", S, "f8", dim(S))
    ## ranef(condVar = TRUE)
    re <- ranef(m)
    fact("ranef_names", names(re))
    for (i in seq_along(re)) {
        pv <- attr(re[[i]], "postVar")
        if (is.list(pv)) {
            fact(paste0("postVar_", i, "_names"), names(pv))
            for (k in seq_along(pv)) put(paste0("postVar_", i, "_", k), pv[[k]], "f8", dim(pv[[k]]))
        } else put(paste0("postVar_", i), pv, "f8", dim(pv))
    }
    rd <- ranef(m, drop = TRUE)
    for (i in seq_along(rd)) if (!is.data.frame(rd[[i]])) {
        pv <- attr(rd[[i]], "postVar")
        stopifnot(is.null(dim(pv)), identical(pv, c(attr(re[[i]], "postVar"))))
        put(paste0("postVardrop_", i), pv)
    }
    wh <- rev(names(re))[1]
    stopifnot(identical(attr(ranef(m, whichel = wh)[[1]], "postVar"), attr(re[[wh]], "postVar")),
              is.null(attr(ranef(m, condVar = FALSE)[[1]], "postVar")))

    ## residuals
    for (ty in c("response", "working", "pearson", "deviance")) {
        r <- residuals(m, type = ty)
        put(paste0("resid_", ty), r)
        put(paste0("resid_", ty, "_scaled"), residuals(m, type = ty, scaled = TRUE))
    }
    fact("resid_names", names(residuals(m)))
    fact("resid_partial_error", tryCatch(residuals(m, type = "partial"), error = conditionMessage))

    ## hatvalues, cooks.distance, rstudent
    h <- hatvalues(m); cd <- cooks.distance(m); rs <- rstudent(m)
    put("hatvalues", h); put("cooks", cd); put("rstudent", rs)
    fact("hatvalues_names", names(h)); fact("cooks_names", names(cd)); fact("rstudent_names", names(rs))
    put("rankX", Matrix::rankMatrix(getME(m, "X")), "i4")

    ## rePCA
    pc <- rePCA(m)
    stopifnot(class(pc) == "prcomplist")
    fact("rePCA_names", names(pc))
    sm <- summary(pc)
    for (i in seq_along(pc)) {
        p <- pc[[i]]
        stopifnot(class(p) == "prcomp", identical(names(p), c("sdev", "rotation", "center", "scale")),
                  isFALSE(p$center), isFALSE(p$scale), is.null(dimnames(p$rotation)))
        put(paste0("rePCA_", i, "_sdev"), p$sdev)
        put(paste0("rePCA_", i, "_rotation"), p$rotation, "f8", dim(p$rotation))
        imp <- sm[[i]]$importance
        put(paste0("rePCA_", i, "_importance"), imp, "f8", dim(imp))
        fact(paste0("rePCA_", i, "_importance_rownames"), rownames(imp))
        fact(paste0("rePCA_", i, "_importance_colnames"), colnames(imp))
    }
    writeLines(c(paste0("# ", cs$case, ": ", deparse1(call, collapse = " "), " on ", basename(csv),
                        ", lme4 2.1-0, Matrix 1.7-5, R 4.5.3; tools/gen_fixture_diagnostics.R"),
                 w$manifest()), file.path(out, "manifest.txt"))
    writeLines(txt, file.path(out, "facts.txt"))
    cat(cs$case, "ok\n")
}

for (cs in CASES) run(cs)
