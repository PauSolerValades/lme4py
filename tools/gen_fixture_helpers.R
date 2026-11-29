# Track Z2: user-facing helpers of lme4 2.0-6, from genuine R calls.
# Sections (one directory each under tests/fixtures/helpers/): vcconv, ...
# Format D8: manifest.txt + raw little-endian arrays; facts.txt = key<TAB>values
# (doubles %.17g; newlines escaped as \n).
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_helpers.R
suppressMessages(library(lme4))
stopifnot(packageVersion("lme4") == "2.0.6", getOption("width") == 80L,
          getOption("digits") == 7L)
Sys.setenv(OPENBLAS_NUM_THREADS = "1")

OUT <- "tests/fixtures/helpers"
W <- new.env()

start <- function(section) {
    W$out <- file.path(OUT, section); W$manifest <- character(); W$facts <- character()
    dir.create(W$out, showWarnings = FALSE, recursive = TRUE)
    unlink(list.files(W$out, pattern = "[.](f8|i4|txt)$", full.names = TRUE))
}
finish <- function(section) {
    writeLines(c(paste0("# section ", section, "; lme4 2.0-6, R 4.5.3; tools/gen_fixture_helpers.R"),
                 W$manifest), file.path(W$out, "manifest.txt"))
    writeLines(W$facts, file.path(W$out, "facts.txt"))
    cat("wrote", section, ":", length(W$manifest), "arrays,", length(W$facts), "facts\n")
}
put <- function(name, v, dims = length(v), type = "f8") {
    f <- file.path(W$out, paste0(name, ".", type))
    v <- if (type == "f8") as.double(v) else as.integer(v)
    writeBin(v, f, size = if (type == "f8") 8 else 4, endian = "little")
    back <- readBin(f, if (type == "f8") "double" else "integer", n = length(v),
                    size = if (type == "f8") 8 else 4, endian = "little")
    stopifnot(identical(back, v, num.eq = FALSE))
    W$manifest <- c(W$manifest, paste(name, type, paste(dims, collapse = " ")))
}
fmt <- function(v) if (is.double(v)) sprintf("%.17g", v) else as.character(v)
fact <- function(key, v) {
    v <- gsub("\n", "\\\\n", fmt(v)); stopifnot(!grepl("\t", v), !grepl("\t", key))
    W$facts <- c(W$facts, paste(c(key, v), collapse = "\t"))
}
## conditions of evaluating expr: list(value, warnings, error)
catch <- function(expr) {
    warns <- character()
    val <- withCallingHandlers(
        tryCatch(expr, error = function(e) structure(conditionMessage(e), class = "rerror")),
        warning = function(w) { warns <<- c(warns, conditionMessage(w)); invokeRestart("muffleWarning") })
    list(value = val, warnings = warns,
         error = if (inherits(val, "rerror")) unclass(val) else NULL)
}

## ---- vcconv: mlist2vec, vec2mlist, vec2STlist, Cv/Sv/Vv conversions ------------------
vcconv <- function() {
    start("vcconv")
    set.seed(20251201)
    ## random relative factors, blocks of size nc; each case = one call
    conv <- function(tag, n, s) {
        cin <- unlist(lapply(n, function(k) { L <- matrix(0, k, k)
            L[lower.tri(L, diag = TRUE)] <- rnorm(k * (k + 1) / 2)
            diag(L) <- abs(diag(L)) + 0.05; L[lower.tri(L, diag = TRUE)] }))
        nn <- if (length(n) > 1) n else NULL
        r <- list(
            Vv = if (is.null(s)) Cv_to_Vv(cin, nn) else Cv_to_Vv(cin, nn, s = s),
            Sv = if (is.null(s)) Cv_to_Sv(cin, nn) else Cv_to_Sv(cin, nn, s = s))
        r$CvV <- if (is.null(s)) Vv_to_Cv(r$Vv, nn) else Vv_to_Cv(r$Vv, nn, s = s)
        r$CvS <- if (is.null(s)) Sv_to_Cv(r$Sv, nn) else Sv_to_Cv(r$Sv, nn, s = s)
        list(cin = cin, out = r)
    }
    specs <- c(lapply(rep(1:4, each = 60), function(k) list(n = k, s = NULL)),
               lapply(rep(1:4, each = 60), function(k) list(n = k, s = exp(rnorm(1)))),
               lapply(1:20, function(i) list(n = c(2L, 1L, 3L), s = if (i %% 2) NULL else 1.7)))
    res <- lapply(specs, function(sp) conv("", sp$n, sp$s))
    put("conv_n_len", sapply(specs, function(sp) length(sp$n)), type = "i4")
    put("conv_n", unlist(lapply(specs, `[[`, "n")), type = "i4")
    put("conv_s", sapply(specs, function(sp) if (is.null(sp$s)) NA_real_ else sp$s))
    put("conv_in", unlist(lapply(res, `[[`, "cin")))
    for (k in c("Vv", "Sv", "CvV", "CvS")) {
        put(paste0("conv_", k), unlist(lapply(res, function(r) unname(r$out[[k]]))))
        put(paste0("conv_", k, "_len"), sapply(res, function(r) length(r$out[[k]])), type = "i4")
        put(paste0("conv_", k, "_clen"), unlist(lapply(res, function(r) attr(r$out[[k]], "clen"))))
    }

    ## safe_chol branches through Vv_to_Cv: zero, 1x1, diagonal, PD, semidefinite (pivot), NA
    sc <- list(zero = c(0, 0, 0), diag = c(4, 0, 9), pd = c(4, 1, 3), psd = c(1, 1, 1),
               psd3 = c(1, 2, 3, 4, 6, 9), na = c(1, NA, 2), one = 2.25)
    fact("safechol_cases", names(sc))
    for (k in names(sc)) {
        r <- Vv_to_Cv(sc[[k]])
        put(paste0("safechol_", k), unname(r)); fact(paste0("safechol_", k, "_clen"), attr(r, "clen"))
    }

    ## mlist2vec: lower, upper, symmetric, general, atomic single matrix, integer
    ml <- list(lower = matrix(c(1, 2, 0, 3), 2), upper = matrix(c(1, 0, 2, 3), 2),
               sym = matrix(c(1, .5, .5, 2), 2), gen = matrix(c(1, 2, 3, 4), 2),
               mixed = list(matrix(c(1, 2, 0, 3), 2), matrix(5), matrix(c(1, 0, 0, 2, 3, 0, 4, 5, 6), 3)))
    fact("mlist2vec_cases", names(ml))
    for (k in names(ml)) {
        r <- mlist2vec(ml[[k]])
        put(paste0("mlist2vec_", k), unname(r)); fact(paste0("mlist2vec_", k, "_clen"), attr(r, "clen"))
    }

    ## vec2mlist / vec2STlist
    v <- c(1, 0.5, 2, 3, -1, 0.25, 0.75, 1.5, 4, 2)   # n = c(2, 1, 3)
    for (symm in c(TRUE, FALSE)) {
        L <- vec2mlist(v, n = c(2, 1, 3), symm = symm)
        fact(paste0("vec2mlist_", symm, "_names"), names(L))
        put(paste0("vec2mlist_", symm), unlist(L))
    }
    L1 <- vec2mlist(c(1, 0.5, 2)); fact("vec2mlist_noN_names", names(L1)); put("vec2mlist_noN", unlist(L1))
    vc <- c(1, 0.5, 2, 3, -1, 0.25, 0.75, 1.5, 4, 2)
    ST <- vec2STlist(vc, n = c(2, 1, 3)); fact("vec2STlist_names", names(ST)); put("vec2STlist", unlist(ST))
    ## R's misuse behaviour (warnings, no error)
    for (k in list(list("vec2mlist_bad", quote(vec2mlist(1:2))),
                   list("cv2sv_bad", quote(Cv_to_Sv(c(1, 2, 3), n = 3))))) {
        r <- catch(eval(k[[2]]))
        fact(paste0(k[[1]], "_warnings"), r$warnings)
        fact(paste0(k[[1]], "_error"), if (is.null(r$error)) "" else r$error)
    }
    finish("vcconv")
}

## ---- formulas: findbars, nobars, subbars, expandDoubleVerts, reOnly (lme4 exports) ----
## lme4's findbars/nobars/subbars/expandDoubleVerts/isNested warn once per session that
## they moved to reformulas (not ported, DESIGN Z2-2): warnings are muffled here.
FORMULAS <- c(
    "Reaction ~ Days + (Days | Subject)", "y ~ x + (1 | g) + (0 + x | h)", "y ~ (x || g)",
    "y ~ x + (x + z || g) + (1 | h)", "y ~ 1 + (1 | a/b)", "y ~ (1 | a:b)", "y ~ (1 | a * b)",
    "y ~ (1 | a/b/c)", "y ~ (x || a/b)", "y ~ x + diag(x | g)", "y ~ diag(x || g)",
    "y ~ x + cs(1 | g) + ar1(0 + f | g, hom = TRUE) + diag(x | a/b)", "y ~ x", "~(1 | g)",
    "y ~ (1 | g)", "~x + (1 | g)", "y ~ x * z + (x | g) + offset(w)",
    "log(y) ~ poly(x, 2) + (1 | g)", "log(y) ~ (1 | g)", "y ~ (x + I(x^2) | g) + (1 | g:h)",
    "cbind(incidence, size - incidence) ~ period + (1 | herd)",
    "x + (1 | g)", "(1 | g)", "(x | g) + (1 | h)", "x",
    "y ~ a + b + c + d + e + f + g + h + i + j + k + l + m + n + o + p + (1 | grp1) + (1 | grp2)")
formulas <- function() {
    start("formulas")
    fact("formulas", FORMULAS)
    dep <- function(x) if (is.null(x)) "NULL" else deparse1(x)
    for (k in seq_along(FORMULAS)) {
        f <- str2lang(FORMULAS[k])
        if (is.call(f) && identical(f[[1]], quote(`~`))) f <- eval(f)
        one <- function(key, expr) {
            r <- suppressWarnings(catch(expr))
            if (!is.null(r$error)) fact(paste0(key, "_error"), r$error)
            else if (is.list(r$value)) fact(key, vapply(r$value, dep, ""))
            else fact(key, dep(r$value))
            if (!is.null(r$value) && !is.list(r$value) && is.null(r$error) && is.language(r$value))
                fact(paste0(key, "_lines"), deparse(r$value))
        }
        one(paste0(k, "_findbars"), findbars(f))
        one(paste0(k, "_nobars"), nobars(f))
        one(paste0(k, "_subbars"), subbars(f))
        one(paste0(k, "_expandDoubleVerts"), expandDoubleVerts(f))
        if (inherits(f, "formula")) {
            one(paste0(k, "_reOnly"), reOnly(f))
            one(paste0(k, "_reOnly_response"), reOnly(f, response = TRUE))
        }
    }
    finish("formulas")
}

vcconv()
formulas()
cat("done\n")
