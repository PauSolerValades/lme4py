# Track I: R fixtures for the fixed-effects part of lmer formulas (WP-FIX).
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_fixed.R
#
# Writes tests/fixtures/fixed/<case>/ (format DESIGN D8; text facts in facts.txt),
# tests/fixtures/fixed/{terms,deparse}.txt and contr_poly/, and the new data files
# tests/data/fixed_cake.csv, tests/data/fixed_arabidopsis.csv (sleepstudy.csv is
# only checked). Per case:
#  1. lFormula(form, df, REML = FALSE, contrasts = ...): X (values + colnames), y
#     (model.response, R class kept as a fact), offset (model.offset(fr)).
#  2. every devfun call of a genuine lmer(form, df, REML = FALSE, contrasts = ...),
#     traced with base::trace() by tools/gen_fixture_shapes.R's helpers (evaluated
#     from that file, not copied); the traced fit is identical() to an untraced one
#     and to a fit on the CSV read-back data.
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)
stopifnot(packageVersion("lme4") == "2.1.0", packageVersion("nloptr") == "2.2.1",
          packageVersion("reformulas") == "0.4.4", getRversion() == "4.5.3")
OUT <- "tests/fixtures/fixed"
DATA <- "tests/data"

## ---- helpers from tools/gen_fixture_shapes.R (tracing, writers) ----------------
HELPERS <- c("PHASES", "tr", "setPhase", "stepOf", "ns", "nlo", "at_init", "at_opt",
             "at_reset", "at_edge", "TRACED", "install_traces", "mkPut", "fmt", "rclass")
for (e in parse("tools/gen_fixture_shapes.R", keep.source = FALSE))
    if (is.call(e) && identical(e[[1]], as.name("<-")) && as.character(e[[2]]) %in% HELPERS)
        eval(e, globalenv())
stopifnot(all(vapply(HELPERS, exists, NA)), length(at_edge) == 1L)
rclass <- function(v) if (is.ordered(v)) "ordered" else if (is.factor(v)) "factor" else class(v)[1]

## ---- data -------------------------------------------------------------------------
asInt <- function(f) { stopifnot(identical(levels(f), as.character(seq_along(levels(f)))))
                       as.integer(as.character(f)) }
DATASETS <- list(
    sleepstudy = list(csv = "sleepstudy.csv", df = sleepstudy, existing = TRUE),
    ## cake$replicate: integer it labels (levels 1..15 in numeric order, as shapes/cake)
    cake = list(csv = "fixed_cake.csv",
                df = transform(cake, replicate = asInt(replicate))),
    ## explicit (non-sorted) factor levels: recipe releveled C, A, D, B, where D is
    ## unused (model.frame drops it: drop.unused.levels = TRUE) (D9 B2 "later")
    cake_relevel = list(csv = "fixed_cake_relevel.csv",
                        df = transform(cake, replicate = asInt(replicate),
                                       recipe = factor(recipe, levels = c("C", "A", "D", "B")))),
    ## Arabidopsis subset; 'clipped' is a logical covariate made from amd (Track I)
    arabidopsis = list(csv = "fixed_arabidopsis.csv",
                       df = with(Arabidopsis, data.frame(total.fruits, amd, status, nutrient, gen,
                                                         clipped = amd == "clipped"))))
readBack <- function(ds) {
    df <- ds$df; csv <- file.path(DATA, ds$csv)
    cls <- vapply(df, rclass, "")
    if (!isTRUE(ds$existing)) write.csv(df, csv, row.names = FALSE)
    back <- read.csv(csv, colClasses = ifelse(cls %in% c("factor", "ordered"), "character", cls))
    stopifnot(identical(names(back), names(df)))
    for (nm in names(df)) {
        v <- df[[nm]]
        if (is.factor(v)) back[[nm]] <- factor(back[[nm]], levels = levels(v), ordered = is.ordered(v))
        stopifnot(identical(back[[nm]], v))
    }
    list(back = back, cls = cls, csv = csv)
}
DS <- lapply(DATASETS, readBack)

## ---- cases ------------------------------------------------------------------------
CM <- matrix(c(1, 0, -1, 0.5, 1, -1.5), 3, 2)      # a numeric contrast matrix (no colnames)
CASES <- list(
    ## WP-FIX 1: interactions
    list(case = "interact_num_fac", data = "cake", form = angle ~ recipe * temp + (1|replicate)),
    list(case = "interact_colon",   data = "cake", form = angle ~ recipe:temp + (1|replicate)),
    list(case = "interact_fac_fac", data = "arabidopsis", form = total.fruits ~ amd * status + (1|gen)),
    list(case = "interact_power",   data = "arabidopsis",
         form = total.fruits ~ (amd + status + nutrient)^2 + (1|gen)),
    list(case = "nest_slash",       data = "cake", form = angle ~ recipe/temp + (1|replicate)),
    list(case = "nest_in",          data = "cake", form = angle ~ temp %in% recipe + (1|replicate)),
    ## WP-FIX 2: no intercept, term subtraction
    list(case = "zero_plus",        data = "cake", form = angle ~ 0 + recipe + temp + (1|replicate)),
    list(case = "minus_one",        data = "sleepstudy", form = Reaction ~ Days - 1 + (Days|Subject)),
    list(case = "no_fixed",         data = "sleepstudy", form = Reaction ~ 0 + (1|Subject)),
    list(case = "subtract",         data = "cake", form = angle ~ recipe * temp - recipe + (1|replicate)),
    ## WP-FIX 3: I(), arithmetic, math functions, transformed response
    list(case = "I_square",         data = "sleepstudy", form = Reaction ~ Days + I(Days^2) + (Days|Subject)),
    list(case = "I_arith",          data = "sleepstudy",
         form = Reaction ~ I(Days/2 - 1) + I(-Days^3/10) + (1|Subject)),
    list(case = "math_log",         data = "sleepstudy", form = Reaction ~ log(Days + 1) + (1|Subject)),
    list(case = "math_exp_sqrt_abs", data = "sleepstudy",
         form = Reaction ~ exp(Days/10) + sqrt(Days) + abs(Days - 4.5) + (1|Subject)),
    list(case = "math_more",        data = "sleepstudy",
         form = Reaction ~ log10(Days + 1) + log2(Days + 3) + log1p(Days^2) + expm1(Days/7) +
             log(Days + 2, base = 3) + (1|Subject)),
    list(case = "log_response",     data = "sleepstudy", form = log(Reaction) ~ Days + (Days|Subject)),
    list(case = "sqrt_response_int", data = "cake", form = sqrt(angle) ~ recipe + temp + (1|replicate)),
    list(case = "logic_ops",        data = "sleepstudy",
         form = Reaction ~ I(Days > 2 & Days < 7) + I(!(Days > 4) & Days != 1) + (1|Subject)),
    list(case = "factor_compare",   data = "arabidopsis",
         form = total.fruits ~ I(status == "Normal") + I(amd != "clipped") + nutrient + (1|gen)),
    list(case = "int_arith",        data = "arabidopsis",
         form = I(total.fruits + 1L) ~ I(nutrient * 2L - 1L) + amd + (1|gen)),   # labels: "2", not "2L"
    list(case = "misc_fns",         data = "sleepstudy",
         form = Reaction ~ log(Days + 1, 2) + I(Days * pi) + as.factor(Days > 4) + (1|Subject)),
    list(case = "scaleX_warning",   data = "cake", form = angle ~ recipe + I(temp^3) + (1|replicate)),
    ## WP-FIX 4: poly, scale
    list(case = "poly2",            data = "sleepstudy", form = Reaction ~ poly(Days, 2) + (Days|Subject)),
    list(case = "poly3_raw",        data = "sleepstudy",
         form = Reaction ~ poly(Days, 3, raw = TRUE) + (1|Subject)),
    list(case = "poly_cake",        data = "cake", form = angle ~ recipe + poly(temp, degree = 4) + (1|replicate)),
    list(case = "scale",            data = "sleepstudy", form = Reaction ~ scale(Days) + (Days|Subject)),
    ## WP-FIX 5: ordered factors, other contrasts
    list(case = "ordered_col",      data = "cake", form = angle ~ recipe + temperature + (1|replicate)),
    list(case = "ordered_fn",       data = "cake", form = angle ~ recipe * ordered(temp) + (1|replicate)),
    list(case = "factor_fn",        data = "cake", form = angle ~ recipe + factor(temp) + (1|replicate)),
    list(case = "ordered_nointercept", data = "cake", form = angle ~ 0 + temperature + recipe + (1|replicate)),
    list(case = "explicit_levels",  data = "cake_relevel", form = angle ~ recipe * temp + (1|replicate)),
    list(case = "contr_sum",        data = "cake", form = angle ~ recipe * temp + (1|replicate),
         contrasts = list(recipe = "contr.sum")),
    list(case = "contr_helmert",    data = "cake", form = angle ~ recipe + temperature + (1|replicate),
         contrasts = list(recipe = "contr.helmert", temperature = "contr.treatment")),
    list(case = "contr_SAS",        data = "arabidopsis", form = total.fruits ~ amd * status + (1|gen),
         contrasts = list(status = "contr.SAS")),
    list(case = "contr_poly_unordered", data = "cake", form = angle ~ recipe + temp + (1|replicate),
         contrasts = list(recipe = "contr.poly")),
    list(case = "contr_matrix",     data = "cake", form = angle ~ recipe + temp + (1|replicate),
         contrasts = list(recipe = CM)),
    ## WP-FIX 6: '.', offset()
    list(case = "dot",              data = "sleepstudy", form = Reaction ~ . + (1|Subject)),
    list(case = "offset",           data = "sleepstudy",
         form = Reaction ~ Days + offset(Days * 2) + (Days|Subject)),
    ## WP-FIX 7: logical covariates (a logical column; a logical expression)
    list(case = "logical_col",      data = "arabidopsis", form = total.fruits ~ clipped * nutrient + (1|gen)),
    list(case = "logical_expr",     data = "sleepstudy", form = Reaction ~ Days + I(Days > 4) + (Days|Subject)))

ctext <- function(v) if (is.character(v)) v else
    paste0("matrix ", nrow(v), " ", ncol(v), " ", paste(sprintf("%.17g", v), collapse = " "))

run <- function(cs) {
    form <- cs$form; out <- file.path(OUT, cs$case)
    df <- DATASETS[[cs$data]]$df; rb <- DS[[cs$data]]
    ctr <- cs$contrasts
    lfw <- character()
    lf <- withCallingHandlers(lFormula(form, df, REML = FALSE, contrasts = ctr),
                              warning = function(w) { lfw <<- c(lfw, conditionMessage(w))
                                                      invokeRestart("muffleWarning") })
    lfb <- lFormula(form, rb$back, REML = FALSE, contrasts = ctr)
    stopifnot(identical(lf$X, lfb$X))
    y <- model.response(lf$fr); off <- model.offset(lf$fr)
    m0 <- lmer(form, df, REML = FALSE, contrasts = ctr)
    mb <- lmer(form, rb$back, REML = FALSE, contrasts = ctr)
    stopifnot(identical(fixef(mb), fixef(m0)), identical(getME(mb, "theta"), getME(m0, "theta")),
              identical(mb@optinfo, m0@optinfo))
    suppressMessages(install_traces())
    tr$phase <- NA_integer_; tr$theta <- list(); tr$dev <- numeric(); tr$ph <- integer()
    tr$opts <- NULL
    m <- lmer(form, df, REML = FALSE, contrasts = ctr)
    for (f in TRACED) suppressMessages(untrace(f, where = ns))
    stopifnot(identical(fixef(m), fixef(m0)), identical(getME(m, "theta"), getME(m0, "theta")),
              identical(m@optinfo, m0@optinfo), !anyNA(tr$ph))
    th <- do.call(cbind, tr$theta)
    mr <- suppressWarnings(suppressMessages(lmer(form, df, contrasts = ctr)))     # REML (default), untraced
    cat(sprintf("%-22s p=%2d calls %3d feval %3d\n", cs$case, ncol(lf$X), length(tr$dev),
                m@optinfo$feval))

    dir.create(out, showWarnings = FALSE, recursive = TRUE)
    unlink(list.files(out, pattern = "[.](f8|i4|txt)$", full.names = TRUE))
    w <- mkPut(out); put <- w$put
    put("X", lf$X, "f8", dim(lf$X))
    put("y", y, "f8")
    if (!is.null(off)) put("offset", off, "f8")
    put("theta0", lf$reTrms$theta, "f8")
    put("trace_theta", th, "f8", dim(th))
    put("trace_deviance", tr$dev, "f8")
    put("trace_phase", tr$ph, "i4")
    oi <- m@optinfo
    put("optinfo_feval", oi$feval, "i4")
    put("optinfo_conv_opt", oi$conv$opt, "i4")
    put("optinfo_val", oi$val, "f8")
    if (!is.null(oi$derivs)) {          # NULL on a singular fit (checkConv skips them)
        put("optinfo_derivs_gradient", oi$derivs$gradient, "f8")
        put("optinfo_derivs_Hessian", oi$derivs$Hessian, "f8", dim(oi$derivs$Hessian))
    }
    put("fixef", fixef(m), "f8")
    put("theta", getME(m, "theta"), "f8")
    put("sigma", sigma(m), "f8")
    put("logLik", as.numeric(logLik(m)), "f8")
    put("deviance", deviance(m), "f8")
    put("reml_fixef", fixef(mr), "f8")
    put("reml_theta", getME(mr, "theta"), "f8")
    put("reml_sigma", sigma(mr), "f8")
    put("reml_REMLcrit", REMLcrit(mr), "f8")
    writeLines(c(
        paste0("# ", cs$case, ": ", deparse1(form), " on ", rb$csv,
               ", ML, lme4 2.1-0, reformulas 0.4.4, nloptr 2.2.1 (NLopt 2.11.0), R 4.5.3; tools/gen_fixture_fixed.R"),
        "# X, y (model.response), offset (model.offset, if any), theta0: lFormula(); trace_*: every devfun call of a genuine lmer(); reml_*: lmer() with REML (default), untraced",
        paste0("# trace_phase codes: ", paste(PHASES, names(PHASES), sep = "=", collapse = " ")),
        w$manifest()), file.path(out, "manifest.txt"))
    df0 <- DATASETS[[cs$data]]$df
    txt <- c(
        paste0("formula\t", deparse1(form)),
        paste0("data\t", basename(rb$csv)),
        paste0("col_class_", names(rb$cls), "\t", rb$cls),
        unlist(lapply(names(df0), function(nm) if (is.factor(df0[[nm]]))
            paste0("col_levels_", nm, "\t", paste(levels(df0[[nm]]), collapse = "\x1f")))),
        if (length(ctr)) paste0("contrasts_", names(ctr), "\t", vapply(ctr, ctext, "")),
        paste0("y_class\t", class(y)[1]),
        paste0("lFormula_warnings\t", paste(gsub("\n", "\\n", lfw, fixed = TRUE), collapse = "\x1f")),
        paste0("X_colnames\t", paste(colnames(lf$X), collapse = "\x1f")),
        paste0("optinfo_message\t", oi$message),
        paste0("optinfo_conv_lme4\t", paste(names(unlist(oi$conv$lme4)), unlist(oi$conv$lme4),
                                           sep = "=", collapse = " | ")),
        paste0("optinfo_warnings_count\t", length(oi$warnings)))
    writeLines(txt, file.path(out, "facts.txt"))
}
for (cs in CASES) run(cs)

## ---- terms.formula and deparse, formula by formula (text facts) -------------------
TERMS <- c("y ~ a", "y ~ a + b", "y ~ b + a", "y ~ a*b", "y ~ a:b", "y ~ b:a + a",
           "y ~ a*b*c", "y ~ a*b*c - a:b", "y ~ (a + b + c)^2", "y ~ (a + b + c)^3 - 1",
           "y ~ a/b", "y ~ a/b/c", "y ~ a/(b + c)", "y ~ a %in% b", "y ~ (a + b) %in% c",
           "y ~ a*b - a", "y ~ a*b - b - 1", "y ~ 0 + a", "y ~ -1 + a", "y ~ a - 1",
           "y ~ a + 0", "y ~ a - 1 + 1", "y ~ 1", "y ~ 0", "y ~ a + b - a", "y ~ a + a + a:b + b:a",
           "y ~ a*b + c:a - b", "y ~ (a + b)*(c + d)", "y ~ a:b:c + a", "y ~ a + offset(o)",
           "y ~ offset(o) + a*b + offset(o2)", "log(y) ~ log(a + 1) + I(a^2) + a:I(b > 2)",
           "y ~ poly(a, 2) + scale(b)", "y ~ (a + b)^2 - a:b", "y ~ a + (b)",
           "y ~ -a + b", "y ~ a + b %in% a", "y ~ (a:b)^2", "y ~ a + I(a + b):c",
           "y ~ I(a * 2L) + poly(b, 2L)")
term_line <- function(s) {
    t <- terms(as.formula(s))
    fa <- attr(t, "factors")
    ## as model.c's deparse1line (SIMPLEDEPARSE: 2L -> "2", backticks)
    vars <- vapply(as.list(attr(t, "variables"))[-1], function(v)
        paste(deparse(v, width.cutoff = 500L, backtick = TRUE, control = NULL), collapse = " "), "")
    paste(s, paste(attr(t, "term.labels"), collapse = "\x1f"), attr(t, "intercept"),
          attr(t, "response"), paste(vars, collapse = "\x1f"),
          paste(if (length(fa)) fa else integer(), collapse = " "),
          paste(attr(t, "order"), collapse = " "), paste(attr(t, "offset"), collapse = " "),
          sep = "\t")
}
dir.create(OUT, showWarnings = FALSE)
writeLines(c("# formula\tterm.labels (\\x1f-separated)\tintercept\tresponse\tvariables (deparse, control = NULL)\tfactors (column-major)\torder\toffset (1-based)",
             vapply(TERMS, term_line, "")), file.path(OUT, "terms.txt"))
DEPARSE <- c("y~x", "log(y)~I(x^2)+log(x+1)", "y ~ x/2 + x*2 + x-2 + x^2 + x:z + x %in% z",
             "~ -x + !z + (x)", "f(x, 2, raw=TRUE, base = 1e-10)",
             "c(1, 2L, 0.5, 100000, 123456, 1e5, 0.0001, 0.001, 1/3, 1e15, 1e-300, 2.50, -3)",
             "x == 1 & z != 2 | w <= 3 && v >= 4 || u < 5 & t > 6", "x %% 2 + x %/% 3",
             "a ~ b | c", "a ~ (b || c)", "x**2", "y ~ .", "f(g(h(x)))", "-1 + -x^-2",
             "c(TRUE, FALSE, T)", "f(\"a\", 'b')", "c(3.14159265358979, 2.718281828459045, 1e-5)")
writeLines(c("# text\tdeparse1(str2lang(text))",
             paste(DEPARSE, vapply(DEPARSE, function(s) deparse1(str2lang(s)), ""), sep = "\t")),
           file.path(OUT, "deparse.txt"))

## ---- contr.poly(n), contrasts=TRUE, n = 2..12 (binary) ----------------------------------
out <- file.path(OUT, "contr_poly"); dir.create(out, showWarnings = FALSE)
unlink(list.files(out, full.names = TRUE)); w <- mkPut(out)
for (n in 2:12) w$put(paste0("contr_poly_", n), contr.poly(n), "f8", c(n, n - 1L))
writeLines(c("# contr.poly(n) for n = 2..12, R 4.5.3 (OpenBLAS); tools/gen_fixture_fixed.R",
             w$manifest()), file.path(out, "manifest.txt"))

## ---- R facts used by the Python tests (no files) ---------------------------------------
err <- function(expr) tryCatch({expr; "no error"}, error = function(e) conditionMessage(e))
stopifnot(identical(err(lFormula(Reaction ~ log(Days) + (Days|Subject), sleepstudy)),
                    "NA/NaN/Inf in foreign function call (arg 1)"))
## any `|` is a random-effects bar for lme4, even inside I(): R stops
stopifnot(grepl("^couldn't evaluate grouping factor Days == 9 within model frame",
                err(lFormula(Reaction ~ I(Days > 4 | Days == 9) + (1|Subject), sleepstudy))))
cat("done\n")
