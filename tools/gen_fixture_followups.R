# Track Q: R fixtures for the follow-ups (influence, predict newdata, print lines).
# One dir per case: tests/fixtures/followups/<case>/ (format DESIGN D8; text facts
# in facts.txt, list items TAB-separated). Data: tests/data/<dataset>.csv read with
# the column classes recorded in facts.txt (col_class_*), as tools/gen_fixture_diagnostics.R.
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_followups.R
#
# influence cases ("infl_*"): a genuine lmer() fit, then influence(m, groups)
# (lme4 2.0-6 influence.merMod: update() refits without each group), every list
# element; dfbeta(, "fixed"), dfbeta(, "var.cov"), dfbetas, cooks.distance of the
# influence object; messages R printed during influence() (in order).
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)
stopifnot(packageVersion("lme4") == "2.1.0", packageVersion("Matrix") == "1.7.5")
OUT <- "tests/fixtures/followups"
DATA <- "tests/data"

CLASSES <- list(sleepstudy_na = c(Days = "numeric", Subject = "character", junk = "numeric"),
                sleepstudy_k = c(Days = "numeric", Subject = "character"),
                sleepstudy_r = c(Days = "numeric", Subject = "character", Days2 = "numeric",
                                 Days1e4 = "numeric"))

INFL <- list(
    list(case = "infl_ss_subject", data = "sleepstudy", form = Reaction ~ Days + (Days|Subject),
         REML = TRUE, groups = "Subject", hat = TRUE),
    list(case = "infl_ss_case_ml", data = "sleepstudy", form = Reaction ~ Days + (Days|Subject),
         REML = FALSE),
    ## numeric grouping column: numeric deleted values, numeric comparison in subset
    list(case = "infl_ss_days", data = "sleepstudy", form = Reaction ~ Days + (Days|Subject),
         REML = FALSE, groups = "Days"),
    ## (1|f) only: start given, so mkLmerDevfun skips its (1|f) start values
    list(case = "infl_dyestuff", data = "Dyestuff", form = Yield ~ 1 + (1|Batch),
         REML = TRUE, groups = "Batch", init = TRUE),
    ## two grouping factors: var.cov names "<group>:v[...]"
    list(case = "infl_penicillin", data = "Penicillin", form = diameter ~ 1 + (1|plate) + (1|sample),
         REML = TRUE, groups = "plate"),
    ## || : repeated factor names (Subject, Subject.1)
    list(case = "infl_doublebar", data = "sleepstudy", form = Reaction ~ Days + (Days||Subject),
         REML = FALSE, groups = "Subject"),
    ## weights + na.exclude, every row deleted in turn (incl. the NA rows)
    list(case = "infl_weights_na", data = "sleepstudy_na", form = Reaction ~ Days + (Days|Subject),
         REML = FALSE, args = alist(weights = w, na.action = na.exclude))
)

## ---- writers (as tools/gen_fixture_diagnostics.R) ------------------------------------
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

readData <- function(name, classes = NULL) {
    csv <- file.path(DATA, paste0(name, ".csv"))
    pkg <- if (is.null(classes) && exists(name, envir = asNamespace("lme4"))) get(name, envir = asNamespace("lme4"))
    d <- if (is.null(pkg)) read.csv(csv, colClasses = classes %||% CLASSES[[name]])
         else read.csv(csv, colClasses = vapply(pkg[names(read.csv(csv, nrows = 1))], function(v)
                       if (is.factor(v)) "character" else class(v)[1], ""))
    stopifnot(!any(vapply(d, rclass, "") == "factor"))
    d
}

## a genuine lmer() call on the CSV data; the shared head of every case
fitCase <- function(cs, d) {
    call <- as.call(c(list(quote(lmer), cs$form, data = quote(d), REML = cs$REML), cs$args))
    list(m = eval(call), call = call)
}

startCase <- function(cs, d, call) {
    out <- file.path(OUT, cs$case)
    dir.create(out, showWarnings = FALSE, recursive = TRUE)
    unlink(list.files(out, pattern = "[.](f8|i4|txt)$", full.names = TRUE))
    allc <- vapply(d, rclass, "")
    argtxt <- vapply(cs$args, function(a) paste(deparse(a), collapse = " "), "")
    txt <- c(paste0("formula\t", deparse1(cs$form, collapse = " ")),
             paste0("data\t", cs$data, ".csv"), paste0("REML\t", cs$REML),
             paste0("col_class_", names(allc), "\t", allc),
             if (length(argtxt)) paste0("arg_", names(argtxt), "\t", argtxt))
    list(out = out, txt = txt, w = mkPut(out))
}

finish <- function(cs, st, call, txt) {
    writeLines(c(paste0("# ", cs$case, ": ", deparse1(call, collapse = " "), " on ", cs$data,
                        ".csv, lme4 2.1-0, Matrix 1.7-5, R 4.5.3; tools/gen_fixture_followups.R"),
                 st$w$manifest()), file.path(st$out, "manifest.txt"))
    writeLines(txt, file.path(st$out, "facts.txt"))
    cat(cs$case, "ok\n")
}

runInfl <- function(cs) {
    d <- readData(cs$data, cs$classes)
    f <- fitCase(cs, d); m <- f$m
    st <- startCase(cs, d, f$call); put <- st$w$put; txt <- st$txt
    fact <- function(key, v) txt <<- c(txt, paste0(key, "\t", tabs(v)))
    put("fixef", fixef(m)); put("theta", getME(m, "theta")); put("sigma", sigma(m))
    msgs <- character()
    inf <- withCallingHandlers(
        if (is.null(cs$groups)) influence(m) else influence(m, groups = cs$groups),
        message = function(c) { msgs <<- c(msgs, conditionMessage(c)); invokeRestart("muffleMessage") })
    if (!is.null(cs$groups)) fact("groups_arg", cs$groups)
    fact("names", names(inf))
    put("fixed", inf[[1]]); fact("fixed_names", names(inf[[1]]))
    put("fixed_sub", inf[[2]], "f8", dim(inf[[2]])); fact("rownames", rownames(inf[[2]]))
    put("vc", inf[[3]]); fact("vc_names", names(inf[[3]]))
    put("vc_sub", inf[[4]], "f8", dim(inf[[4]]))
    stopifnot(identical(colnames(inf[[4]]), names(inf[[3]])))
    put("vcov", inf[[5]], "f8", dim(inf[[5]]))
    V <- array(unlist(inf[[6]]), c(dim(inf[[5]]), length(inf[[6]]))); put("vcov_sub", V, "f8", dim(V))
    fact("groups", inf$groups); fact("deleted", inf$deleted); fact("deleted_class", class(inf$deleted))
    put("converged", inf$converged, "i4"); put("function_evals", inf$function.evals)
    put("dfbeta_fixed", dfbeta(inf), "f8", dim(dfbeta(inf)))
    db <- dfbeta(inf, which = "var.cov"); put("dfbeta_varcov", db, "f8", dim(db))
    dbs <- tryCatch(dfbetas(inf), error = conditionMessage)   # p = 1: R's error
    if (is.character(dbs)) fact("dfbetas_error", dbs) else put("dfbetas", dbs, "f8", dim(dbs))
    cd <- cooks.distance(inf); put("cooks", cd)
    fact("cooks_names", if (is.null(names(cd))) "NULL" else names(cd))
    txt <- c(txt, paste0("messages\t", tabs(gsub("\n", "\\\\n", msgs))))
    if (isTRUE(cs$init)) {   # mkLmerDevfun's theta after its one devfun call, with / without start
        df <- update(m, devFunOnly = TRUE)
        put("init_theta_nostart", environment(df)$pp$theta + 0)
        df <- update(m, devFunOnly = TRUE, start = list(theta = getME(m, "theta")))
        put("init_theta_start", environment(df)$pp$theta + 0)
    }
    if (isTRUE(cs$hat)) {
        h <- influence(m, do.coef = FALSE)
        stopifnot(identical(names(h), "hat"), identical(h$hat, hatvalues(m)))
        put("hat", h$hat)
    }
    finish(cs, st, f$call, txt)
}

for (cs in INFL) runInfl(cs)

## start= (lme4 2.0-6 getStart, nAGQ = 0): a numeric start and a list(par =, theta =)
## (message), the fits; the error messages of invalid starts
runStart <- function() {
    cs <- list(case = "start_ss", data = "sleepstudy", form = Reaction ~ Days + (Days|Subject), REML = FALSE)
    d <- readData(cs$data)
    f <- fitCase(cs, d); m <- f$m
    st <- startCase(cs, d, f$call); put <- st$w$put; txt <- st$txt
    fact <- function(key, v) txt <<- c(txt, paste0(key, "\t", tabs(v)))
    s1 <- c(0.5, 0.1, 0.4)
    m1 <- update(m, start = s1)
    put("start_num", s1); put("num_theta", getME(m1, "theta")); put("num_fixef", fixef(m1))
    put("num_feval", m1@optinfo$feval)
    msgs <- character()
    m2 <- withCallingHandlers(update(m, start = list(par = s1, theta = c(1, 0, 1))),
        message = function(c) { msgs <<- c(msgs, conditionMessage(c)); invokeRestart("muffleMessage") })
    stopifnot(identical(getME(m2, "theta"), getME(m1, "theta")))
    txt <- c(txt, paste0("both_messages\t", tabs(gsub("\n", "\\\\n", msgs))))
    err <- function(s) tryCatch({update(m, start = s); "no error"}, error = conditionMessage)
    fact("err_fixef", err(list(fixef = 1)))
    fact("err_two", err(list(a = 1, b = 2)))
    fact("err_length", err(c(1, 2)))
    finish(cs, st, f$call, txt)
}
runStart()

## ---- predict(m, newdata) with NA (na.action = na.pass, predict's default) and
## factor columns (explicit levels, in another order, with unused levels).
## newdata sets: nd_<set>_<col> values (double: binary .f8, else facts), ndclass_<set>_<col>,
## ndlevels_<set>_<col> (facts);
## calls: call_<k> = set, then arguments as name=deparsed value; result pred_<k> or
## error_<k> (R's condition message).
CAKE <- c(replicate = "integer", recipe = "character", temp = "numeric", angle = "numeric")
ND <- list(
    a = data.frame(Days = c(1, NA, 3, 4, 5), Subject = c("308", NA, "309", "999", NA)),
    b = data.frame(Days = c(1, NA, 3), Subject = c("308", "308", "309")),
    c = data.frame(Days = c(1, 2, 3), Subject = c("308", NA, "309")),
    f = data.frame(Days = c(0, 1, 2, 3), Subject = factor(c("308", "372", "308", "309"),
                                                         levels = c("372", "999", "308", "309"))),
    k = data.frame(recipe = factor(c("A", "C", "B", "B", "C"), levels = c("C", "Z", "B", "A")),
                   temp = c(175, NA, 185, 205, 215), replicate = c(1L, 2L, 3L, NA, 16L)),
    ## NA in a fixed factor: get.orig.levs makes NA a new level, X gets a column too many
    k2 = data.frame(recipe = c("A", NA), temp = c(175, 185), replicate = c(1L, 2L)),
    n = data.frame(recipe = c("A", "D"), temp = c(175, 185), replicate = c(1L, 2L)),
    p = data.frame(plate = c("a", NA, "b", NA), sample = c(NA, "A", "B", NA)),
    ## many rows, one NA: R's X %*% beta takes simple_matprod (long double) for all
    r = local({ set.seed(42); n <- 2000
        data.frame(recipe = sample(c("A", "B", "C"), n, TRUE), temp = c(NA, runif(n - 1, 170, 230)),
                   replicate = sample(1:15, n, TRUE)) })
)
PRED <- list(
    list(case = "pred_ss", data = "sleepstudy", form = Reaction ~ Days + (Days|Subject), REML = TRUE,
         calls = list(list("a"), list("a", allow.new.levels = TRUE), list("a", re.form = NA),
                      list("b"), list("b", re.form = ~(1|Subject)), list("b", random.only = TRUE),
                      list("c"), list("c", allow.new.levels = TRUE),
                      list("c", allow.new.levels = TRUE, random.only = TRUE),
                      list("f"), list("f", re.form = NA))),
    list(case = "pred_intercept", data = "sleepstudy", form = Reaction ~ Days + (1|Subject), REML = TRUE,
         calls = list(list("c"), list("c", allow.new.levels = TRUE))),
    list(case = "pred_cake", data = "cake", form = angle ~ recipe + temp + (1|replicate), REML = TRUE,
         classes = CAKE,
         calls = list(list("k", allow.new.levels = TRUE), list("k", re.form = NA), list("k"),
                      list("n", re.form = NA), list("k2", re.form = NA))),
    ## the fit's factor has explicit levels (C, A, B): treatment contrasts against C
    list(case = "pred_cake_levels", data = "cake", form = angle ~ recipe + temp + (1|replicate),
         REML = TRUE, classes = CAKE, levels = list(recipe = c("C", "A", "B")),
         calls = list(list("k", allow.new.levels = TRUE), list("n", re.form = NA))),
    list(case = "pred_crossed", data = "Penicillin", form = diameter ~ 1 + (1|plate) + (1|sample),
         REML = TRUE, calls = list(list("p"), list("p", allow.new.levels = TRUE),
                                   list("p", allow.new.levels = TRUE, re.form = ~(1|sample)))),
    list(case = "pred_cake_matprod", data = "cake", form = angle ~ recipe * temp + (1|replicate),
         REML = TRUE, classes = CAKE, calls = list(list("r", re.form = NA), list("r")))
)

runPred <- function(cs) {
    d <- readData(cs$data, cs$classes)
    for (v in names(cs$levels)) d[[v]] <- factor(d[[v]], levels = cs$levels[[v]])
    f <- fitCase(cs, d); m <- f$m
    st <- startCase(cs, d, f$call); put <- st$w$put; txt <- st$txt
    fact <- function(key, v) txt <<- c(txt, paste0(key, "\t", tabs(v)))
    for (v in names(cs$levels)) fact(paste0("levels_", v), levels(d[[v]]))
    put("fixef", fixef(m)); put("theta", getME(m, "theta")); put("sigma", sigma(m))
    sets <- unique(vapply(cs$calls, `[[`, "", 1))
    for (s in sets) {
        nd <- ND[[s]]
        for (cn in names(nd)) {
            v <- nd[[cn]]
            fact(paste0("ndclass_", s, "_", cn), rclass(v))
            if (is.factor(v)) fact(paste0("ndlevels_", s, "_", cn), levels(v))
            if (is.double(v)) put(paste0("nd_", s, "_", cn), v)     # exact: binary
            else fact(paste0("nd_", s, "_", cn), as.character(v))
        }
    }
    for (k in seq_along(cs$calls)) {
        cl <- cs$calls[[k]]
        args <- cl[-1]
        fact(paste0("call_", k), c(cl[[1]], if (length(args))
            paste0(names(args), "=", vapply(args, function(a) deparse1(a), ""))))
        p <- tryCatch(do.call(predict, c(list(m, newdata = ND[[cl[[1]]]]), args)),
                      error = function(e) structure(conditionMessage(e), class = "err"))
        if (inherits(p, "err")) fact(paste0("error_", k), unclass(p))
        else { put(paste0("pred_", k), p); fact(paste0("prednames_", k), names(p)) }
    }
    finish(cs, st, f$call, txt)
}
for (cs in PRED) runPred(cs)

## ---- summary/print text of fits with weights, offset, subset, na.action, and with
## fit warnings (rank-deficient X dropped, X on very different scales): R's printed
## text, captured; the fit's own messages/warnings at fit time.
F1 <- Reaction ~ Days + (Days|Subject)
TXT <- list(
    list(case = "txt_weights_reml", data = "sleepstudy_k", form = F1, REML = TRUE, args = alist(weights = w)),
    list(case = "txt_offset_ml", data = "sleepstudy_k", form = F1, REML = FALSE, args = alist(offset = off)),
    list(case = "txt_subset", data = "sleepstudy_k", form = F1, REML = FALSE, args = alist(subset = obs > 15)),
    list(case = "txt_all_na", data = "sleepstudy_na", form = F1, REML = TRUE,
         args = alist(weights = w, offset = off, subset = obs > 15, na.action = na.exclude)),
    list(case = "txt_rankdef", data = "sleepstudy_r", form = Reaction ~ Days + Days2 + (Days|Subject), REML = TRUE),
    list(case = "txt_scalex", data = "sleepstudy_r", form = Reaction ~ Days1e4 + (1|Subject), REML = FALSE),
    list(case = "txt_rankdef_scalex", data = "sleepstudy_r", form = Reaction ~ Days1e4 + Days2 + (1|Subject),
         REML = FALSE),
    list(case = "txt_rescale", data = "sleepstudy_r", form = Reaction ~ Days1e4 + (1|Subject), REML = FALSE,
         args = alist(control = lmerControl(check.scaleX = "warn+rescale")), print_only = TRUE)
)
runTxt <- function(cs) {
    d <- readData(cs$data, cs$classes)
    cond <- character()
    f <- withCallingHandlers(fitCase(cs, d),
        message = function(c) { cond <<- c(cond, paste0("message: ", conditionMessage(c)))
                                invokeRestart("muffleMessage") },
        warning = function(c) { cond <<- c(cond, paste0("warning: ", conditionMessage(c)))
                                invokeRestart("muffleWarning") })
    m <- f$m
    st <- startCase(cs, d, f$call); put <- st$w$put; txt <- st$txt
    put("fixef", fixef(m)); put("theta", getME(m, "theta")); put("sigma", sigma(m))
    txt <- c(txt, paste0("fit_conditions\t", tabs(gsub("\n", "\\\\n", cond))))
    writeLines(capture.output(print(m)), file.path(st$out, "print.txt"))
    if (!isTRUE(cs$print_only))
        writeLines(capture.output(print(summary(m))), file.path(st$out, "summary.txt"))
    finish(cs, st, f$call, txt)
}
for (cs in TXT) runTxt(cs)
