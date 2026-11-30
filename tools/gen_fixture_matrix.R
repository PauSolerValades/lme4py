# Track T: combination matrix, post-fit functions x fit options, from genuine R calls.
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_matrix.R
# Out: tests/fixtures/matrix/<config>/ (one dir per fit configuration; format D8:
#      manifest.txt + .f8/.i4; facts.txt key<TAB>v1<TAB>v2..., doubles %.17g, NA literal;
#      <cell>.txt = R's printed text, capture.output()).
# A cell = one post-fit function on one fit configuration. Per cell: status_<cell>
# (ok / error), error_<cell> (R's conditionMessage), cond_<cell> (warnings and
# messages R signalled, in order) and the values (arrays <cell>_*).
# Selection (docs/tracks/TRACK_T_NOTES.md): every function on every configuration,
# except allFit (only configurations whose options allFit must carry over).
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)
stopifnot(packageVersion("lme4") == "2.1.0", packageVersion("Matrix") == "1.7.5",
          packageVersion("nloptr") == "2.2.1", packageVersion("minqa") == "1.2.8",
          packageVersion("boot") == "1.3.32",
          getOption("width") == 80L, getOption("digits") == 7L)
OUT <- "tests/fixtures/matrix"
DATA <- "tests/data"

CLS <- list(
    sleepstudy_k  = c(Reaction = "numeric", Days = "numeric", Subject = "character",
                      obs = "integer", w = "numeric", off = "numeric"),
    sleepstudy_na = c(Reaction = "numeric", Days = "numeric", Subject = "character",
                      obs = "integer", w = "numeric", off = "numeric", junk = "numeric"),
    sleepstudy_x  = c(Reaction = "numeric", Days = "numeric", Subject = "character",
                      Half = "character", x2 = "numeric", Phase = "character", fDays = "character"),
    cake          = c(angle = "numeric", recipe = "character", temp = "numeric", replicate = "integer"),
    Penicillin    = c(diameter = "numeric", plate = "character", sample = "character"),
    Pastes        = c(strength = "numeric", batch = "character", cask = "character"))

F1 <- Reaction ~ Days + (Days | Subject)
## cfg: name; data; form; REML; args (lmer arguments, as written by a user);
## red: update() formula of the smaller model for anova(); grp: influence(groups=);
## allfit: run allFit
CFG <- list(
    list(cfg = "ss_reml", data = "sleepstudy_k", form = F1, REML = TRUE, allfit = TRUE),
    list(cfg = "ss_w_reml", data = "sleepstudy_k", form = F1, REML = TRUE,
         args = alist(weights = w), allfit = TRUE),
    list(cfg = "ss_w_ml", data = "sleepstudy_k", form = F1, REML = FALSE, args = alist(weights = w)),
    list(cfg = "ss_off_reml", data = "sleepstudy_k", form = F1, REML = TRUE,
         args = alist(offset = off), allfit = TRUE),
    list(cfg = "ss_sub_ml", data = "sleepstudy_k", form = F1, REML = FALSE,
         args = alist(subset = obs > 15), allfit = TRUE),
    list(cfg = "ss_naexcl_reml", data = "sleepstudy_na", form = F1, REML = TRUE,
         args = alist(na.action = na.exclude), allfit = TRUE),
    list(cfg = "ss_naomit_ml", data = "sleepstudy_na", form = F1, REML = FALSE),
    list(cfg = "ss_w_naexcl_reml", data = "sleepstudy_na", form = F1, REML = TRUE,
         args = alist(weights = w, na.action = na.exclude)),
    ## subset on a column with NAs: R inserts all-NA rows (named NA, NA.1, ...), then omits them
    list(cfg = "ss_subna_reml", data = "sleepstudy_na", form = F1, REML = TRUE,
         args = alist(subset = junk > 0)),
    list(cfg = "ss_subna_naexcl_ml", data = "sleepstudy_na", form = F1, REML = FALSE,
         args = alist(subset = junk > 0, na.action = na.exclude)),
    list(cfg = "ss_bobyqa_reml", data = "sleepstudy_k", form = F1, REML = TRUE,
         args = alist(control = lmerControl(optimizer = "bobyqa"))),
    list(cfg = "ss_nm_reml", data = "sleepstudy_k", form = F1, REML = TRUE,
         args = alist(control = lmerControl(optimizer = "Nelder_Mead"))),
    list(cfg = "ss_nlminb_ml", data = "sleepstudy_k", form = F1, REML = FALSE,
         args = alist(control = lmerControl(optimizer = "nlminbwrap"))),
    list(cfg = "ss_diag_reml", data = "sleepstudy_k", form = Reaction ~ Days + diag(Days | Subject),
         REML = TRUE, allfit = TRUE),
    list(cfg = "ss_cs_ml", data = "sleepstudy_k", form = Reaction ~ Days + cs(Days | Subject),
         REML = FALSE),
    list(cfg = "ss_ar1_ml", data = "sleepstudy_x", form = Reaction ~ Days + ar1(0 + Phase | Subject),
         REML = FALSE),
    list(cfg = "cake_factor_reml", data = "cake", form = angle ~ recipe + temp + (1 | replicate),
         REML = TRUE, red = . ~ . - temp, grp = "replicate"),
    list(cfg = "pen_crossed_reml", data = "Penicillin", form = diameter ~ 1 + (1 | plate) + (1 | sample),
         REML = TRUE, red = . ~ 1 + (1 | plate), grp = "plate"),
    list(cfg = "pastes_nested_ml", data = "Pastes", form = strength ~ 1 + (1 | batch/cask),
         REML = FALSE, red = . ~ 1 + (1 | batch), grp = "batch"))

## ---- writers (as tools/gen_fixture_confint.R) --------------------------------------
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
esc <- function(v) gsub("\t", "\\\\t", gsub("\n", "\\\\n", v))
fact <- function(key, v) {
    v <- esc(fmt(v))
    W$facts <- c(W$facts, paste(c(key, v), collapse = "\t"))
}
text <- function(name, lines) writeLines(lines, file.path(W$out, paste0(name, ".txt")))
close_case <- function(header) {
    writeLines(c(paste0("# ", header, "; lme4 2.1-0, R 4.5.3; tools/gen_fixture_matrix.R"),
                 W$manifest), file.path(W$out, "manifest.txt"))
    writeLines(W$facts, file.path(W$out, "facts.txt"))
    cat("wrote", W$out, ":", length(W$manifest), "arrays,", length(W$facts), "facts\n")
}
put_mat <- function(name, x) {                 # a matrix with dimnames
    x <- as.matrix(x)
    put(name, x, dim(x))
    fact(paste0(name, "_rownames"), if (is.null(rownames(x))) "NULL" else rownames(x))
    fact(paste0(name, "_colnames"), if (is.null(colnames(x))) "NULL" else colnames(x))
}
put_fit <- function(prefix, f) {
    put(paste0(prefix, "_fixef"), fixef(f)); fact(paste0(prefix, "_fixef_names"), names(fixef(f)))
    put(paste0(prefix, "_theta"), getME(f, "theta")); put(paste0(prefix, "_sigma"), sigma(f))
    put(paste0(prefix, "_logLik"), logLik(f)); fact(paste0(prefix, "_REML"), isREML(f))
}

## one cell: evaluate `expr`, record status / error / conditions, then `record(value)`
cell <- function(name, expr, record) {
    conds <- character()
    v <- tryCatch(withCallingHandlers(expr,
            warning = function(w) { conds <<- c(conds, paste0("warning: ", conditionMessage(w)))
                                    invokeRestart("muffleWarning") },
            message = function(m) { conds <<- c(conds, paste0("message: ", sub("\n$", "", conditionMessage(m))))
                                    invokeRestart("muffleMessage") }),
         error = function(e) structure(list(msg = conditionMessage(e)), class = "cellError"))
    fact(paste0("cond_", name), conds)
    if (inherits(v, "cellError")) {
        fact(paste0("status_", name), "error"); fact(paste0("error_", name), v$msg)
    } else {
        fact(paste0("status_", name), "ok"); record(v)
    }
    invisible(v)
}

readData <- function(name) {
    d <- read.csv(file.path(DATA, paste0(name, ".csv")), colClasses = CLS[[name]])
    stopifnot(identical(names(d), names(CLS[[name]])))
    d
}

runCfg <- function(cs) {
    dat <<- readData(cs$data)                 # global: update()/influence()/allFit() re-evaluate the call
    call <- as.call(c(list(quote(lmer), cs$form, data = quote(dat), REML = cs$REML), cs$args))
    m <<- eval(call)
    open_case(cs$cfg)
    fact("formula", deparse1(cs$form)); fact("data", paste0(cs$data, ".csv")); fact("REML", cs$REML)
    fact("call", deparse1(call))
    for (k in names(CLS[[cs$data]])) fact(paste0("col_class_", k), CLS[[cs$data]][[k]])
    for (k in names(cs$args)) fact(paste0("arg_", k), deparse1(cs$args[[k]]))
    put_fit("fit", m)

    cell("summary", capture.output(print(summary(m))), function(v) text("summary", v))
    cell("print", capture.output(print(m)), function(v) text("print", v))
    cell("vcov", as.matrix(vcov(m)), function(v) put_mat("vcov", v))
    cell("wald", confint(m, method = "Wald"), function(v) put_mat("wald", v))
    cell("profile", confint(m), function(v) put_mat("profile", v))
    cell("boot", confint(m, method = "boot", nsim = 20, seed = 101), function(v) put_mat("boot", v))
    red <- cs$red %||% (. ~ . - Days)
    fact("red", deparse1(red))
    m0 <- cell("update", update(m, red), function(v) put_fit("update", v))
    if (!inherits(m0, "cellError")) {
        m0 <<- m0
        cell("anova", anova(m0, m), function(a) {
            for (k in names(a)) put(paste0("anova_", gsub("[^A-Za-z0-9]", "_", k)), a[[k]])
            fact("anova_colnames", names(a)); fact("anova_rownames", rownames(a))
            text("anova", capture.output(print(a)))
        })
    }
    cell("refitML", refitML(m), function(v) {
        put_fit("refitML", v); put("refitML_deviance", deviance(v))
    })
    cell("refit", refit(m, simulate(m, seed = 1)), function(v) put_fit("refit", v))
    ## lme4 2.1-0 (NEWS): a plain vector without na.action, of either length
    cell("refit_vec", refit(m, simulate(m, seed = 1)[[1]]), function(v) put_fit("refit_vec", v))
    cell("predict", predict(m), function(v) put("predict", v))
    nd <<- dat[21:30, ]
    cell("predict_nd", predict(m, newdata = nd), function(v) put("predict_nd", v))
    cell("predict_nd_fixed", predict(m, newdata = nd, re.form = NA),
         function(v) put("predict_nd_fixed", v))
    cell("simulate", simulate(m, nsim = 2, seed = 42), function(v) put_mat("simulate", v))
    cell("ranef", ranef(m, condVar = TRUE), function(v) {
        fact("ranef_names", names(v))
        for (i in seq_along(v)) {
            put_mat(paste0("ranef", i), v[[i]])
            pv <- attr(v[[i]], "postVar")
            stopifnot(is.array(pv))
            put(paste0("ranef", i, "_postVar"), pv, dim(pv))
        }
    })
    grp <- cs$grp %||% "Subject"
    fact("grp", grp)
    cell("influence", influence(m, groups = grp), function(v) {
        put_mat("influence_fixed_sub", v[[2]])
        put_mat("influence_vc_sub", v[[4]])
        put("influence_function_evals", v$function.evals)
        fact("influence_deleted", v$deleted)
    })
    if (isTRUE(cs$allfit)) {
        af <- cell("allFit", { out <- capture.output(af <- allFit(m)); af }, function(af) {
            fact("allFit_names", names(af))
            for (i in seq_along(af)) {      # every fit (R's order); an error as its message
                f <- af[[i]]
                if (inherits(f, "error")) fact(paste0("allFit", i, "_error"), conditionMessage(f))
                else put_fit(paste0("allFit", i), f)
            }
        })
        if (!inherits(af, "cellError")) {
            cell("allFit_summary", summary(af), function(s) {
                fact("allFit_which_OK", s$which.OK); put("allFit_llik", s$llik)
                put_mat("allFit_fixef", s$fixef); put_mat("allFit_theta", s$theta)
            })
            cell("allFit_print", capture.output(print(af)), function(v) text("allFit_print", v))
        }
    }
    close_case(deparse1(call))
}

for (cs in CFG) runCfg(cs)
