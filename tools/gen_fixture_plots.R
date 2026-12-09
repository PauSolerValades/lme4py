# Track Z3: R fixtures for lme4's lattice plot methods, from genuine calls.
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_plots.R
# Out: tests/fixtures/plots/<case>/ (format D8: manifest.txt + .f8/.i4; facts.txt:
#      key<TAB>v1<TAB>v2..., doubles %.17g, NA as the literal NA).
#
# For every plot: the trellis object's labels (xlab/ylab/main; an expression as its
# deparse), condition levels, factor axis levels, x/y limits, panel.args (x, y) and
# every drawing call its panel function makes when the object is printed to a null
# device. The drawing calls are recorded by trace()-ing lattice's primitives
# (lpoints/llines/lsegments/ltext .default, panel.abline, panel.grid) in lattice's
# namespace and in lme4's imports; a depth counter keeps only the outermost call
# (panel.abline's own panel.segments is not recorded twice). Nothing is re-derived.
# `<k>_dlim<i>`: current.panel.limits()$xlim at panel i's first drawing call.
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)
suppressMessages(library(lattice))
stopifnot(packageVersion("lme4") == "2.1.0", packageVersion("lattice") == "0.22.9",
          packageVersion("reformulas") == "0.4.4", packageVersion("Matrix") == "1.7.5",
          packageVersion("splines") == "4.5.3",
          getOption("width") == 80L, getOption("digits") == 7L)
OUT <- "tests/fixtures/plots"
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)

## ---- data (as tools/gen_fixture_confint.R) ------------------------------------------
rfacts <- function(case) {
    l <- strsplit(readLines(file.path("tests/fixtures/random", case, "facts.txt")), "\t", fixed = TRUE)
    setNames(lapply(l, `[`, -1L), vapply(l, `[`, "", 1L))
}
loadData <- function(src) {
    F <- rfacts(src)
    cls <- unlist(F[startsWith(names(F), "col_class_")])
    names(cls) <- sub("^col_class_", "", names(cls))
    read.csv(file.path("tests/data", F$data), colClasses = cls)
}

## ---- writers ------------------------------------------------------------------------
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
fact <- function(key, v) {
    v <- fmt(v); stopifnot(!grepl("[\t\n]", v))
    W$facts <- c(W$facts, paste(c(key, v), collapse = "\t"))
}
close_case <- function(header) {
    writeLines(c(paste0("# ", header, "; lme4 2.1-0, lattice 0.22-9, R 4.5.3; tools/gen_fixture_plots.R"),
                 W$manifest), file.path(W$out, "manifest.txt"))
    writeLines(W$facts, file.path(W$out, "facts.txt"))
    cat("wrote", W$out, ":", length(W$manifest), "arrays,", length(W$facts), "facts\n")
}

## ---- recorder: trace lattice's drawing primitives -----------------------------------
REC <- new.env(); REC$depth <- 0L; REC$calls <- list()
.rec <- function(fn) {
    REC$depth <- REC$depth + 1L
    if (REC$depth > 1L) return(invisible())
    f <- parent.frame()
    g <- function(n) if (exists(n, envir = f, inherits = FALSE)) get(n, envir = f) else NULL
    args <- switch(fn,
        points = , lines = list(x = g("x"), y = g("y")),
        text = list(x = g("x"), y = g("y"), labels = g("labels")),
        segments = list(x0 = g("x0"), y0 = g("y0"), x1 = g("x1"), y1 = g("y1")),
        abline = list(a = g("a"), b = g("b"), h = g("h"), v = g("v")),
        grid = list(h = g("h"), v = g("v")),
        error = list(message = conditionMessage(g("e"))))     # lattice's panel.error (Track P1)
    if (fn %in% c("points", "lines") && is.null(args$y)) {   # llines(<xyVector | matrix>): as
        xy <- xy.coords(args$x, NULL, recycle = TRUE)       # llines.default reads it (Track P1)
        args <- list(x = xy$x, y = xy$y)
    }
    vp <- as.character(grid::current.vpPath())              # splom cell: "subpanel.<j>.<i>"
    cell <- as.integer(regmatches(vp, regexec("subpanel\\.([0-9]+)\\.([0-9]+)", vp))[[1]][3:2])
    REC$calls[[length(REC$calls) + 1L]] <- list(panel = panel.number(), fn = fn, args = args,
                                                xlim = current.panel.limits()$xlim,
                                                ylim = current.panel.limits()$ylim, cell = cell)
}
.unrec <- function() REC$depth <- REC$depth - 1L
local({
    ns <- asNamespace("lattice"); imp <- parent.env(asNamespace("lme4"))
    T <- c(lpoints.default = "points", llines.default = "lines",
           lsegments.default = "segments", ltext.default = "text",
           panel.abline = "abline", panel.grid = "grid", panel.error = "error")
    for (nm in names(T)) {
        tr <- bquote(.rec(.(T[[nm]])))
        suppressMessages(trace(nm, tracer = tr, exit = quote(.unrec()), where = ns, print = FALSE))
        if (exists(nm, envir = imp, inherits = FALSE))
            suppressMessages(trace(nm, tracer = tr, exit = quote(.unrec()),
                                   where = asNamespace("lme4"), print = FALSE))
    }
})

lab <- function(x) if (is.null(x)) NULL else if (is.expression(x) || is.call(x) || is.name(x))
                       paste(deparse(if (is.expression(x)) x[[1]] else x), collapse = "") else
                       as.character(x)
## record one trellis object under key k
put_trellis <- function(k, p) {
    REC$calls <- list(); REC$depth <- 0L
    pdf(NULL); print(p); invisible(dev.off())
    for (nm in c("xlab", "ylab", "main"))
        if (!is.null(v <- lab(p[[nm]]))) fact(paste0(k, "_", nm), v)
    fact(paste0(k, "_npanel"), length(p$panel.args))
    if (!is.null(names(p$condlevels)))                      # unnamed "1": no conditioning
        fact(paste0(k, "_condlevels"), as.character(p$condlevels[[1]]))
    if (!is.null(sl <- environment(p$strip)$args$factor.levels))   # strip.custom(factor.levels=)
        fact(paste0(k, "_strip"), vapply(sl, function(e) if (is.character(e)) e else
                                          paste(deparse(e), collapse = ""), ""))
    for (ax in c("x", "y")) {
        L <- p[[paste0(ax, ".limits")]]
        if (is.character(L)) fact(paste0(k, "_", ax, "levels"), L)
        else if (is.list(L)) for (i in seq_along(L)) {
            if (is.character(L[[i]])) fact(sprintf("%s_%slevels%d", k, ax, i), L[[i]])
            else put(sprintf("%s_%slim%d", k, ax, i), L[[i]])
        } else put(paste0(k, "_", ax, "lim"), L)
    }
    for (i in seq_along(p$panel.args)) {
        pa <- p$panel.args[[i]]
        put(sprintf("%s_p%d_x", k, i), as.numeric(pa$x))
        if (!is.null(pa$y)) put(sprintf("%s_p%d_y", k, i), as.numeric(pa$y))
    }
    calls <- character()
    seen <- integer()
    for (j in seq_along(REC$calls)) {
        cl <- REC$calls[[j]]
        if (!(cl$panel %in% seen)) {      # x range the panel sees at draw time (grid units)
            seen <- c(seen, cl$panel)
            put(sprintf("%s_dlim%d", k, cl$panel), cl$xlim)
        }
        calls <- c(calls, paste0(cl$panel, ":", cl$fn))
        for (a in names(cl$args)) {
            v <- cl$args[[a]]
            if (is.null(v)) next
            key <- sprintf("%s_c%d_%s", k, j, a)
            if (is.character(v) || is.factor(v)) fact(key, as.character(v)) else put(key, as.numeric(v))
        }
    }
    fact(paste0(k, "_calls"), calls)
}
put_trellis_list <- function(k, L) {
    fact(paste0(k, "_names"), names(L))
    for (nm in names(L)) put_trellis(paste0(k, "_", nm), L[[nm]])
}

## ---- cases ----------------------------------------------------------------------------
sleepstudy <- loadData("acc_intercept")
Penicillin <- loadData("acc_penicillin")
cbpp <- lme4::cbpp

run_lmm_case <- function(case, m, prof = TRUE) {
    open_case(case)
    put("fixef", fixef(m)); put("theta", getME(m, "theta"))
    put_trellis("plot", plot(m))
    put_trellis("plot_id", plot(m, id = 0.05))
    put_trellis("plot_idlab", plot(m, id = 0.2, idLabels = paste0("o", seq_len(nobs(m)))))
    put_trellis("qq", qqmath(m))
    put_trellis("qq_id", qqmath(m, id = 0.05))
    re <- ranef(m)
    put_trellis_list("dot", dotplot(re))
    put_trellis_list("dot_lev", dotplot(re, level = 0.8, main = FALSE))
    put_trellis_list("dot_exp", dotplot(re, transf = exp))
    put_trellis_list("qqre", qqmath(re))
    put_trellis_list("qqre_nocv", qqmath(ranef(m, condVar = FALSE)))
    if (prof) {
        pr <- profile(m)
        put_trellis("prof", xyplot(pr))
        put_trellis("prof_abs", xyplot(pr, absVal = TRUE))
        put_trellis("prof_conf", xyplot(pr, conf = c(0.9, 0.5), which = "theta_"))
        ## tier 2: densityplot.thpr
        put_trellis("dens", densityplot(pr))
        put_trellis("dens_np", densityplot(pr, npts = 51, upper = 0.99))
    }
    ## tier 2: dotplot.coef.mer / plot.coef.mer (R fails when one column varies)
    ## dotplot.coef.mer re-evaluates its call in its own frame: the object must be global
    assign("cf", coef(m), envir = globalenv())
    put_trellis_list("dotcoef", dotplot(cf))
    pc <- tryCatch(plot(cf), error = function(e) e)
    if (inherits(pc, "error")) fact("plotcoef_error", conditionMessage(pc))
    else put_trellis_list("plotcoef", pc)
    m
}

m <- run_lmm_case("sleepstudy", lmer(Reaction ~ Days + (Days | Subject), sleepstudy))
put_trellis("plot_form", plot(m, resid(., type = "pearson") ~ fitted(.) | Subject))
put_trellis_list("plotre", plot(ranef(m)))

## tier 2: lme4:::plot.allFit (ggplot2; unregistered in 2.0-6, so called with :::).
## ggplot's discrete y scale sorts with the locale's collation: use C (code point,
## DESIGN D9 B2) so the order is the one lme4python documents.
af <- suppressMessages(allFit(m, verbose = FALSE))
stopifnot(identical(names(af), c("bobyqa", "Nelder_Mead", "nlminbwrap",
                                 "nloptwrap.NLOPT_LN_NELDERMEAD", "nloptwrap.NLOPT_LN_BOBYQA")))
local({
    old <- Sys.getlocale("LC_COLLATE"); on.exit(Sys.setlocale("LC_COLLATE", old))
    Sys.setlocale("LC_COLLATE", "C")
    suppressPackageStartupMessages(library(ggplot2))   # plot.allFit calls aes() unqualified
    on.exit(detach("package:ggplot2"), add = TRUE)
    stopifnot(packageVersion("ggplot2") == "4.0.3")
    for (abbr in list(16, 4)) {
        k <- paste0("allfit", abbr)
        b <- ggplot2::ggplot_build(lme4:::plot.allFit(af, abbr = abbr))
        d <- b$data[[1]]; lay <- b$layout$layout
        labs <- ggplot2::get_labs(b$plot)
        fact(paste0(k, "_xlab"), labs$x); fact(paste0(k, "_ylab"), labs$y)
        fact(paste0(k, "_strip"), as.character(lay$ind))
        for (i in seq_len(nrow(lay))) {
            r <- d$PANEL == lay$PANEL[i]
            put(sprintf("%s_p%d_x", k, i), d$x[r]); put(sprintf("%s_p%d_y", k, i), as.numeric(d$y[r]))
            fact(sprintf("%s_ylevels%d", k, i), b$layout$panel_params[[i]]$y$get_labels())
        }
    }
})
close_case("sleepstudy, lmer REML Reaction ~ Days + (Days | Subject)")

m <- run_lmm_case("penicillin", lmer(diameter ~ 1 + (1 | plate) + (1 | sample), Penicillin))
put_trellis_list("plotre", plot(ranef(m)))
close_case("Penicillin, lmer REML diameter ~ 1 + (1 | plate) + (1 | sample)")

m <- run_lmm_case("cbpp", glmer(cbind(incidence, size - incidence) ~ period + (1 | herd),
                                cbpp, family = binomial), prof = FALSE)
close_case("cbpp, glmer binomial cbind(incidence, size - incidence) ~ period + (1 | herd)")

## Track N2: an nlmer fit (prof = FALSE: R 2.1-0 cannot profile an nlmer fit)
m <- run_lmm_case("nlmer_orange", nlmer(circumference ~ SSlogis(age, Asym, xmid, scal) ~ Asym | Tree,
                                        Orange, start = c(Asym = 200, xmid = 725, scal = 350)),
                  prof = FALSE)
put_trellis_list("plotre", plot(ranef(m)))
close_case("Orange, nlmer circumference ~ SSlogis(age, Asym, xmid, scal) ~ Asym | Tree")

## stripExpr labels (profile panels) for every parameter-name pattern
open_case("strip")
nms <- c(".sig01", ".lsig02", ".sigsq03", ".sigma", ".lsigma", ".sigmasq", ".sig12",
         "sd_(Intercept)|Subject", "cor_Days.(Intercept)|Subject", "(Intercept)", "Days")
sl <- eval(lme4:::stripExpr(list(), nms)$strip)
fact("names", nms)
fact("strip", vapply(environment(sl)$args$factor.levels, function(e) if (is.character(e)) e else
                     paste(deparse(e), collapse = ""), ""))
close_case("lme4:::stripExpr")

## ---- Track P1: splom.thpr (profile pairs plot) -------------------------------------------
## One directory per profile. Per plot key k: the trellis labels, `k_varnames`, `k_z<i>`
## (the data splom receives, pfr's columns), and every drawing call made when printing,
## as `k_calls` = "<i>,<j>:<fn>" (lattice's pairs cell: row variable i, column variable j)
## with its arguments `k_c<n>_<arg>` and the cell's current.panel.limits() at the call
## (`k_c<n>_xlim`, `_ylim`; inside the lower panels' own pushed viewport). Conditions
## (`k_conditions`, "W: ..." in order) and R's error (`k_error`).
put_splom <- function(k, expr) {
    cond <- character()
    hw <- function(w) { cond <<- c(cond, paste("W:", conditionMessage(w))); invokeRestart("muffleWarning") }
    p <- tryCatch(withCallingHandlers(eval(expr), warning = hw), error = function(e) e)
    if (inherits(p, "error")) {
        fact(paste0(k, "_conditions"), cond); fact(paste0(k, "_error"), conditionMessage(p))
        return(invisible())
    }
    REC$calls <- list(); REC$depth <- 0L
    pdf(NULL); withCallingHandlers(print(p), warning = hw); invisible(dev.off())
    fact(paste0(k, "_conditions"), cond)
    for (nm in c("xlab", "ylab", "main"))
        if (!is.null(v <- lab(p[[nm]]))) fact(paste0(k, "_", nm), v)
    z <- p$panel.args.common$z
    fact(paste0(k, "_varnames"), p$panel.args.common$varnames)
    for (i in seq_along(z)) put(sprintf("%s_z%d", k, i), z[[i]])
    calls <- character()
    for (n in seq_along(REC$calls)) {
        cl <- REC$calls[[n]]
        calls <- c(calls, paste0(cl$cell[1], ",", cl$cell[2], ":", cl$fn))
        put(sprintf("%s_c%d_xlim", k, n), cl$xlim); put(sprintf("%s_c%d_ylim", k, n), cl$ylim)
        for (a in names(cl$args)) if (!is.null(v <- cl$args[[a]]))
            put(sprintf("%s_c%d_%s", k, n, a), as.numeric(v))
    }
    fact(paste0(k, "_calls"), calls)
}
## R's seq.int(from, to, length.out = n) (C do_seq), which predict.polySpline uses
open_case("seq_int")
set.seed(20261201)
a <- rnorm(300, sd = 3); b <- a + rexp(300) * 4; n <- rep(c(51L, 102L, 3L), 100)
put("from", a); put("to", b); put("n", n, type = "i4")
put("seq", unlist(lapply(seq_along(a), function(i) seq.int(a[i], b[i], length.out = n[i]))))
close_case("seq.int(from, to, length.out = n) on random input")

Dyestuff2 <- read.csv("tests/fixtures/confint/Dyestuff2.csv",
                      colClasses = c(Yield = "numeric", Batch = "factor"))
SPLOM <- list(
    list(case = "splom_sleepstudy", data = "sleepstudy", form = Reaction ~ Days + (Days | Subject),
         plots = list(splom = quote(splom(pr)),
                      splom_conf = quote(splom(pr, conf = c(0.9, 0.5), which = "theta_")),
                      splom_one = quote(splom(pr, which = "Days")))),
    list(case = "splom_penicillin", data = "Penicillin", form = diameter ~ 1 + (1 | plate) + (1 | sample),
         plots = list(splom = quote(splom(pr)),
                      splom_up = quote(splom(pr, which = c(".sigma", "(Intercept)", ".sig01"),
                                             draw.lower = FALSE)),
                      splom_low = quote(splom(pr, which = c(".sig02", ".sigma"), draw.upper = FALSE)),
                      splom_log = quote(splom(logProf(pr))))),
    list(case = "splom_dyestuff2", data = "Dyestuff2", form = Yield ~ 1 + (1 | Batch),
         plots = list(splom = quote(splom(pr)))))
for (cs in SPLOM) {
    open_case(cs$case)
    m <- lmer(cs$form, get(cs$data))
    put("fixef", fixef(m)); put("theta", getME(m, "theta"))
    pr <- suppressWarnings(profile(m))
    fact("plots", names(cs$plots))
    for (k in names(cs$plots)) put_splom(k, cs$plots[[k]])
    close_case(paste(cs$case, "profile of lmer REML", deparse(cs$form)))
}
## plot(ranef(m)) / plot(coef(m)) with 3 terms per factor: lattice's default splom(~ x)
open_case("splom_ranef3")
m <- lmer(Reaction ~ Days + (Days + I(Days^2) | Subject), sleepstudy)
put("fixef", fixef(m)); put("theta", getME(m, "theta"))
fact("plots", c("plotre", "plotcoef"))
put_splom("plotre", quote(plot(ranef(m))[["Subject"]]))
put_splom("plotcoef", quote(plot(coef(m))[["Subject"]]))
close_case("sleepstudy, lmer REML Reaction ~ Days + (Days + I(Days^2) | Subject)")

## ---- Track P1: plot.lmList4 (nlme's plot.lmList) and plot.lmList4.confint ----------------
## put_trellis records as above; `<k>_error` = R's error for a call that fails.
put_lml <- function(k, expr) {
    pdf(NULL)                          # plot.lmList4 reads par("cex"): no Rplots.pdf
    p <- tryCatch(eval(expr), error = function(e) e)
    invisible(dev.off())
    if (inherits(p, "error")) fact(paste0(k, "_error"), conditionMessage(p)) else put_trellis(k, p)
}
LML <- list(
    list(case = "lmlist_ss", fm = quote(lmList(Reaction ~ Days | Subject, sleepstudy)),
         plots = list(plot = quote(plot(fm)), plot_id = quote(plot(fm, id = 0.05)),
                      plot_idlab = quote(plot(fm, id = 0.1, idLabels = paste0("o", 1:180))),
                      plot_h = quote(plot(fm, abline = 1, grid = FALSE)),
                      ci = quote(plot(confint(fm))), ci_ord = quote(plot(confint(fm), order = 1)),
                      ci_pool = quote(plot(confint(fm, pool = TRUE), order = 2)))),
    ## rows in reverse order: residuals come in group blocks (origOrder), labels per row
    list(case = "lmlist_ssrev", fm = quote(lmList(Reaction ~ Days | Subject, sleepstudy[180:1, ])),
         plots = list(plot = quote(plot(fm)), plot_id = quote(plot(fm, id = 0.05)),
                      ci = quote(plot(confint(fm))))),
    ## 42 groups whose fit fails (NULL): NA residuals and intervals
    list(case = "lmlist_gtfail", fm = quote(lmList(TICKS ~ YEAR | LOCATION, grouseticks)),
         plots = list(plot = quote(plot(fm)), plot_id = quote(plot(fm, id = 0.05)),
                      ci = quote(plot(confint(fm))),
                      ci_ord = quote(plot(confint(fm), order = 3)))),
    list(case = "lmlist_cbpp", fm = quote(lmList(cbind(incidence, size - incidence) ~ period | herd,
                                                 cbpp, family = binomial)),
         plots = list(plot = quote(plot(fm)), plot_id = quote(plot(fm, id = 0.2)))))
for (cs in LML) {
    open_case(cs$case)
    fm <- suppressWarnings(eval(cs$fm))
    fact("plots", names(cs$plots))
    for (k in names(cs$plots)) put_lml(k, cs$plots[[k]])
    close_case(paste(cs$case, deparse(cs$fm)))
}

## ---- Track P1: re-audit of Track Z3's "not run vs R" items (lme4 2.1-0) -------------------
## na.exclude fit: residuals padded with NA, id labels from the model frame
open_case("audit_naexclude")
ssna <- sleepstudy; ssna$Reaction[c(3, 50, 51, 120)] <- NA
m <- lmer(Reaction ~ Days + (Days | Subject), ssna, na.action = na.exclude)
put("fixef", fixef(m)); put("theta", getME(m, "theta")); put("data_Reaction", ssna$Reaction)
fact("plots", c("plot", "plot_id", "plot_idlab", "qq_id"))
put_lml("plot", quote(plot(m)))
put_lml("plot_id", quote(plot(m, id = 0.05)))
put_lml("plot_idlab", quote(plot(m, id = 0.05, idLabels = paste0("o", 1:180))))
put_lml("qq_id", quote(qqmath(m, id = 0.05)))
close_case("sleepstudy with 4 NA responses, lmer REML, na.exclude")

## nested (1 | batch/cask): default idLabels = interaction(cask:batch, batch)
open_case("audit_nested")
m <- lmer(strength ~ 1 + (1 | batch/cask), Pastes)
put("fixef", fixef(m)); put("theta", getME(m, "theta"))
fact("plots", c("plot_id", "qq_id"))
put_lml("plot_id", quote(plot(m, id = 0.4)))
put_lml("qq_id", quote(qqmath(m, id = 0.4)))
close_case("Pastes, lmer REML strength ~ 1 + (1 | batch/cask)")

## two terms for one factor: ranef's postVar is a list (dotplot / qqmath / plot)
open_case("audit_twoterm")
m <- lmer(Reaction ~ Days + (1 | Subject) + (0 + Days | Subject), sleepstudy)
put("fixef", fixef(m)); put("theta", getME(m, "theta"))
put_lml_list <- function(k, expr) {
    p <- tryCatch(eval(expr), error = function(e) e)
    if (inherits(p, "error")) fact(paste0(k, "_error"), conditionMessage(p)) else put_trellis_list(k, p)
}
put_lml_list("dot", quote(dotplot(ranef(m))))
put_lml_list("qqre", quote(qqmath(ranef(m))))
put_lml_list("qqre_nocv", quote(qqmath(ranef(m, condVar = FALSE))))
put_lml_list("plotre", quote(plot(ranef(m))))
close_case("sleepstudy, lmer REML Reaction ~ Days + (1 | Subject) + (0 + Days | Subject)")

## ties: a singular fit, every random effect 0
open_case("audit_ties")
m <- lmer(Yield ~ 1 + (1 | Batch), Dyestuff2)
put("fixef", fixef(m)); put("theta", getME(m, "theta"))
put_lml_list("dot", quote(dotplot(ranef(m))))
put_lml_list("qqre", quote(qqmath(ranef(m))))
put_lml_list("qqre_nocv", quote(qqmath(ranef(m, condVar = FALSE))))
close_case("Dyestuff2, lmer REML Yield ~ 1 + (1 | Batch) (singular)")

## plot(m, form | <column>): a numeric column (shingle) and a factor that is not a grouping factor
open_case("audit_cond")
m <- lmer(Reaction ~ Days + (Days | Subject), sleepstudy)
put_lml("form_days", quote(plot(m, resid(., type = "pearson") ~ fitted(.) | Days)))
mc <- glmer(cbind(incidence, size - incidence) ~ period + (1 | herd), cbpp, binomial)
put("fixef", fixef(mc)); put("theta", getME(mc, "theta"))
put_lml("form_period", quote(plot(mc, resid(., type = "pearson") ~ fitted(.) | period)))
cbpp5 <- cbpp; cbpp5$period <- factor(cbpp5$period, levels = c(5, 1:4))   # level "5" unused
mc5 <- glmer(cbind(incidence, size - incidence) ~ period + (1 | herd), cbpp5, binomial)
put_lml("form_period5", quote(plot(mc5, resid(., type = "pearson") ~ fitted(.) | period)))
close_case("sleepstudy lmer REML; cbpp glmer binomial")

## profiles: densityplot's upper-bound search (alphamax = 0.1), a NULL forward spline
open_case("audit_profile")
Dyestuff <- loadData("acc_dyestuff")
m <- lmer(Yield ~ 1 + (1 | Batch), Dyestuff)
put("fixef", fixef(m)); put("theta", getME(m, "theta"))
pr <- profile(m, alphamax = 0.1)
put_lml("dens_short", quote(densityplot(pr)))
pr <- profile(m)
attr(pr, "forward")[".sig01"] <- list(NULL)        # as profSplines leaves it when it fails
cond <- character()
withCallingHandlers(put_lml("prof_null", quote(xyplot(pr))),
                    warning = function(w) { cond <<- c(cond, conditionMessage(w)); invokeRestart("muffleWarning") })
fact("prof_null_conditions", cond)
put_lml("prof_null_abs", quote(xyplot(pr, absVal = TRUE)))
put_splom("splom_null", quote(splom(pr)))
close_case("Dyestuff, lmer REML Yield ~ 1 + (1 | Batch): profile(alphamax = 0.1), NULL spline")

## profile plots of varianceProf (lme4 2.1-0 profSplines; .sigsq03's backward spline fails)
open_case("audit_hermite")
m <- lmer(Reaction ~ Days + (Days | Subject), sleepstudy)
put("fixef", fixef(m)); put("theta", getME(m, "theta"))
vp <- varianceProf(profile(m))
put_lml("prof", quote(xyplot(vp)))
put_lml("dens", quote(densityplot(vp)))
put_splom("splom", quote(splom(vp)))
close_case("sleepstudy, lmer REML: varianceProf(profile(m))")
