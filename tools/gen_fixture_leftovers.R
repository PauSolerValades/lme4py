# Track U (leftovers sweep): R fixtures for predict(se.fit = TRUE), vcov(full = TRUE)
# and the WP-INF leftovers (terms, getME names, model.matrix attributes).
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_leftovers.R
# Writes tests/fixtures/leftovers/<case>/ (DESIGN D8: binary arrays + manifest.txt,
# text facts in facts.txt as key<TAB>value, newlines escaped as \n).
#
#  <case>/  a genuine lmer() fit on tests/data/<dataset>.csv read back with R's column
#           classes; vcov(m, full = TRUE) (values + dimnames); genuine
#           predict(m, ..., se.fit = TRUE) calls: fit and se.fit (NA kept as R's NA),
#           or R's error message (err_<call>). newdata frames are written to
#           <name>.csv and read back identical.
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)
stopifnot(packageVersion("lme4") == "2.1.0", packageVersion("Matrix") == "1.7.5",
          getRversion() == "4.5.3")
invisible(Sys.setlocale("LC_COLLATE", "C"))      # factor levels as the port (D9 B2)
stopifnot(Sys.getenv("OPENBLAS_NUM_THREADS") == "1")   # D21 R1: pin R's own bits
OUT <- "tests/fixtures/leftovers"
DATA <- "tests/data"

## ---- writers (as tools/gen_fixture_predict.R) -------------------------------------------
mkPut <- function(out) {
    manifest <- character()
    put <- function(name, v, dtype, dims = length(v)) {
        f <- file.path(out, paste0(name, ".", dtype))
        if (dtype == "f8") { v <- as.double(v); writeBin(v, f, size = 8, endian = "little") }
        else               { v <- as.integer(v); writeBin(v, f, size = 4, endian = "little") }
        back <- readBin(f, if (dtype == "f8") "double" else "integer",
                        n = length(v), size = if (dtype == "f8") 8 else 4, endian = "little")
        stopifnot(identical(back, v, num.eq = FALSE), file.size(f) == length(v) * (if (dtype == "f8") 8 else 4))
        manifest <<- c(manifest, paste(name, dtype, paste(dims, collapse = " ")))
    }
    list(put = put, manifest = function() manifest)
}
fmt <- function(v) if (is.numeric(v)) paste(sprintf("%.17g", v), collapse = "\t") else paste(v, collapse = "\t")
writeFacts <- function(out, facts)
    writeLines(paste(names(facts), vapply(facts, function(v) gsub("\n", "\\\\n", fmt(v)), ""), sep = "\t"),
               file.path(out, "facts.txt"))
newdir <- function(case) {
    out <- file.path(OUT, case)
    unlink(out, recursive = TRUE); dir.create(out, recursive = TRUE)
    out
}
errMsg <- function(expr) tryCatch({ expr; NA_character_ }, error = conditionMessage)

COLS <- list(
    sleepstudy    = c(Reaction = "numeric", Days = "numeric", Subject = "factor"),
    sleepstudy_na = c(Reaction = "numeric", Days = "numeric", Subject = "factor", obs = "integer",
                      w = "numeric", off = "numeric", junk = "numeric"),
    cake          = c(angle = "integer", recipe = "factor", temp = "numeric", replicate = "integer"),
    Penicillin    = c(diameter = "numeric", plate = "factor", sample = "factor"),
    Pastes        = c(strength = "numeric", batch = "factor", cask = "factor"),
    Dyestuff      = c(Yield = "numeric", Batch = "factor"),
    sleepstudy_x  = c(Reaction = "numeric", Days = "numeric", Subject = "factor", Half = "character",
                      x2 = "numeric", Phase = "character", fDays = "character"))
readTyped <- function(file, classes) {
    d <- read.csv(file, colClasses = ifelse(classes == "factor", "character", classes))
    stopifnot(identical(names(d), names(classes)))
    for (nm in names(classes)[classes == "factor"]) d[[nm]] <- factor(d[[nm]])
    d
}

ND_SS <- data.frame(Days = c(0, 2.5, 9, NA, 11, 1), Subject = c("308", "999", "372", "309", "330", "1000"))
ND_SS2 <- data.frame(Days = c(1, 5, NA, 7), Subject = c("308", "310", "308", "310"))
CASES <- list(
    list(case = "sleepstudy", data = "sleepstudy", form = Reaction ~ Days + (Days|Subject),
         nd = list(nd = ND_SS, nd2 = ND_SS2),
         se = list(default = list(), NA_ = list(re.form = NA), zero = list(re.form = ~0),
                   full = list(re.form = ~(Days|Subject)), sub = list(re.form = ~(1|Subject)),
                   ronly = list(random.only = TRUE),
                   nd = list(newdata = "nd", allow.new.levels = TRUE),
                   nd_nonew = list(newdata = "nd"),
                   nd_NA = list(newdata = "nd", re.form = NA),
                   nd_ronly = list(newdata = "nd", random.only = TRUE, allow.new.levels = TRUE),
                   nd2 = list(newdata = "nd2"), nd2_NA = list(newdata = "nd2", re.form = NA),
                   nd2_ronly = list(newdata = "nd2", random.only = TRUE))),
    list(case = "sleepstudy_ml", data = "sleepstudy", form = Reaction ~ Days + (Days|Subject),
         REML = FALSE, nd = list(nd = ND_SS),
         se = list(default = list(), nd = list(newdata = "nd", allow.new.levels = TRUE))),
    list(case = "cake", data = "cake", form = angle ~ recipe + temp + (1|replicate),
         nd = list(nd = data.frame(recipe = c("B", "C", "B"), temp = c(175, 200, 222.5),
                                   replicate = c(1L, 15L, 16L))),
         se = list(default = list(), NA_ = list(re.form = NA),
                   nd = list(newdata = "nd", allow.new.levels = TRUE),
                   nd_NA = list(newdata = "nd", re.form = NA))),
    list(case = "penicillin", data = "Penicillin", form = diameter ~ 1 + (1|plate) + (1|sample),
         nd = list(nd = data.frame(plate = c("a", "b", "z", "a"), sample = c("A", "F", "C", "B")),
                   nd2 = data.frame(plate = c("c", "b", "c"), sample = c("B", "B", "E"))),
         se = list(default = list(), plate = list(re.form = ~(1|plate)),
                   sample = list(re.form = ~(1|sample)),
                   nd = list(newdata = "nd", allow.new.levels = TRUE),
                   nd_sample = list(newdata = "nd", re.form = ~(1|sample)),
                   nd_plate = list(newdata = "nd", re.form = ~(1|plate), allow.new.levels = TRUE),
                   nd2 = list(newdata = "nd2"), nd2_sample = list(newdata = "nd2", re.form = ~(1|sample)))),
    list(case = "pastes", data = "Pastes", form = strength ~ 1 + (1|batch/cask),
         nd = list(nd = data.frame(batch = c("A", "A", "J", "Z", "B"), cask = c("a", "d", "c", "a", "b")),
                   nd2 = data.frame(batch = c("B", "C", "B"), cask = c("a", "b", "c"))),
         se = list(default = list(), nd = list(newdata = "nd", allow.new.levels = TRUE),
                   nd_batch = list(newdata = "nd", re.form = ~(1|batch), allow.new.levels = TRUE),
                   nd2 = list(newdata = "nd2"))),
    list(case = "dyestuff", data = "Dyestuff", form = Yield ~ 1 + (1|Batch),
         nd = list(nd = data.frame(Batch = c("A", "G", "C"))),
         se = list(default = list(), NA_ = list(re.form = NA),
                   nd = list(newdata = "nd", allow.new.levels = TRUE))),
    list(case = "three_terms", data = "sleepstudy_x",
         form = Reaction ~ Days + (Days|Subject) + (1|Subject:Half),
         nd = list(nd = data.frame(Days = c(0, 3, 7, 8), Subject = c("308", "309", "308", "999"),
                                   Half = c("a", "a", "c", "b"))),
         se = list(default = list(), sub = list(re.form = ~(Days|Subject)),
                   nd = list(newdata = "nd", allow.new.levels = TRUE))),
    list(case = "structured", data = "sleepstudy_x",
         form = Reaction ~ Days + (1|Subject:Half) + cs(Days|Subject) + diag(1|Phase),
         nd = list(nd = data.frame(Days = c(0, 3, 7, 8), Subject = c("308", "309", "308", "999"),
                                   Half = c("a", "a", "b", "b"), Phase = c("p0", "p1", "p2", "p9"))),
         se = list(default = list(), nd = list(newdata = "nd", allow.new.levels = TRUE))),
    list(case = "dblvert", data = "sleepstudy", form = Reaction ~ Days + (Days||Subject),
         nd = list(nd2 = ND_SS2, nd = ND_SS),
         se = list(default = list(), nd2 = list(newdata = "nd2"),
                   nd = list(newdata = "nd", allow.new.levels = TRUE))),
    list(case = "cake_int", data = "cake", form = angle ~ recipe * temp + offset(temp / 10) + (1|replicate),
         se = list(default = list())),
    list(case = "cake_contr", data = "cake", form = angle ~ recipe + temp + (recipe|replicate),
         contrasts = list(recipe = "contr.sum"), se = list(default = list())),
    list(case = "cake_rankdef", data = "cake", form = angle ~ temp + recipe + I(2 * temp) + (1|replicate),
         se = list(default = list())),
    list(case = "na_exclude", data = "sleepstudy_na", form = Reaction ~ Days + (Days|Subject),
         na.action = "na.exclude", nd = list(nd2 = ND_SS2),
         se = list(default = list(), NA_ = list(re.form = NA), nd2 = list(newdata = "nd2"))))

deparseArg <- function(v) if (inherits(v, "formula")) paste(deparse(v), collapse = " ") else
    if (is.logical(v) && is.na(v)) "NA" else format(v)

runCase <- function(cs) {
    out <- newdir(cs$case); P <- mkPut(out)
    classes <- COLS[[cs$data]]
    d <- readTyped(file.path(DATA, paste0(cs$data, ".csv")), classes)
    REML <- if (is.null(cs$REML)) TRUE else cs$REML
    args <- list(cs$form, d, REML = REML)
    if (!is.null(cs$na.action)) args$na.action <- cs$na.action
    if (!is.null(cs$contrasts)) args$contrasts <- cs$contrasts
    m <- do.call(lmer, args)
    facts <- list(data = paste0(cs$data, ".csv"), formula = deparse1(cs$form), REML = REML,
                  na_action = if (is.null(cs$na.action)) "" else cs$na.action,
                  contrasts = if (is.null(cs$contrasts)) ""
                              else paste(names(cs$contrasts), unlist(cs$contrasts), sep = "=", collapse = ";"))
    facts <- c(facts, setNames(as.list(classes), paste0("col_class_", names(classes))))
    for (nm in names(cs$nd)) {
        nd <- cs$nd[[nm]]
        ndc <- vapply(nd, function(v) class(v)[1], "")
        write.csv(nd, file.path(out, paste0(nm, ".csv")), row.names = FALSE)
        stopifnot(identical(read.csv(file.path(out, paste0(nm, ".csv")), colClasses = ndc), nd))
        facts <- c(facts, setNames(list(paste(names(ndc), ndc, sep = "=", collapse = ";")),
                                   paste0("ndclass_", nm)))
    }
    P$put("fixef", fixef(m), "f8"); P$put("theta", getME(m, "theta"), "f8")
    P$put("sigma", sigma(m), "f8")
    vf <- vcov(m, full = TRUE)
    stopifnot(is(vf, "dsCMatrix"), identical(vf, vcov_full_ref(m)))
    P$put("vcov_full", as.matrix(vf), "f8", dim(vf))
    facts$vcov_full_names <- rownames(vf)
    for (nm in names(cs$se)) {
        a <- cs$se[[nm]]
        spec <- paste(names(a), vapply(a, deparseArg, ""), sep = "=", collapse = "; ")
        if (is.character(a$newdata)) a$newdata <- cs$nd[[a$newdata]]
        r <- tryCatch(do.call(predict, c(list(m), a, list(se.fit = TRUE))), error = function(e) e)
        facts[[paste0("se_", nm)]] <- spec
        if (inherits(r, "error")) {
            facts[[paste0("err_", nm)]] <- conditionMessage(r)
            next
        }
        stopifnot(identical(names(r), c("fit", "se.fit")))
        P$put(paste0("fit_", nm), unname(r$fit), "f8")
        P$put(paste0("sefit_", nm), unname(r$se.fit), "f8")
    }
    facts <- c(facts, infFacts(m, P))
    writeFacts(out, facts)
    writeLines(c(paste0("# Track U: ", cs$case, " (tools/gen_fixture_leftovers.R)"), P$manifest()),
               file.path(out, "manifest.txt"))
}
## ---- WP-INF leftovers: terms, model.matrix attributes, getME names ----------------------
termsFacts <- function(tt, key, P) {
    a <- attributes(tt)
    P$put(paste0(key, "_factors"), a$factors, "i4",
          if (length(a$factors)) dim(a$factors) else c(length(a$variables) - 1L, 0L))
    list2 <- list(vapply(as.list(a$variables)[-1], deparse1, ""), a$term.labels, a$order,
                  a$intercept, a$response, if (is.null(a$offset)) "NULL" else a$offset)
    setNames(list2, paste0(key, c("_variables", "_labels", "_order", "_intercept", "_response", "_offset")))
}
csc <- function(P, name, A) {
    A <- as(as(A, "generalMatrix"), "CsparseMatrix")
    P$put(paste0(name, ".x"), A@x, "f8"); P$put(paste0(name, ".i"), A@i, "i4")
    P$put(paste0(name, ".p"), A@p, "i4")
    environment(P$put)$manifest <- c(environment(P$put)$manifest, paste(name, "csc", A@Dim[1], A@Dim[2]))
}
infFacts <- function(m, P) {
    f <- c(termsFacts(terms(m), "terms", P),
           termsFacts(terms(m, fixed.only = FALSE), "termsfr", P),
           termsFacts(terms(m, random.only = TRUE), "termsre", P))
    X <- model.matrix(m)
    P$put("mm_X", X, "f8", dim(X))
    f$mm_colnames <- colnames(X); f$mm_assign <- attr(X, "assign")
    ctr <- attr(X, "contrasts")
    stopifnot(all(vapply(ctr, is.character, NA)))       # no matrix contrasts in these cases
    f$mm_contrasts <- if (is.null(ctr)) "NULL" else paste(names(ctr), vapply(ctr, function(v)
        if (is.character(v)) v else "<matrix>", ""), sep = "=", collapse = ";")
    stopifnot(identical(model.matrix(m, "random"), getME(m, "Z")),
              is.null(model.matrix(m, "nonsense")))
    L <- getME(m, "L")
    P$put("L_x", L@x, "f8"); P$put("L_perm", L@perm, "i4")
    ST <- getME(m, "ST"); Tl <- getME(m, "Tlist"); Zl <- getME(m, "Ztlist"); mm <- getME(m, "mmList")
    f$ST_names <- names(ST); f$Tlist_names <- names(Tl)
    for (k in seq_along(ST)) P$put(paste0("ST_", k), ST[[k]], "f8", dim(ST[[k]]))
    for (k in seq_along(Tl)) P$put(paste0("Tlist_", k), Tl[[k]], "f8", dim(Tl[[k]]))
    f$Ztlist_names <- ifelse(is.na(names(Zl)), "NA", names(Zl))
    for (k in seq_along(Zl)) csc(P, paste0("Ztlist_", k), Zl[[k]])
    f$mmList_names <- names(mm)
    for (k in seq_along(mm)) {
        P$put(paste0("mmList_", k), mm[[k]], "f8", dim(mm[[k]]))
        f[[paste0("mmList_", k, "_colnames")]] <- colnames(mm[[k]])
        f[[paste0("mmList_", k, "_assign")]] <- attr(mm[[k]], "assign")
        ctr <- attr(mm[[k]], "contrasts")
        f[[paste0("mmList_", k, "_contrasts")]] <- if (is.null(ctr)) "NULL" else
            paste(names(ctr), unlist(ctr), sep = "=", collapse = ";")
    }
    da <- getME(m, "devarg")
    f$devarg_names <- names(da); P$put("devarg", da, "f8")
    df <- getME(m, "devfun")
    th2 <- da * 1.1 + 0.01
    P$put("devfun_at", c(df(da), df(th2)), "f8")
    ## the fit's own pp/resp were moved to th2: live fields change, slots (u) do not
    for (nm in c("u", "b", "mu", "RX")) P$put(paste0(nm, "_after_devfun"), as.vector(getME(m, nm)), "f8")
    P$put("Lambdat_after_devfun", getME(m, "Lambdat")@x, "f8")
    f$nb_theta <- getME(m, "glmer.nb.theta")
    f$ALL_names <- names(getME(m, "ALL"))
    f
}

## the fitted model's vcov(full = TRUE) is lme4's vcov_full (checked once per case)
vcov_full_ref <- function(m) lme4:::vcov_full(m, sigma(m))

for (cs in CASES) runCase(cs)

## ---- CHOLMOD error-handler parity (DESIGN D6 open; docs/tracks/ESCALATION_U.md) ----------
## lme4's devfun at theta where LamtUt LamtUt' + I is numerically not positive definite:
## R's Matrix error handler (stubs.c, installed by M_cholmod_start) turns CHOLMOD's
## status into R warnings / errors. Facts in cholmod.txt (not facts.txt: no fit case).
cholmodCase <- function() {
    out <- newdir("cholmod_notposdef"); P <- mkPut(out)
    m <- lmer(Reaction ~ Days + (Days|Subject), readTyped(file.path(DATA, "sleepstudy.csv"), COLS$sleepstudy))
    df <- getME(m, "devfun")
    TH <- list(c(1, 0, 1), c(0, 1e20, 1e20), c(0, 1e10, 3e10), c(0, 1e100, 1e100), c(1e10, 0, 1e10))
    facts <- list()
    for (k in seq_along(TH)) {
        w <- character()
        r <- withCallingHandlers(tryCatch(df(TH[[k]]), error = function(e) conditionMessage(e)),
                                 warning = function(x) { w <<- c(w, conditionMessage(x))
                                                         invokeRestart("muffleWarning") })
        P$put(paste0("theta_", k), TH[[k]], "f8")
        if (is.character(r)) facts[[paste0("error_", k)]] <- r
        else P$put(paste0("dev_", k), r, "f8")
        facts[[paste0("warnings_", k)]] <- if (length(w)) w else ""
    }
    writeLines(paste(names(facts), vapply(facts, fmt, ""), sep = "\t"), file.path(out, "cholmod.txt"))
    writeLines(c("# Track U: CHOLMOD warnings (tools/gen_fixture_leftovers.R)", P$manifest()),
               file.path(out, "manifest.txt"))
}
cholmodCase()
