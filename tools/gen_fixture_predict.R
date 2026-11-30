# Track L (WP-PRED): R fixtures for predict() / simulate() and R's RNG.
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_predict.R
# Writes tests/fixtures/predict/<case>/ (format DESIGN D8: binary arrays +
# manifest.txt, text facts in facts.txt as key<TAB>value).
#
#  rng/      set.seed(s) for many seeds: .Random.seed right after set.seed,
#            runif(700) and rnorm(700) from that state (each crosses two
#            Mersenne-Twister regenerations), a mixed sequence of calls of
#            per-seed lengths and the final .Random.seed; qnorm() on a p grid
#            reaching both AS 241 tail branches.
#  matprod/  R's X %*% beta (BLAS dgemv) on random X (p = 2..6), beta.
#  denovo/   mkDataTemplate (rfunc = rnorm after set.seed), mkParsTemplate and
#            simulate(<formula>, newdata, newparams) (lme4 .simulateFun, object missing).
#  <model>/  a genuine lmer() fit on tests/data/<dataset>.csv read back with R's
#            column classes, then genuine predict()/simulate() calls; the
#            newdata frame is written to newdata.csv (read back, identical).
#            Errors R raises are recorded as text facts (err_*).
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)
stopifnot(packageVersion("lme4") == "2.1.0", packageVersion("Matrix") == "1.7.5",
          getRversion() == "4.5.3")
invisible(Sys.setlocale("LC_COLLATE", "C"))      # factor levels as the port (D9 B2)
stopifnot(identical(RNGkind(), c("Mersenne-Twister", "Inversion", "Rejection")))
OUT <- "tests/fixtures/predict"
DATA <- "tests/data"

## ---- writers (as tools/gen_fixture_shapes.R) ---------------------------------------
mkPut <- function(out) {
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
    list(put = put, manifest = function() manifest)
}
fmt <- function(v) if (is.numeric(v)) paste(sprintf("%.17g", v), collapse = " ") else paste(v, collapse = " ")
writeFacts <- function(out, facts)
    writeLines(paste(names(facts), vapply(facts, fmt, ""), sep = "\t"), file.path(out, "facts.txt"))
newdir <- function(case) {
    out <- file.path(OUT, case)
    unlink(out, recursive = TRUE); dir.create(out, recursive = TRUE)
    out
}

## ---- 1. RNG ------------------------------------------------------------------------------
rng <- function() {
    out <- newdir("rng"); P <- mkPut(out)
    set.seed(20250101L)
    seeds <- c(0L, 1L, -1L, 42L, 69069L, 123456789L, .Machine$integer.max,
               -.Machine$integer.max, sample.int(.Machine$integer.max, 32L) * sample(c(-1L, 1L), 32L, TRUE))
    S <- length(seeds)
    lens <- c(1L, 2L, 5L, 311L, 312L, 313L, 623L, 624L, 625L, 1000L, 7L)
    state0 <- unif <- norm <- stateEnd <- NULL; mixlen <- integer(); mixed <- double()
    for (k in seq_len(S)) {
        set.seed(seeds[k]); state0 <- cbind(state0, .Random.seed)
        unif <- cbind(unif, runif(700))
        set.seed(seeds[k]); norm <- cbind(norm, rnorm(700))
        set.seed(seeds[k])
        n3 <- c(lens[(k - 1) %% 11 + 1], lens[k %% 11 + 1], lens[(k + 1) %% 11 + 1])
        mixed <- c(mixed, rnorm(n3[1]), runif(n3[2]), rnorm(n3[3]))
        mixlen <- c(mixlen, n3)
        stateEnd <- cbind(stateEnd, .Random.seed)
    }
    ## set.seed(<double>) truncates as asInteger (checked here, used by the test)
    set.seed(3.7); a <- .Random.seed; set.seed(3L); stopifnot(identical(a, .Random.seed))
    set.seed(-3.7); a <- .Random.seed; set.seed(-3L); stopifnot(identical(a, .Random.seed))
    p <- c(seq(0.001, 0.999, length.out = 999), 0.075, 0.925, 0.5, 0.0749999, 0.9250001,
           exp(-25) * c(0.999, 1, 1.001), 1 - 1e-12, 10^-(1:316), 2^-(30:62))
    P$put("seeds", seeds, "i4"); P$put("state0", state0, "i4", dim(state0))
    P$put("unif", unif, "f8", dim(unif)); P$put("norm", norm, "f8", dim(norm))
    P$put("mixlen", mixlen, "i4", c(3L, S)); P$put("mixed", mixed, "f8")
    P$put("stateEnd", stateEnd, "i4", dim(stateEnd))
    P$put("qnorm_p", p, "f8"); P$put("qnorm_q", qnorm(p), "f8")
    writeLines(c("# Track L: R's RNG (tools/gen_fixture_predict.R)", P$manifest()),
               file.path(out, "manifest.txt"))
}

## ---- 1b. X %*% beta (array.c matprod -> BLAS dgemv): random probes --------------------
matprod <- function() {
    out <- newdir("matprod"); P <- mkPut(out)
    set.seed(20250102L)
    for (p in 2:6) {
        X <- matrix(rnorm(300 * p), 300); b <- rnorm(p)
        P$put(paste0("X", p), X, "f8", dim(X)); P$put(paste0("b", p), b, "f8")
        P$put(paste0("y", p), drop(X %*% b), "f8")
    }
    writeLines(c("# Track L: R's X %*% beta (tools/gen_fixture_predict.R)", P$manifest()),
               file.path(out, "manifest.txt"))
}

## ---- 2. models: predict / simulate ----------------------------------------------------
COLS <- list(
    sleepstudy   = c(Reaction = "numeric", Days = "numeric", Subject = "factor"),
    cake         = c(angle = "integer", recipe = "factor", temp = "numeric", replicate = "integer"),
    Penicillin   = c(diameter = "numeric", plate = "factor", sample = "factor"),
    Pastes       = c(strength = "numeric", batch = "factor", cask = "factor"),
    sleepstudy_x = c(Reaction = "numeric", Days = "numeric", Subject = "factor", Half = "character",
                     x2 = "numeric", Phase = "character", fDays = "character"))
readTyped <- function(file, classes) {
    d <- read.csv(file, colClasses = ifelse(classes == "factor", "character", classes))
    stopifnot(identical(names(d), names(classes)))
    for (nm in names(classes)[classes == "factor"]) d[[nm]] <- factor(d[[nm]])
    d
}
errMsg <- function(expr) {
    r <- tryCatch({ expr; NA_character_ }, error = conditionMessage)
    stopifnot(!is.na(r))
    r
}

## Each case: data, formula, newdata (data.frame), predict calls (name = list of
## args), simulate calls, error calls (name = list of args).
NA_ <- NA
CASES <- list(
    list(case = "sleepstudy", data = "sleepstudy", form = Reaction ~ Days + (Days|Subject),
         nd = data.frame(Days = c(0, 2.5, 9, 4, 11, 1),
                         Subject = c("308", "999", "372", "999", "330", "1000")),
         pred = list(default = list(), NA_ = list(re.form = NA), zero = list(re.form = ~0),
                     sub = list(re.form = ~(1|Subject)), full = list(re.form = ~(Days|Subject)),
                     ronly = list(random.only = TRUE),
                     nd = list(newdata = TRUE, allow.new.levels = TRUE),
                     nd_NA = list(newdata = TRUE, re.form = NA),
                     nd_sub = list(newdata = TRUE, re.form = ~(1|Subject), allow.new.levels = TRUE),
                     nd_ronly = list(newdata = TRUE, random.only = TRUE, allow.new.levels = TRUE)),
         sim = list(a = list(nsim = 3, seed = 101), u = list(nsim = 2, seed = 7, use.u = TRUE),
                    sub = list(nsim = 1, seed = 3, re.form = ~(1|Subject)),
                    u0 = list(nsim = 2, seed = 8, use.u = FALSE),
                    nd = list(nsim = 2, seed = 5, newdata = TRUE, allow.new.levels = TRUE),
                    nd_u = list(nsim = 1, seed = 9, newdata = TRUE, use.u = TRUE,
                                allow.new.levels = TRUE)),
         err = list(nd = list(newdata = TRUE),
                    sim_nd = list(sim = TRUE, newdata = TRUE, seed = 1))),
    list(case = "cake", data = "cake", form = angle ~ recipe + temp + (1|replicate),
         nd = data.frame(recipe = c("B", "C", "B"), temp = c(175, 200, 222.5),
                         replicate = c(1L, 15L, 16L)),
         nd_bad = data.frame(recipe = c("B", "D"), temp = c(175, 200), replicate = c(1L, 2L)),
         pred = list(NA_ = list(re.form = NA),
                     nd = list(newdata = TRUE, allow.new.levels = TRUE),
                     nd_NA = list(newdata = TRUE, re.form = NA)),
         sim = list(a = list(nsim = 2, seed = 21),
                    nd = list(nsim = 3, seed = 22, newdata = TRUE, allow.new.levels = TRUE)),
         err = list(nd = list(newdata = TRUE), nd_bad = list(newdata = "bad", re.form = NA))),
    list(case = "cake_ftemp", data = "cake", form = angle ~ recipe + factor(temp) + (1|replicate),
         nd = data.frame(recipe = c("A", "C"), temp = c(225, 175), replicate = c(3L, 4L)),
         nd_bad = data.frame(recipe = c("A", "C"), temp = c(225, 300), replicate = c(3L, 4L)),
         pred = list(nd = list(newdata = TRUE), nd_NA = list(newdata = TRUE, re.form = NA)),
         sim = list(nd = list(nsim = 1, seed = 31, newdata = TRUE)),
         err = list(nd_bad = list(newdata = "bad"))),
    list(case = "penicillin", data = "Penicillin", form = diameter ~ 1 + (1|plate) + (1|sample),
         nd = data.frame(plate = c("a", "b", "z", "a"), sample = c("A", "F", "C", "B")),
         pred = list(sub = list(re.form = ~(1|sample)),
                     nd = list(newdata = TRUE, allow.new.levels = TRUE),
                     nd_plate = list(newdata = TRUE, re.form = ~(1|plate), allow.new.levels = TRUE),
                     nd_sample = list(newdata = TRUE, re.form = ~(1|sample))),
         sim = list(a = list(nsim = 2, seed = 11),
                    nd = list(nsim = 1, seed = 12, newdata = TRUE, allow.new.levels = TRUE),
                    plate = list(nsim = 2, seed = 15, re.form = ~(1|plate))),
         err = list(nd = list(newdata = TRUE))),
    list(case = "pastes", data = "Pastes", form = strength ~ 1 + (1|batch/cask),
         nd = data.frame(batch = c("A", "A", "J", "Z", "B"), cask = c("a", "d", "c", "a", "b")),
         pred = list(full = list(re.form = ~(1|batch/cask)),
                     nd = list(newdata = TRUE, allow.new.levels = TRUE),
                     nd_batch = list(newdata = TRUE, re.form = ~(1|batch), allow.new.levels = TRUE)),
         sim = list(a = list(nsim = 2, seed = 13),
                    nd = list(nsim = 2, seed = 14, newdata = TRUE, allow.new.levels = TRUE)),
         err = list(nd = list(newdata = TRUE))),
    list(case = "three_terms", data = "sleepstudy_x",
         form = Reaction ~ Days + (Days|Subject) + (1|Subject:Half),
         nd = data.frame(Days = c(0, 3, 7, 8), Subject = c("308", "309", "308", "999"),
                         Half = c("a", "a", "c", "b")),
         pred = list(NA_ = list(re.form = NA), full = list(re.form = ~(Days|Subject) + (1|Subject:Half)),
                     sub = list(re.form = ~(Days|Subject)),
                     nd = list(newdata = TRUE, allow.new.levels = TRUE)),
         sim = list(a = list(nsim = 4, seed = 17), u = list(nsim = 1, seed = 18, use.u = TRUE),
                    sub = list(nsim = 3, seed = 19, re.form = ~(1|Subject:Half)),
                    nd = list(nsim = 5, seed = 20, newdata = TRUE, allow.new.levels = TRUE)),
         err = list(nd = list(newdata = TRUE))),
    list(case = "structured", data = "sleepstudy_x",
         form = Reaction ~ Days + (1|Subject:Half) + cs(Days|Subject) + diag(1|Phase),
         nd = data.frame(Days = c(0, 3, 7, 8), Subject = c("308", "309", "308", "999"),
                         Half = c("a", "a", "b", "b"), Phase = c("p0", "p1", "p2", "p9")),
         pred = list(full = list(re.form = ~(1|Subject:Half) + cs(Days|Subject) + diag(1|Phase)),
                     sub = list(re.form = ~cs(Days|Subject)),
                     nd = list(newdata = TRUE, allow.new.levels = TRUE)),
         sim = list(a = list(nsim = 2, seed = 23), sub = list(nsim = 1, seed = 24, re.form = ~cs(Days|Subject)),
                    nd = list(nsim = 2, seed = 25, newdata = TRUE, allow.new.levels = TRUE)),
         err = list(nd = list(newdata = TRUE))))

deparseArg <- function(v) if (inherits(v, "formula")) paste(deparse(v), collapse = " ") else
    if (is.logical(v) && is.na(v)) "NA" else format(v)
callFacts <- function(prefix, args)
    setNames(lapply(args, deparseArg), paste0(prefix, "_", names(args)))

runCase <- function(cs) {
    out <- newdir(cs$case); P <- mkPut(out)
    classes <- COLS[[cs$data]]
    d <- readTyped(file.path(DATA, paste0(cs$data, ".csv")), classes)
    m <- lmer(cs$form, d)
    ndc <- vapply(cs$nd, function(v) class(v)[1], "")
    write.csv(cs$nd, file.path(out, "newdata.csv"), row.names = FALSE)
    stopifnot(identical(read.csv(file.path(out, "newdata.csv"), colClasses = ndc), cs$nd))
    facts <- list(data = paste0(cs$data, ".csv"), formula = deparse1(cs$form), REML = "TRUE")
    facts <- c(facts, setNames(as.list(classes), paste0("col_class_", names(classes))),
               setNames(as.list(ndc), paste0("nd_class_", names(ndc))))
    if (!is.null(cs$nd_bad)) {
        ndb <- vapply(cs$nd_bad, function(v) class(v)[1], "")
        write.csv(cs$nd_bad, file.path(out, "newdata_bad.csv"), row.names = FALSE)
        stopifnot(identical(read.csv(file.path(out, "newdata_bad.csv"), colClasses = ndb), cs$nd_bad))
        facts <- c(facts, setNames(as.list(ndb), paste0("ndbad_class_", names(ndb))))
    }
    P$put("fixef", fixef(m), "f8"); P$put("theta", getME(m, "theta"), "f8")
    P$put("sigma", sigma(m), "f8")
    resolve <- function(a) {
        if (isTRUE(a$newdata)) a$newdata <- cs$nd
        else if (identical(a$newdata, "bad")) a$newdata <- cs$nd_bad
        a
    }
    for (nm in names(cs$pred)) {
        a <- cs$pred[[nm]]
        p <- do.call(predict, c(list(m), resolve(a)))
        stopifnot(is.numeric(p), !anyNA(p))
        P$put(paste0("pred_", nm), unname(p), "f8")
        facts <- c(facts, setNames(list(paste(names(a), vapply(a, deparseArg, ""), sep = "=", collapse = "; ")),
                                   paste0("pred_", nm)))
    }
    for (nm in names(cs$sim)) {
        a <- cs$sim[[nm]]
        s <- do.call(simulate, c(list(m), resolve(a)))
        stopifnot(identical(names(s), paste0("sim_", seq_len(a$nsim))))
        P$put(paste0("sim_", nm), as.matrix(s), "f8", dim(s))
        P$put(paste0("simseed_", nm), attr(s, "seed"), "i4")
        facts <- c(facts, setNames(list(paste(names(a), vapply(a, deparseArg, ""), sep = "=", collapse = "; ")),
                                   paste0("sim_", nm)),
                   setNames(list(paste(row.names(s), collapse = " ")), paste0("simrows_", nm)))
    }
    for (nm in names(cs$err)) {
        a <- resolve(cs$err[[nm]])
        if (isTRUE(a$sim)) { a$sim <- NULL; msg <- errMsg(do.call(simulate, c(list(m), a))) }
        else msg <- errMsg(do.call(predict, c(list(m), a)))
        facts <- c(facts, setNames(list(gsub("\n", "\\\\n", msg)), paste0("err_", nm)))
    }
    writeFacts(out, facts)
    writeLines(c(paste0("# Track L: ", cs$case, " (tools/gen_fixture_predict.R)"), P$manifest()),
               file.path(out, "manifest.txt"))
}

## ---- 3. de novo: mkDataTemplate, mkParsTemplate, simulate(<formula>) --------------------
denovo <- function() {
    out <- newdir("denovo"); P <- mkPut(out); facts <- list()
    named <- function(prefix, v) setNames(list(paste(names(v), collapse = "\t"), unname(v)),
                                          paste0(prefix, c("_names", "_values")))
    ## 1: one-sided, covariate from rnorm
    f1 <- ~ Days + (Days|Subject)
    set.seed(41); dt1 <- mkDataTemplate(f1, nGrps = 6, nPerGrp = 3, rfunc = rnorm)
    stopifnot(identical(names(dt1), c("Subject", "Days")), identical(levels(dt1$Subject), as.character(1:6)))
    P$put("dt1_Subject", as.integer(dt1$Subject), "i4"); P$put("dt1_Days", dt1$Days, "f8")
    pr1 <- mkParsTemplate(f1)
    facts <- c(facts, named("pt1_beta", pr1$beta), named("pt1_theta", pr1$theta), pt1_sigma = pr1$sigma)
    pr1$beta[] <- c(250, 10); pr1$theta[] <- c(0.9, 0.1, 0.3); pr1$sigma <- 25
    s1 <- simulate(f1, nsim = 2, seed = 42, newdata = dt1, newparams = pr1)
    P$put("sim1", as.matrix(s1), "f8", dim(s1)); P$put("simseed1", attr(s1, "seed"), "i4")
    facts <- c(facts, named("p1_beta", pr1$beta), named("p1_theta", pr1$theta), p1_sigma = pr1$sigma,
               sim1 = "formula=~Days + (Days | Subject); nsim=2; seed=42")
    ## 2: two-sided (LHS evaluated in newdata), crossed, >= 10 levels, rfunc arguments,
    ##    theta given in another order than R's (matchNames reorders)
    f2 <- y ~ x + (1|a) + (1|b)
    set.seed(43); dt2 <- mkDataTemplate(f2, nGrps = 12, nPerGrp = 2, rfunc = rnorm, mean = 5, sd = 2)
    stopifnot(identical(names(dt2), c("a", "b", "y", "x")))
    for (nm in c("a", "b")) { stopifnot(identical(levels(dt2[[nm]]), as.character(1:12)))
                              P$put(paste0("dt2_", nm), as.integer(dt2[[nm]]), "i4") }
    P$put("dt2_y", dt2$y, "f8"); P$put("dt2_x", dt2$x, "f8")
    pr2 <- mkParsTemplate(f2, dt2)
    facts <- c(facts, named("pt2_beta", pr2$beta), named("pt2_theta", pr2$theta))
    pr2$beta[] <- c(1, -0.5); pr2$theta <- c(b.Intercept = 1.3, a.Intercept = 0.7)
    names(pr2$theta) <- rev(names(mkParsTemplate(f2, dt2)$theta)); pr2$sigma <- 0.8
    s2 <- simulate(f2, nsim = 3, seed = 44, newdata = dt2, newparams = pr2)
    P$put("sim2", as.matrix(s2), "f8", dim(s2)); P$put("simseed2", attr(s2, "seed"), "i4")
    facts <- c(facts, named("p2_beta", pr2$beta), named("p2_theta", pr2$theta), p2_sigma = pr2$sigma)
    ## 3: mkParsTemplate without data (mkMinimalData); errors
    pr3 <- mkParsTemplate(y ~ x + f + (x|g) + (1|h))
    facts <- c(facts, named("pt3_beta", pr3$beta), named("pt3_theta", pr3$theta))
    facts$err_nosigma <- errMsg(simulate(f1, newdata = dt1, newparams = pr1[c("beta", "theta")]))
    facts$err_badname <- errMsg(simulate(f1, newdata = dt1, newparams = c(pr1, list(phi = 1))))
    facts$err_len <- errMsg(simulate(f1, newdata = dt1, newparams = list(beta = 1, theta = pr1$theta, sigma = 1)))
    writeFacts(out, facts)
    writeLines(c("# Track L: de novo simulation (tools/gen_fixture_predict.R)", P$manifest()),
               file.path(out, "manifest.txt"))
}

rng()
matprod()
denovo()
for (cs in CASES) runCase(cs)
cat("done\n")
