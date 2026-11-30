# Track V (E5): R's text for a CHOLMOD *error* inside lme4's devfun, from a genuine
# out-of-memory: a devfun call under an address-space limit (prlimit on R's own pid)
# just above R's current size, so that CHOLMOD's own allocation fails, not R's/Eigen's.
# R's handler (Matrix stubs.c) turns it into Rf_error("CHOLMOD error '%s' at file '%s',
# line %d"). Writes tests/fixtures/cholmod_handler/oom/facts.txt (key<TAB>value, D8).
# Usage: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_cholmod_oom.R
# Needs util-linux prlimit and ~20 GB of address space (OpenBLAS reserves most of it).
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)
out <- file.path("tests", "fixtures", "cholmod_handler", "oom")
dir.create(out, recursive = TRUE, showWarnings = FALSE)

# Data recipe (tests/test_cholmod_handler.py rebuilds it): n rows, 1000 groups, nc - 1
# slopes; LamtUt has n * nc nonzeros (60 MB as CSC: well above malloc's mmap threshold).
n <- 500000L; nc <- 10L
i <- seq_len(n)
d <- data.frame(g = factor(sprintf("%03d", i %% 1000L)), y = cos(i))
for (k in 1:(nc - 1)) d[[paste0("x", k)]] <- sin(i * k)
form <- paste("y ~ 1 + (", paste0("x", 1:(nc - 1), collapse = " + "), "| g)")
devfun <- lmer(as.formula(form), d, devFunOnly = TRUE,
               control = lmerControl(check.nobs.vs.nRE = "ignore"))
pp <- environment(devfun)$pp
th <- pp$theta
nnz <- length(pp$LamtUt@x)
vm <- function() 1024 * as.numeric(strsplit(trimws(sub("VmSize:", "", grep("^VmSize:",
          readLines("/proc/self/status"), value = TRUE))), " ")[[1]][1])
setAS <- function(lim) stopifnot(system(sprintf("prlimit --pid %d --as=%s:", Sys.getpid(), lim)) == 0)

before <- devfun(th)
seen <- character()
# Descending headroom: no error, then CHOLMOD's allocation fails, then Eigen's
# (std::bad_alloc), where the scan stops (lower limits would also stop prlimit itself).
for (fac in seq(3, 0, by = -0.05)) {
    setAS(sprintf("%.0f", vm() + fac * nnz * 12))
    r <- tryCatch({ devfun(th); "" }, error = function(e) conditionMessage(e))
    setAS("unlimited")
    if (startsWith(r, "CHOLMOD error")) seen <- c(seen, r)
    else if (nzchar(r)) break
}
after <- devfun(th)
facts <- c(formula = form, n = n, groups = 1000L, nnz_LamtUt = nnz,
           error = seen[1], errors_seen = paste(unique(seen), collapse = "\t"),
           recovered = identical(before, after))
writeLines(paste(names(facts), facts, sep = "\t"), file.path(out, "facts.txt"))
