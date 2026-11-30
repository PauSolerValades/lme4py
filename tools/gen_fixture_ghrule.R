# Dump lme4 2.0-6's GHrule(ord) for ord = 1..20 as binary fixtures (D8), so the
# Python port uses R's exact quadrature nodes/weights (from fgq_rules in sysdata.rda).
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_ghrule.R
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)
stopifnot(packageVersion("lme4") == "2.1.0")

root <- "tests/fixtures/glmer_ghrule"
unlink(root, recursive = TRUE); dir.create(root, recursive = TRUE)
man <- character()
put <- function(name, v, dtype) {
    f <- file.path(root, paste0(name, ".", dtype))
    if (dtype == "f8") writeBin(as.double(v), f, size = 8, endian = "little")
    else writeBin(as.integer(v), f, size = 4, endian = "little")
    man <<- c(man, paste(name, dtype, length(v)))
}
for (ord in 1:20) {
    M <- GHrule(ord)
    stopifnot(ncol(M) == 3L)
    put(sprintf("gq%d_z", ord), M[, 1], "f8")
    put(sprintf("gq%d_w", ord), M[, 2], "f8")
    put(sprintf("gq%d_ldnorm", ord), M[, 3], "f8")
}
writeLines(c("# GHrule fixtures: R fgq_rules rescaled, repositioned and ldnorm'd",
             "# columns z, w, ldnorm per order (as.matrix(GHrule(ord)))", man),
           file.path(root, "manifest.txt"))
cat("wrote", length(man), "arrays\n")