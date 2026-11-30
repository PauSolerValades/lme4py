# Track Z2 (owner decision E8): lme4 2.0-6's internal GQN table (R/sysdata.rda, used by
# GQdk) shipped as package data, because it cannot be regenerated bitwise: its 1-D
# Gauss-Hermite rules are tabulated constants (sparse-grids.de via SparseGrid) and
# SparseGrid 0.8.2's createSparseGrid("GQN") gives other weight bits for (d, k) = (2, 5),
# (3, 4), ... (TRACK_Z2_NOTES).
# Writes lme4python/data/GQN.f8.z  (zlib stream of little-endian float64: every entry
#                                   GQN[[d]][[k]] as a column-major vector, in d, k order)
#        lme4python/data/GQN.index (d k nrow ncol offset, one line per entry; nrow = 0
#                                   marks an R vector of length ncol)
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_gqn_table.R
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)
stopifnot(packageVersion("lme4") == "2.1.0")
G <- lme4:::GQN
vals <- numeric(); idx <- character(); off <- 0
for (d in seq_along(G)) for (k in seq_along(G[[d]])) {
    g <- G[[d]][[k]]
    v <- as.double(g)                       # column-major; integer entries become double
    dims <- if (is.null(dim(g))) c(0L, length(g)) else dim(g)
    idx <- c(idx, paste(d, k, dims[1], dims[2], off))
    vals <- c(vals, v); off <- off + length(v)
}
stopifnot(length(vals) == 326359L)
raw <- writeBin(vals, raw(), size = 8, endian = "little")
z <- memCompress(raw, "gzip")               # zlib format, no timestamp: reproducible
stopifnot(identical(readBin(memDecompress(z, "gzip"), "double", length(vals), 8, endian = "little"),
                    vals))
writeBin(z, "lme4python/data/GQN.f8.z")
writeLines(c("# lme4 2.1-0 GQN: d k nrow ncol offset (nrow 0 = vector); tools/gen_gqn_table.R",
             idx), "lme4python/data/GQN.index")
cat("wrote", length(vals), "values,", length(idx), "entries,", length(z), "bytes\n")
