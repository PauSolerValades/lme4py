# Track P1 (E8, time-boxed): can lme4's internal GQN table be regenerated bitwise from
# SparseGrid's createSparseGrid("GQN", d, k)? Answer: no (TRACK_P1_NOTES, item 4).
# Needs SparseGrid 0.8.2 (dev-only, network): in a mktemp -d directory,
#   curl -fsSLO https://cran.r-project.org/src/contrib/SparseGrid_0.8.2.tar.gz
#   R CMD INSTALL -l lib SparseGrid_0.8.2.tar.gz
# Run: SGLIB=<that dir>/lib PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH \
#      Rscript --vanilla tools/gqn_regen_attempt.R
# Prints, over every GQN entry with d <= 3 (41,806 rows), how many of lme4's weights equal
# SparseGrid's per-node weight under each hypothesis: raw (no normalization), normalized
# by R's long-double sum (what createSparseGrid returns), by a plain double sum in
# order / reversed; then the same with the full (two-sided) 1-D rules and sym = FALSE.
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)
library(SparseGrid, lib.loc = Sys.getenv("SGLIB")); stopifnot(packageVersion("SparseGrid", Sys.getenv("SGLIB")) == "0.8.2")
G <- lme4:::GQN
csg <- SparseGrid::createSparseGrid
body(csg)[[length(body(csg)) - 1]] <- quote(NULL)       # drop 'weights <- weights / sum(weights)'
environment(csg) <- asNamespace("SparseGrid")
full <- function(level) {                               # the two-sided 1-D Gauss-Hermite rule
    r <- eval(call("GQN", level), asNamespace("SparseGrid")); pos <- r$nodes > 0
    list(nodes = c(-rev(r$nodes[pos]), r$nodes[!pos], r$nodes[pos]),
         weights = c(rev(r$weights[pos]), r$weights[!pos], r$weights[pos]))
}
dsum <- function(w) { s <- 0; for (v in w) s <- s + v; s }
key <- function(v) paste(sprintf("%.17g", sort(abs(v))), collapse = ",")
for (variant in c("sym", "full")) {
    tot <- c(raw = 0, ld = 0, dbl = 0, dblrev = 0, rows = 0)
    for (d in 1:3) for (k in seq_along(G[[d]])) {
        g <- G[[d]][[k]]; if (is.null(dim(g))) g <- matrix(as.double(g), nrow = 1)
        s <- if (variant == "sym") csg("GQN", d, k) else suppressWarnings(csg(full, d, k, sym = FALSE))
        i <- match(apply(g[, -1, drop = FALSE], 1, key), apply(s$nodes, 1, key))
        stopifnot(!anyNA(i))                            # every lme4 node is a SparseGrid node
        raw <- s$weights[i]; w <- g[, 1]
        tot <- tot + c(sum(raw == w), sum(raw / sum(s$weights) == w),
                       sum(raw / dsum(s$weights) == w), sum(raw / dsum(rev(s$weights)) == w),
                       nrow(g))
    }
    cat(variant, ":", paste(names(tot), tot, sep = "=", collapse = " "), "\n")
}
