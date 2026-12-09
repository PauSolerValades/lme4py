# Track Q1: R 4.5.3's family closures (stats::make.link / family()) on dense grids, the
# reference for the family/link callbacks lme4python hands to the C core (DESIGN D42).
# Run: PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH Rscript --vanilla tools/gen_fixture_q1_links.R
# Out: tests/fixtures/q1/links/ (format D8: manifest.txt + .f8). For each link L in
#      cloglog, sqrt, 1/mu^2 (file stem: cloglog, sqrt, invsq): <L>_mu, <L>_linkfun,
#      <L>_eta, <L>_linkinv, <L>_mu_eta; for each family F in binomial, poisson,
#      inverse.gaussian (stem binomial, poisson, invgauss): <F>_mu, <F>_variance,
#      <F>_y, <F>_dmu, <F>_wt, <F>_dev_resids. Every value comes from calling the
#      closure of a genuine family object (binomial(link = "cloglog")$linkfun, ...).
suppressMessages(library(lme4)); stopifnot(packageVersion("lme4") == "2.1.0")  # oracle pin (AGENTS.md)
stopifnot(getRversion() == "4.5.3")
OUT <- "tests/fixtures/q1/links"
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)
unlink(list.files(OUT, full.names = TRUE))
manifest <- character()
put <- function(name, v) {
    v <- as.double(v)
    f <- file.path(OUT, paste0(name, ".f8"))
    writeBin(v, f, size = 8, endian = "little")
    stopifnot(identical(readBin(f, "double", n = length(v), size = 8, endian = "little"), v))
    manifest <<- c(manifest, paste(name, "f8", length(v)))
}
quiet <- function(expr) suppressWarnings(expr)   # NaNs produced: values are recorded as R gives them

set.seed(20261202)
eps <- .Machine$double.eps
## grids: a regular part, random mantissas, and the edges each closure branches on
unit <- c(0, 1, eps, 1 - eps, seq(0, 1, length.out = 2001), runif(10000), 1e-300, 1 - 1e-12)
pos  <- c(0, eps, 1e-300, 1e300, seq(0, 50, length.out = 2001), runif(5000, 0, 5),
          exp(runif(5000, -30, 30)))
real <- c(0, -0, 700, 700.5, 701, -745, 710, -800, 800, seq(-40, 40, length.out = 4001),
          runif(10000, -5, 5), runif(2000, -800, 800))

## off the domain (PIRLS can go there, e.g. cake_invgauss_halving): R's NaN bits and warnings
## (no NA_real_: PIRLS never makes one, and its payload is not this port's concern)
off <- c(-1, -eps, -1e-300, -2.5, -1e300, -Inf, Inf, NaN)
links <- list(cloglog = list(fam = binomial(link = "cloglog"), mu = c(unit, off, 1 + eps, 2),
                             eta = c(real, off)),
              sqrt    = list(fam = poisson(link = "sqrt"), mu = c(pos, off), eta = c(real, off)),
              invsq   = list(fam = inverse.gaussian(), mu = c(pos, off), eta = c(pos, off)))
stopifnot(links$invsq$fam$link == "1/mu^2")
for (nm in names(links)) {
    L <- links[[nm]]; f <- L$fam
    put(paste0(nm, "_mu"), L$mu);   put(paste0(nm, "_linkfun"), quiet(f$linkfun(L$mu)))
    put(paste0(nm, "_eta"), L$eta); put(paste0(nm, "_linkinv"), quiet(f$linkinv(L$eta)))
    put(paste0(nm, "_mu_eta"), quiet(f$mu.eta(L$eta)))
}

## dev.resids(y, mu, wt): y on the family's support, mu inside it, weights > 0
nn <- 6000
fams <- list(
    binomial = list(fam = binomial(), mu = unit,
                    y = c(0, 1, round(runif(nn - 2) * 20) / 20), dmu = runif(nn, eps, 1 - eps)),
    poisson  = list(fam = poisson(), mu = pos,
                    y = c(0, 1, rpois(nn - 2, 3)), dmu = exp(runif(nn, -10, 5))),
    invgauss = list(fam = inverse.gaussian(), mu = pos,
                    y = exp(runif(nn, -5, 5)), dmu = exp(runif(nn, -5, 5))))
for (nm in names(fams)) {
    F <- fams[[nm]]; f <- F$fam
    wt <- c(1, runif(nn - 1, 0.1, 5))
    put(paste0(nm, "_mu"), c(F$mu, off)); put(paste0(nm, "_variance"), quiet(f$variance(c(F$mu, off))))
    put(paste0(nm, "_y"), F$y); put(paste0(nm, "_dmu"), F$dmu); put(paste0(nm, "_wt"), wt)
    put(paste0(nm, "_dev_resids"), f$dev.resids(F$y, F$dmu, wt))
}
writeLines(c("# Track Q1: R 4.5.3 family closures on grids; lme4 2.1-0 oracle; tools/gen_fixture_q1_links.R",
             manifest), file.path(OUT, "manifest.txt"))
cat("wrote", OUT, ":", length(manifest), "arrays\n")
