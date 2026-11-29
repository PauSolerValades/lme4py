# Nmath subset vs R (Track Y1 follow-up): one line per value:
#   fn a b c i1 i2 value      (args and value with %.17g: exact double round-trip)
out <- "tests/fixtures/nmath"; dir.create(out, recursive = TRUE, showWarnings = FALSE)
lines <- character()
add <- function(fn, a, b, c, i1, i2, v) {
  lines <<- c(lines, sprintf("%s %.17g %.17g %.17g %d %d %.17g", fn, a, b, c, i1, i2, v))
}
set.seed(11)
grid <- c(seq(-40, 40, by = 0.25), -1e3, -1e-8, -0.5, 0, 1e-8, 1e3, NA, Inf, -Inf, rnorm(400, 0, 8))
for (lt in c(0L, 1L)) for (lp in c(0L, 1L))
  for (x in grid) add("plogis", x, 0, 1, lt, lp, plogis(x, 0, 1, lt, lp))
for (x in grid) add("pnorm", x, 0, 1, 1L, 0L, pnorm(x))
for (x in grid) add("dnorm", x, 0, 1, 0L, 0L, dnorm(x))
for (x in 0:80) add("dpois", x, 3.7, 0, 0L, 0L, dpois(x, 3.7))
for (x in c(0, 1, 5, 20, 50)) add("dpois", x, 50, 0, 0L, 0L, dpois(x, 50))
for (x in 0:20) add("dbinom", x, 20, 0.35, 0L, 0L, dbinom(x, 20, 0.35))
for (x in c(0.1, 0.5, 1, 2, 10, 100)) add("dgamma", x, 2.5, 1.3, 0L, 0L, dgamma(x, 2.5, scale = 1.3))
writeLines(lines, file.path(out, "nmath.txt"))
cat("wrote", length(lines), "values\n")
