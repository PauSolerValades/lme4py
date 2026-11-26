#!/usr/bin/env bash
# Print the R oracle values for tests/fixtures/lmer_sleepstudy_ml.yaml
# (fixef, sigma, logLik, theta). It prints; paste changes into the YAML by hand.
# Development-time only; the shipped package must not depend on R.
#
# Requires R + lme4. On this machine Rscript is in the conda R bin dir.
set -euo pipefail

export PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH
cd "$(dirname "$0")/.."

Rscript --vanilla -e '
suppressMessages(library(lme4))
m <- lmer(Reaction ~ Days + (Days|Subject), sleepstudy, REML = FALSE)
cat(sprintf("%.17g\n", c(fixef(m), sigma(m), as.numeric(logLik(m)), getME(m, "theta"))))
'