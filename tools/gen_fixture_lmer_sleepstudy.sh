#!/usr/bin/env bash
# Regenerate R fixtures for lme4python. Development-time only; the shipped
# package must not depend on R.
#
# Requires R + lme4. On this machine Rscript is in the conda R bin dir.
set -euo pipefail

export PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH
cd "$(dirname "$0")/.."

Rscript --vanilla -e '
suppressMessages(library(lme4))
m <- lmer(Reaction ~ Days + (Days|Subject), sleepstudy, REML = FALSE)
cat(sprintf("%.15g\n", c(fixef(m), sigma(m), as.numeric(logLik(m)), getME(m, "theta"))))
'