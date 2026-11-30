#!/usr/bin/env bash
# Run every R fixture generator (tools/gen_*.R) from the current directory (a repo root),
# in parallel, one log per generator. Development-time only (needs R).
# Usage: [R_LIBS=<lib with another lme4>] tools/regen_fixtures.sh [gen_xxx.R ...]
# Prints "<status> <seconds>s <generator>" per generator; logs in $LOGDIR (default: mktemp -d).
# OPENBLAS_NUM_THREADS=1 for every generator (gen_fixture_large/leftovers require it, helpers
# sets it itself; the others run small dense problems where OpenBLAS uses one thread anyway).
set -uo pipefail
export PATH=/home/psoler/.local/miniconda3/lib/R/bin:$PATH OPENBLAS_NUM_THREADS=1
LOGDIR=${LOGDIR:-$(mktemp -d)}
TOOLS=$(cd "$(dirname "$0")" && pwd)
if [ $# -eq 0 ]; then set -- $(cd "$TOOLS" && ls gen_*.R); fi
echo "logs: $LOGDIR  R_LIBS=${R_LIBS:-}  lme4 $(Rscript --vanilla -e 'cat(format(packageVersion("lme4")))')"
run() {
  local g=$1 t0=$SECONDS
  timeout 7200 Rscript --vanilla "$TOOLS/$g" > "$LOGDIR/$g.log" 2>&1
  echo "$? $((SECONDS - t0))s $g"
}
export -f run; export TOOLS LOGDIR
printf '%s\n' "$@" | xargs -P 16 -I{} bash -c 'run {}' | sort -k3
