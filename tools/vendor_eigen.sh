#!/usr/bin/env bash
# Vendor Eigen exactly as R's lme4 2.0-6 was compiled with: the copy shipped in
# CRAN RcppEigen 0.3.4.0.2 (the conda r-lme4 2.0-6 build used
# r-rcppeigen 0.3.4.0.2; see docs/DESIGN.md D4). That copy is Eigen 3.4.0 with
# 5 files patched by RcppEigen (documented in vendor/eigen/VENDORED.md).
#
# Only Eigen/ is copied. RcppEigen's own headers (RcppEigen.h,
# RcppEigenCholmod.h, RcppEigenStubs.cpp) are R glue and are NOT vendored.
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"
WORK="${TMPDIR:-/tmp}/lme4python-vendor"
VER="0.3.4.0.2"
TARBALL="RcppEigen_${VER}.tar.gz"

mkdir -p "$WORK"
if [ ! -f "$WORK/$TARBALL" ]; then
  echo "downloading $TARBALL ..."
  curl -fsSL -o "$WORK/$TARBALL" "https://cran.r-project.org/src/contrib/$TARBALL" ||
    curl -fsSL -o "$WORK/$TARBALL" "https://cran.r-project.org/src/contrib/Archive/RcppEigen/$TARBALL"
fi
rm -rf "$WORK/RcppEigen"
tar xzf "$WORK/$TARBALL" -C "$WORK"
grep -q "^Version: $VER$" "$WORK/RcppEigen/DESCRIPTION" || { echo "ERROR: not RcppEigen $VER" >&2; exit 1; }

DEST="$ROOT/vendor/eigen"
rm -rf "$DEST"
mkdir -p "$DEST/LICENSES"
cp -r "$WORK/RcppEigen/inst/include/Eigen" "$DEST/Eigen"
cp "$WORK/RcppEigen/inst/COPYRIGHTS" "$WORK/RcppEigen/LICENSE" "$DEST/LICENSES/"

cat > "$DEST/VENDORED.md" <<EOF
# Vendored Eigen

- Source: CRAN \`$TARBALL\`, \`inst/include/Eigen\`
- Eigen 3.4.0 (EIGEN_WORLD/MAJOR/MINOR_VERSION 3/4/0), license MPL-2.0
  (GPL-compatible); RcppEigen's notices in LICENSES/.
- RcppEigen's changes vs upstream Eigen 3.4.0 (5 files, none numerical):
  - \`Eigen/CholmodSupport\`: \`#include <cholmod.h>\` removed. Include
    "cholmod.h" (inside extern "C") before \`<Eigen/CholmodSupport>\`.
  - \`src/CholmodSupport/CholmodSupport.h\`: calls go through
    \`R_MATRIX_CHOLMOD(name)\`, which defaults to \`cholmod_##name\` when R's
    Matrix headers are absent (our case).
  - \`src/Core/util/{Disable,Reenable}StupidWarnings.h\`: pragmas commented out.
  - \`src/misc/blas.h\`: R-version guard; only used with EIGEN_USE_BLAS (unset).
- lme4 compiles Eigen code with \`-DNDEBUG -DEIGEN_DONT_VECTORIZE\`; use the same
  flags (vectorization changes floating-point summation order).

Reproduce with: \`tools/vendor_eigen.sh\`
EOF
echo "done. vendored to $DEST"
du -sh "$DEST"
