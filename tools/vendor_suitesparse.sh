#!/usr/bin/env bash
# Vendor the exact SuiteSparse subset that R's Matrix 1.7-5 bundles, so our
# build matches R's numbers. Source: CRAN Matrix_1.7-5.tar.gz.
#
# Pinned: SuiteSparse 7.6.0, CHOLMOD 5.2.0.
#
# Vendored into vendor/suitesparse/. We copy only the modules lme4 needs:
#   CHOLMOD (sparse Cholesky), and its ordering/config deps:
#   AMD, COLAMD, CAMD, CCOLAMD, SuiteSparse_config, and CHOLMOD's METIS.
# CXSparse is NOT copied (lme4 does not use it).
#
# LICENSE: per-file SPDX ids: GPL-2.0+ (CHOLMOD MatrixOps/Modify/Supernodal),
# LGPL-2.1+ (Check/Cholesky/Partition/Utility), Apache-2.0 (CHOLMOD headers,
# METIS), BSD-3-clause (AMD/CAMD/COLAMD/CCOLAMD/config). Compatible with our
# GPL-2.0-or-later (Apache-2.0 needs the 'or later', i.e. GPL-3).
# Vendor licenses are copied alongside in vendor/suitesparse/LICENSES/.
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"
WORK="${TMPDIR:-/tmp}/lme4python-vendor"
MATRIX_VER="1.7-5"
URL="https://cran.r-project.org/src/contrib/Archive/Matrix/Matrix_${MATRIX_VER}.tar.gz"

mkdir -p "$WORK"
if [ ! -f "$WORK/Matrix.tar.gz" ]; then
  echo "downloading Matrix_${MATRIX_VER}.tar.gz ..."
  curl -fsSL -o "$WORK/Matrix.tar.gz" "$URL"
fi
rm -rf "$WORK/Matrix"
mkdir -p "$WORK/Matrix"
tar xzf "$WORK/Matrix.tar.gz" -C "$WORK/Matrix" --strip-components=1

SRC="$WORK/Matrix/src/SuiteSparse"
DEST="$ROOT/vendor/suitesparse"
rm -rf "$DEST"
mkdir -p "$DEST"

for mod in CHOLMOD AMD COLAMD CAMD CCOLAMD SuiteSparse_config; do
  echo "vendoring $mod"
  cp -r "$SRC/$mod" "$DEST/$mod"
done

# Copy licenses for compliance (vendoring inherits them). In the CRAN source
# tarball they live in inst/doc/SuiteSparse/ (src/ has no Doc/ dirs).
LIC_SRC="$WORK/Matrix/inst/doc/SuiteSparse"
[ -d "$LIC_SRC" ] || { echo "ERROR: licenses not found at $LIC_SRC" >&2; exit 1; }
mkdir -p "$DEST/LICENSES"
cp -r "$LIC_SRC"/. "$DEST/LICENSES"/

# Clean any prebuilt objects that came with the tarball.
find "$DEST" -name "*.o" -delete
find "$DEST" -name "*.a" -delete

cat > "$DEST/VENDORED.md" <<EOF
# Vendored SuiteSparse

- Source: CRAN \`Matrix_${MATRIX_VER}.tar.gz\` (\`src/SuiteSparse/\`)
- SuiteSparse version: 7.6.0
- CHOLMOD version: 5.2.0
- Modules: CHOLMOD, AMD, COLAMD, CAMD, CCOLAMD, SuiteSparse_config
- Not vendored: CXSparse (unused by lme4)
- Licenses copied to LICENSES/. Vendoring means we inherit them.

Reproduce with: \`tools/vendor_suitesparse.sh\`
EOF

echo "done. vendored to $DEST"
du -sh "$DEST"