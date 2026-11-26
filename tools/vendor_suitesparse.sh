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
# LICENSE: SuiteSparse modules carry their own licenses (GPL/LGPL/BSD mix).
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

# Copy per-module licenses for compliance (vendoring inherits them).
# CRAN's src/ strips Doc/; the installed Matrix keeps them under
# <Matrix>/doc/SuiteSparse/. Prefer the installed copy, fall back to source.
mkdir -p "$DEST/LICENSES"
LIC_SRC=""
for cand in \
  "$WORK/Matrix/doc/SuiteSparse" \
  "${R_LIBRARY_DIR:-/home/psoler/.local/miniconda3/lib/R/library}/Matrix/doc/SuiteSparse"; do
  [ -d "$cand" ] && { LIC_SRC="$cand"; break; }
done
if [ -n "$LIC_SRC" ]; then
  cp -r "$LIC_SRC"/. "$DEST/LICENSES"/
else
  echo "WARN: no SuiteSparse licenses found; add them manually under" >&2
  echo "      $DEST/LICENSES (vendoring inherits these licenses)" >&2
fi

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