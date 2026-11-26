# Vendored SuiteSparse

- Source: CRAN `Matrix_1.7-5.tar.gz` (`src/SuiteSparse/`)
- SuiteSparse version: 7.6.0
- CHOLMOD version: 5.2.0
- Modules: CHOLMOD, AMD, COLAMD, CAMD, CCOLAMD, SuiteSparse_config
- Not vendored: CXSparse (unused by lme4)
- Licenses copied to LICENSES/. Vendoring means we inherit them.

Reproduce with: `tools/vendor_suitesparse.sh`
