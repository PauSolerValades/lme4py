# Vendored Eigen

- Source: CRAN `RcppEigen_0.3.4.0.2.tar.gz`, `inst/include/Eigen`
- Eigen 3.4.0 (EIGEN_WORLD/MAJOR/MINOR_VERSION 3/4/0), license MPL-2.0
  (GPL-compatible); RcppEigen's notices in LICENSES/.
- RcppEigen's changes vs upstream Eigen 3.4.0 (5 files, none numerical):
  - `Eigen/CholmodSupport`: `#include <cholmod.h>` removed. Include
    "cholmod.h" (inside extern "C") before `<Eigen/CholmodSupport>`.
  - `src/CholmodSupport/CholmodSupport.h`: calls go through
    `R_MATRIX_CHOLMOD(name)`, which defaults to `cholmod_##name` when R's
    Matrix headers are absent (our case).
  - `src/Core/util/{Disable,Reenable}StupidWarnings.h`: pragmas commented out.
  - `src/misc/blas.h`: R-version guard; only used with EIGEN_USE_BLAS (unset).
- lme4 compiles Eigen code with `-DNDEBUG -DEIGEN_DONT_VECTORIZE`; use the same
  flags (vectorization changes floating-point summation order).

Reproduce with: `tools/vendor_eigen.sh`
