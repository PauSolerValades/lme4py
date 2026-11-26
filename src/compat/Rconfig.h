/*
 * Rconfig.h — minimal standalone shim.
 *
 * Vendored SuiteSparse's SuiteSparse_config.h includes <Rconfig.h> only to get
 * FC_LEN_T for declaring BLAS prototypes (under SUITESPARSE_BLAS_DEFINITIONS).
 * We do not use R at runtime, so instead of R's full Rconfig.h we provide the
 * single definition it needs. lme4 uses only the simplicial CHOLMOD path, which
 * does not call BLAS, so no BLAS symbols are referenced at link time.
 *
 * If the supernodal path is ever needed, this shim must be revisited (real BLAS
 * prototypes + a BLAS library).
 */
#ifndef LME4_RCONFIG_SHIM_H
#define LME4_RCONFIG_SHIM_H

#ifndef DONT_USE_FC_LEN_T
#define FC_LEN_T size_t
#endif

#endif /* LME4_RCONFIG_SHIM_H */