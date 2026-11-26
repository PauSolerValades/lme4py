/*
 * lme4_capi.h — frozen flat-C ABI between the C++ numerics core and Python.
 *
 * Design rules (see docs/DESIGN.md D4, docs/TRANSLATION_R_TO_PYTHON.md):
 *   - No SEXP, no Rcpp, no C++ types at this boundary. Plain C only.
 *   - All dense arrays are COLUMN-MAJOR (Fortran order), double precision.
 *     This matches R. Callers must pass numpy arrays with order='F'.
 *   - Caller owns all input memory; the callee does not mutate inputs.
 *   - Caller allocates the output arrays; the callee fills them.
 *   - Status is a return code; failures are reported, never swallowed.
 *
 * Thread/time ownership: the callee owns its own working memory and frees it
 * before returning. Nothing is retained between calls (no hidden state).
 *
 * Versioning: bump LME4_CAPI_VERSION on any signature change.
 */
#ifndef LME4_CAPI_H
#define LME4_CAPI_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LME4_CAPI_VERSION 1

/* Status codes. Negative = error, non-negative = success. */
enum lme4_status {
    LME4_OK               =  0,
    LME4_ERR_DIMENSION    = -1,  /* mismatched array sizes */
    LME4_ERR_NONFINITE    = -2,  /* NaN/Inf in input */
    LME4_ERR_NOT_SPD      = -3,  /* Cholesky failed; try isSingular handling */
    LME4_ERR_NO_CONVERGE  = -4,  /* optimiser hit max iterations */
    LME4_ERR_INTERNAL     = -5   /* bug; abort loudly */
};

/*
 * Sparse matrix in compressed-sparse-column (CSC), 0-based indices.
 * For the sleepstudy slice, Zt is supplied as CSC and Lambdat is built by the
 * core from theta + Lind (see below), so Lambdat itself is NOT passed in.
 *
 *   values:  length nnz
 *   rowind:  length nnz   (0-based row index of each value)
 *   colptr:  length ncol+1 (0-based start of each column; colptr[ncol]==nnz)
 */
typedef struct {
    const double *values;
    const int    *rowind;
    const int    *colptr;
    int           nrow;
    int           ncol;
    int           nnz;
} lme4_csc;

/*
 * Inputs for a Gaussian lmer fit (currently: ML only, REML flag accepted but
 * the ML path is the verified one for the first slice).
 *
 * Shapes (all column-major):
 *   X      : n x p          fixed-effects design matrix
 *   Zt     : q x n  (CSC)   transposed random-effects design; q = total RE cols
 *   y      : n              response
 *   weights: n              prior weights (pass all ones if unweighted)
 *   offset : n              offset (pass all zeros if none)
 *   Lambdat_template : q x q (CSC) block-diagonal pattern of Lambda'
 *                      (structure only; values are overwritten from theta)
 *   Lind   : nnz(Lambdat)   1-based index into theta for each nonzero of Lambdat
 *                           (matches R's Lind convention; 1-based by design)
 *   theta0 : n_theta        starting values for the variance parameters
 */
typedef struct {
    const double *X;      int n, p;
    const lme4_csc *Zt;
    const double *y;
    const double *weights;
    const double *offset;
    const lme4_csc *Lambdat_template;
    const int    *Lind;   int lind_len;   /* 1-based, per R convention */
    const double *theta0; int n_theta;
    int           reml;   /* 0 = ML (verified), 1 = REML (not yet verified) */
    int           maxit;  /* optimiser iteration cap */
} lme4_input;

/*
 * Results. Caller allocates each array to the documented length.
 * fixef  : p
 * theta  : n_theta
 * ranef  : q                 (conditional modes, beta=1 scale as in lme4 u(f))
 * status : one of lme4_status
 */
typedef struct {
    double *fixef;
    double *theta;
    double *ranef;
    double  sigma;
    double  logLik;
    int     status;
} lme4_result;

/*
 * Fit a Gaussian linear mixed model by maximum likelihood.
 *
 * Returns LME4_OK (0) on success, otherwise a negative lme4_status. On any
 * non-zero return the contents of *out are unspecified and must not be used.
 */
int lme4_fit_lmer_ml(const lme4_input *in, lme4_result *out);

/*
 * Returns the CAPI version this library was built with.
 */
int lme4_capi_version(void);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* LME4_CAPI_H */