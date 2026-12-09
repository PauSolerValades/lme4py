/*
 * lme4_capi.h — C interface to the ported lme4 C++ core. See docs/DESIGN.md D6.
 *
 * It mirrors lme4 2.0-6's own R/C++ boundary (src/external.cpp, CALLDEF table):
 * same objects, same entry points, same argument order, same memory ownership.
 * Only SEXP/XPtr are replaced: SEXP arrays -> the structs below, XPtr -> an
 * opaque handle. Names map 1:1, e.g. R `.Call(merPredDCreate, ...)` ->
 * `lme4_merPredDCreate(...)`.
 *
 * Memory, exactly as in R:
 *   - The CALLER owns every array (numpy buffers in Python, R vectors in R).
 *   - The core keeps VIEWS into them and MUTATES them in place (e.g. LamtUt,
 *     Lambdat values, beta0, u0, delu, mu, wtres). They must stay alive and
 *     must not be reallocated while the handle exists.
 *   - The core owns only its Cholesky factors (L, RX), freed by *_free.
 *   - Dense matrices are COLUMN-MAJOR (numpy: np.asfortranarray).
 *   - Integer arrays are 32-bit `int`; sparse matrices are CSC, 0-based (as R's
 *     dgCMatrix). `Lind` stays 1-based, as in R.
 *
 * Errors: every function returns LME4_OK (0) or a negative status. Where R's
 * C++ would throw (and R would show the message), the message is available from
 * lme4_last_error(). Outputs are unspecified on error.
 *
 * Subset: only the entries the first slice needs (lmer ML deviance + getters).
 * To add more, take the next CALLDEF entry from lme4 2.0-6 external.cpp and keep
 * its name, arguments and order.
 */
#ifndef LME4_CAPI_H
#define LME4_CAPI_H

#ifdef __cplusplus
extern "C" {
#endif

#define LME4_CAPI_VERSION 12  /* 12: family/link callbacks (Track Q1, DESIGN D42, E10 = A):
                                    lme4_glm_Create and lme4_glmFamily_Create take a
                                    `const lme4_family_fns *fns` (NULL = none) after theta;
                                    + types lme4_link_fn, lme4_dist_fn, lme4_family_fns.
                                    A link/family with no C++ class is accepted when its
                                    callbacks are given; the core calls them where R
                                    evaluates the family's closures.
                                 11: + nlmer (Track N1, DESIGN D39): nls_Create (model callback),
                                    nls_Laplace, nls_updateMu, nls_wrss, nlmerLaplace.
                                 10: lme4 2.1-0 (Track M1): + lme4_glm_phi; glmerLaplace/glmerAGQ
                                    + dispProfile, maxPhiIter, qEff (R's CALLDEF 9 / 10 args).
                                 9: + lme4_glm_wrss (Track Y3 review). 8: + glmer C++ core (TRACK_Y1): glm_* and glmFamily_*,
                                    pwrssUpdate, glmerLaplace, glmerAGQ
                                 7: + lme4_last_warning_count, lme4_last_warning;
                                    CHOLMOD errors -> LME4_ERR_RUNTIME (Track V)
                                 6: merge of N and P (both bumped to 5 in parallel)
                                 5P: + NelderMead_* (Track P)
                                 5N: + merPredDcondVar, merPredDL (Track N)
                                 4: + merPredDRX, merPredDunsc (Track H)
                                 3: + setTheta, updateXwts, updateDecomp, lm_updateMu
                                 2: first .Call mirror; 1: withdrawn lme4_fit_lmer_ml() */

enum lme4_status {
    LME4_OK            =  0,
    LME4_ERR_ARGUMENT  = -1,  /* bad sizes/arguments (R: invalid_argument) */
    LME4_ERR_RUNTIME   = -2,  /* numerical/runtime failure (R: runtime_error) */
    LME4_ERR_INTERNAL  = -3   /* anything else; a bug */
};

/* R double vector / integer vector / dense double matrix (column-major). */
typedef struct { double *x; int len; } lme4_dvec;
typedef struct { int    *x; int len; } lme4_ivec;
typedef struct { double *x; int nrow, ncol; } lme4_dmat;

/* R dgCMatrix: CSC, 0-based. Values (and for some matrices the pattern) are
 * owned by the caller; the core may overwrite `values` in place. */
typedef struct {
    double *values;   /* length nnz */
    int    *rowind;   /* length nnz          (dgCMatrix @i) */
    int    *colptr;   /* length ncol + 1     (dgCMatrix @p) */
    int     nrow, ncol, nnz;
} lme4_csc;

typedef struct lme4_merPredD lme4_merPredD;  /* R: merPredD external pointer */
typedef struct lme4_lmerResp lme4_lmerResp;  /* R: lmerResp external pointer */

/* Message of the last failed call in this thread ("" if none). */
const char *lme4_last_error(void);
int lme4_capi_version(void);

/* v7: warnings raised by the last call in this thread (R: Rf_warning), in the
 * order R emits them; reset at the start of each call that returns a status.
 * Only source so far: CHOLMOD's error handler, R's text
 * "CHOLMOD warning '<msg>' at file '<file>', line <n>" (Matrix stubs.c). A CHOLMOD
 * error makes the call fail with LME4_ERR_RUNTIME and lme4_last_error() =
 * "CHOLMOD error '<msg>' at file '<file>', line <n>" (R: Rf_error).
 * lme4_last_warning(i) is valid until the next call; NULL if i is out of range. */
int lme4_last_warning_count(void);
const char *lme4_last_warning(int i);

/* --- merPredD (R: merPredD reference class, AllClass.R) --- */

/* R: merPredDCreate(X, Lambdat, LamtUt, Lind, RZX, Ut, Utr, V, VtV, Vtr, Xwts,
 *                   Zt, beta0, delb, delu, theta, u0)  — same order. */
int lme4_merPredDCreate(lme4_dmat X, lme4_csc Lambdat, lme4_csc LamtUt,
                        lme4_ivec Lind, lme4_dmat RZX, lme4_csc Ut,
                        lme4_dvec Utr, lme4_dmat V, lme4_dmat VtV,
                        lme4_dvec Vtr, lme4_dvec Xwts, lme4_csc Zt,
                        lme4_dvec beta0, lme4_dvec delb, lme4_dvec delu,
                        lme4_dvec theta, lme4_dvec u0,
                        lme4_merPredD **out);
void lme4_merPredD_free(lme4_merPredD *pp);   /* R: XPtr finalizer */

/* Getters (R: merPredDbeta/u/b/linPred(ptr, fac)); `out` sized p / q / q / n. */
int lme4_merPredDbeta   (lme4_merPredD *pp, double fac, double *out);
int lme4_merPredDu      (lme4_merPredD *pp, double fac, double *out);
int lme4_merPredDb      (lme4_merPredD *pp, double fac, double *out);
int lme4_merPredDlinPred(lme4_merPredD *pp, double fac, double *out);
int lme4_merPredDsqrL   (lme4_merPredD *pp, double fac, double *out);
int lme4_merPredDldL2   (lme4_merPredD *pp, double *out);
int lme4_merPredDldRX2  (lme4_merPredD *pp, double *out);
/* v4 (R: merPredDRX(ptr), merPredDunsc(ptr)): p x p, column-major, `out` sized p*p.
 * RX = upper Cholesky factor of the fixed-effects block; unsc = tcrossprod(RX^-1),
 * the unscaled variance-covariance matrix of the fixed effects (vcov.merMod). */
int lme4_merPredDRX     (lme4_merPredD *pp, double *out);
int lme4_merPredDunsc   (lme4_merPredD *pp, double *out);

/* v5 (R: merPredDcondVar(ptr, rho), rho = rePos$new(m), AllClass.R). The
 * environment's fields as arrays, one entry per unique grouping factor i < nf:
 *   nlevs[i], nctot[i]; terms of factor i = terms[terms_p[i] .. terms_p[i+1]-1]
 *   (1-based term numbers, R's rp$terms); offsets[t] (length n_offsets, R's
 *   rp$offsets, start of term t+1 in b). Output: for each i in order, an
 *   nctot[i] x nctot[i] x nlevs[i] array (column-major, R's dim), concatenated;
 *   `out` sized sum(nctot^2 * nlevs). Unscaled (R multiplies by sigma^2).
 *   A factor with several terms throws as R's C++ does ("multiple terms per
 *   factor not yet written"; R uses other code then). */
/* v5 (R: merPredDL(ptr) -> getME(m, "L"), the CHMfactor R copies out of the
 * core with Matrix's CHF2M). Here a read-only VIEW of the core's cholmod_factor,
 * valid until the next call that changes the factor (setTheta/updateDecomp/
 * lmer_Deviance) or frees `pp`: copy what you need, as R does. Field names and
 * sizes are cholmod_factor's (int indices, double values); simplicial fields
 * (p, i, x, nz, next, prev) are NULL for a supernodal factor and vice versa. */
typedef struct {
    int n, minor, ordering, is_ll, is_super, is_monotonic;
    const int *Perm, *ColCount;                    /* n each */
    int nzmax;                                     /* simplicial: length of i, x */
    const int *p, *i, *nz, *next, *prev;           /* n+1, nzmax, n, n+2, n+2 */
    const double *x;                               /* nzmax (simplicial) or xsize */
    int nsuper, ssize, xsize, maxcsize, maxesize;  /* supernodal */
    const int *super, *pi, *px, *s;                /* nsuper+1 (x3), ssize */
} lme4_chmfactor;
int lme4_merPredDL(lme4_merPredD *pp, lme4_chmfactor *out);

int lme4_merPredDcondVar(lme4_merPredD *pp, int nf, const int *nlevs, const int *nctot,
                         const int *terms_p, const int *terms,
                         const int *offsets, int n_offsets, double *out);

/* Methods used by R's merPredD$initializePtr (AllClass.R), same semantics:
 *   R: merPredDsetTheta(ptr, theta)
 *   R: merPredDupdateXwts(ptr, wts)
 *   R: merPredDupdateDecomp(ptr, xPenalty)  — xPenalty NULL as R's NULL, else p x p */
int lme4_merPredDsetTheta    (lme4_merPredD *pp, const double *theta, int n_theta);
int lme4_merPredDupdateXwts  (lme4_merPredD *pp, const double *wts, int n_wts);
int lme4_merPredDupdateDecomp(lme4_merPredD *pp, const double *xPenalty, int nrow, int ncol);

/* --- lmerResp (R: lmerResp reference class) --- */

/* R: lmer_Create(y, weights, offset, mu, sqrtXwt, sqrtrwt, wtres) — same order. */
int lme4_lmer_Create(lme4_dvec y, lme4_dvec weights, lme4_dvec offset,
                     lme4_dvec mu, lme4_dvec sqrtXwt, lme4_dvec sqrtrwt,
                     lme4_dvec wtres, lme4_lmerResp **out);
void lme4_lmerResp_free(lme4_lmerResp *resp);
int lme4_lmer_setREML(lme4_lmerResp *resp, int reml);   /* R: lmer_setREML */
int lme4_lm_wrss(lme4_lmerResp *resp, double *out);     /* R: lm_wrss */
/* R: lm_updateMu(ptr, gamma) (lmerResp$initializePtr); writes the returned wrss. */
int lme4_lm_updateMu(lme4_lmerResp *resp, const double *gamma, int n, double *out);

/* --- the deviance function (R: lmer_Deviance; devfun in R/modular.R) --- */

/* Sets theta, updates both objects, writes the (ML or REML) deviance. */
int lme4_lmer_Deviance(lme4_merPredD *pp, lme4_lmerResp *resp,
                       const double *theta, int n_theta, double *out);

/* --- v5: lme4's Nelder-Mead optimizer (R: NelderMead reference class,
 * AllClass.R; external.cpp NelderMead_*; src/core/optimizer.{h,cpp}) --- */
typedef struct lme4_NelderMead lme4_NelderMead;  /* R: NelderMead external pointer */

/* R: NelderMead_Create(lb, ub, xstep0, x, xtol); all of length n (checked here;
 * R checks in NelderMead$initialize). The core copies them (R: as<MVec> into
 * VectorXd), so the caller's buffers need not outlive the handle. */
int lme4_NelderMead_Create(lme4_dvec lb, lme4_dvec ub, lme4_dvec xstep0, lme4_dvec x,
                           lme4_dvec xtol, lme4_NelderMead **out);
void lme4_NelderMead_free(lme4_NelderMead *nm);  /* R: XPtr finalizer */
/* R: NelderMead_newf(ptr, f): `status` = R's integer result
 * (-4 evals, -3 forced, -2 nofeasible, -1 x0notfeasible, 0 active,
 *   1 minf_max, 2 fcvg, 3 xcvg). May print to stdout (verbose; R: Rcout). */
int lme4_NelderMead_newf(lme4_NelderMead *nm, double f, int *status);
int lme4_NelderMead_setForce_stop(lme4_NelderMead *nm, int stp);
/* NB: as upstream, NelderMead_setFtol_abs sets ftol_REL (external.cpp). */
int lme4_NelderMead_setFtol_abs(lme4_NelderMead *nm, double fta);
int lme4_NelderMead_setFtol_rel(lme4_NelderMead *nm, double ftr);
int lme4_NelderMead_setIprint(lme4_NelderMead *nm, int ip);
int lme4_NelderMead_setMaxeval(lme4_NelderMead *nm, int mm);
int lme4_NelderMead_setMinf_max(lme4_NelderMead *nm, double mm);
int lme4_NelderMead_value(lme4_NelderMead *nm, double *out);
int lme4_NelderMead_xeval(lme4_NelderMead *nm, double *out);   /* `out` sized n */
int lme4_NelderMead_xpos(lme4_NelderMead *nm, double *out);    /* `out` sized n */

/* --- v8 (TRACK_Y1): glmer C++ core (R: glmResp/glmFamily classes and the
 * glm_* and glmFamily_*, glmerLaplace/glmerAGQ entries of external.cpp's CALLDEF).
 * Family and link are the R names as C strings; only the C++-implemented ones
 * are accepted (binomial, Gamma, gaussian, inverse.gaussian, poisson; cauchit,
 * cloglog, identity, inverse, log, logit, probit). theta is used only by the
 * negative-binomial family (R: fam$.Theta). An unsupported family/link makes
 * *_Create fail with "family/link ... not supported". Dense arrays column-major. --- */

/* v12 (Track Q1, DESIGN D42): R's family closures as callbacks. lme4's C++ calls
 * the family list's R closures (linkfun, linkinv, mu.eta, variance, dev.resids)
 * for every operation its C++ classes lack (glmFamily.cpp: base glmLink/glmDist;
 * e.g. links sqrt and 1/mu^2, cloglog's linkfun); so does this core, through
 * these. Contract as lme4_nlmod_fn: write n values to `out`, return 0; nonzero
 * fails the running call with LME4_ERR_RUNTIME; never unwind (no longjmp, no C++
 * exception); keep error details in `env`. NULL members = no closure (the
 * operation then fails with "... not supported" if the core needs it). There is
 * no aic/dispersion callback: the families with no C++ class stay unusable for
 * Laplace (glmer accepts only C++ families). The struct is read at *_Create and
 * copied; `env` and the functions must outlive the handle. */
typedef int (*lme4_link_fn)(void *env, const double *x, int n, double *out);  /* also variance */
typedef int (*lme4_dist_fn)(void *env, const double *y, const double *mu,
                            const double *wt, int n, double *out);           /* dev.resids */
typedef struct lme4_family_fns {
    lme4_link_fn linkfun, linkinv, mu_eta, variance;
    lme4_dist_fn dev_resids;
    void *env;
} lme4_family_fns;

/* R: glmResp external pointer. */
typedef struct lme4_glmResp lme4_glmResp;
/* R: glmFamily external pointer. */
typedef struct lme4_glmFamily lme4_glmFamily;

/* R: glm_Create(fam, y, weights, offset, mu, sqrtXwt, sqrtrwt, wtres, eta, n);
 * fam -> (family, link, theta, fns) (v12: fns may be NULL). `out` sized n. */
int lme4_glm_Create(const char *family, const char *link, double theta,
                    const lme4_family_fns *fns,
                    lme4_dvec y, lme4_dvec weights, lme4_dvec offset,
                    lme4_dvec mu, lme4_dvec sqrtXwt, lme4_dvec sqrtrwt,
                    lme4_dvec wtres, lme4_dvec eta, lme4_dvec n,
                    lme4_glmResp **out);
void lme4_glmResp_free(lme4_glmResp *resp);   /* R: XPtr finalizer */

/* Methods (R: glm_aic, glm_setN, glm_devResid, glm_family, glm_link,
 * glm_muEta, glm_resDev, glm_setTheta, glm_sqrtWrkWt, glm_theta,
 * glm_updateWts, glm_variance, glm_wrkResids, glm_wrkResp, glm_wtWrkResp,
 * glm_Laplace, glm_updateMu). Array outputs are sized n. */
int lme4_glm_aic(lme4_glmResp *resp, double *out);
int lme4_glm_setN(lme4_glmResp *resp, const double *n, int n_len);
int lme4_glm_devResid(lme4_glmResp *resp, double *out);
const char *lme4_glm_family(lme4_glmResp *resp);
const char *lme4_glm_link(lme4_glmResp *resp);
int lme4_glm_muEta(lme4_glmResp *resp, double *out);
int lme4_glm_resDev(lme4_glmResp *resp, double *out);
/* R: glmResp$wrss() = .Call(lm_wrss, ptr()) on the glm pointer: the core's stored d_wrss. */
int lme4_glm_wrss(lme4_glmResp *resp, double *out);
int lme4_glm_setTheta(lme4_glmResp *resp, double ntheta);
int lme4_glm_sqrtWrkWt(lme4_glmResp *resp, double *out);
int lme4_glm_theta(lme4_glmResp *resp, double *out);
int lme4_glm_updateWts(lme4_glmResp *resp, double *out);
int lme4_glm_variance(lme4_glmResp *resp, double *out);
int lme4_glm_wrkResids(lme4_glmResp *resp, double *out);
int lme4_glm_wrkResp(lme4_glmResp *resp, double *out);
int lme4_glm_wtWrkResp(lme4_glmResp *resp, double *out);
int lme4_glm_Laplace(lme4_glmResp *resp, double ldL2, double ldRX2, double sqrL, double *out);
int lme4_glm_updateMu(lme4_glmResp *resp, const double *gamma, int n, double *out);
int lme4_glm_setOffset(lme4_glmResp *resp, const double *offset, int n);
int lme4_glm_mu(lme4_glmResp *resp, double *out);
int lme4_glm_eta(lme4_glmResp *resp, double *out);
/* v10, R: glm_phi (2.1-0): the profiled dispersion (1 unless profiled). */
int lme4_glm_phi(lme4_glmResp *resp, double *out);

/* R: glmFamily_Create(fam) + its methods (v12: + fns, may be NULL). */
int lme4_glmFamily_Create(const char *family, const char *link, double theta,
                          const lme4_family_fns *fns, lme4_glmFamily **out);
void lme4_glmFamily_free(lme4_glmFamily *fam);
int lme4_glmFamily_link(lme4_glmFamily *fam, const double *mu, int n, double *out);
int lme4_glmFamily_linkInv(lme4_glmFamily *fam, const double *eta, int n, double *out);
int lme4_glmFamily_devResid(lme4_glmFamily *fam, const double *y, const double *mu,
                            const double *wt, int n, double *out);
int lme4_glmFamily_aic(lme4_glmFamily *fam, const double *y, const double *n,
                       const double *mu, const double *wt, int n_len,
                       double dev, double *out);
int lme4_glmFamily_muEta(lme4_glmFamily *fam, const double *eta, int n, double *out);
int lme4_glmFamily_setTheta(lme4_glmFamily *fam, double ntheta);
int lme4_glmFamily_theta(lme4_glmFamily *fam, double *out);
int lme4_glmFamily_variance(lme4_glmFamily *fam, const double *mu, int n, double *out);

/* external.cpp's static PIRLS loop and the two glmer deviance evaluations.
 * pwrssUpdate mutates `pp`/`rp` in place (R: same); no return value in R, here
 * a status. glmerAGQ's `fac` is 1-based (R's mapped grouping factor). */
int lme4_pwrssUpdate(lme4_merPredD *pp, lme4_glmResp *rp, int uOnly,
                     double tol, int maxit, int verbose);
/* v10 (lme4 2.1-0): dispProfile (R: glmerControl(disp_method) == "moment"), maxPhiIter,
 * qEff (NaN = no degrees-of-freedom correction, R's NA). A failed phi loop gives 1e10. */
int lme4_glmerLaplace(lme4_merPredD *pp, lme4_glmResp *rp, int nAGQ,
                      double tol, int maxit, int verbose,
                      int dispProfile, int maxPhiIter, double qEff, double *out);
int lme4_glmerAGQ(lme4_merPredD *pp, lme4_glmResp *rp, double tol, int maxit,
                  lme4_dmat GQmat, lme4_ivec fac, double verbose,
                  int dispProfile, int maxPhiIter, double qEff, double *out);

/* --- v11 (Track N1, DESIGN D39): nlmer (R: nlsResp class; external.cpp nls_Create,
 * nls_Laplace, nls_updateMu, nlmerLaplace). Where R evaluates the model call in its
 * environment (after copying block p of the linear predictor into the variable
 * pnames[p]), the core calls `model(env, lp, n, npar, mu, gradient)`: lp holds
 * n * npar values (block p = parameter p, R's pnames order); the callback writes the
 * model value (n) to `mu` and its gradient (n x npar, column-major = R's "gradient"
 * attribute) to `gradient`, and returns 0. A nonzero return fails the running call
 * with LME4_ERR_RUNTIME (R: the evaluation's error stops nlmer); keep your own error
 * details in `env`. The callback must not unwind through the core (no longjmp, no
 * C++ exception). --- */
typedef int (*lme4_nlmod_fn)(void *env, const double *lp, int n, int npar,
                             double *mu, double *gradient);
typedef struct lme4_nlsResp lme4_nlsResp;   /* R: nlsResp external pointer */

/* R: nls_Create(y, weights, offset, mu, sqrtXwt, sqrtrwt, wtres, gamma, mod, env, pnms):
 * mod/env -> model/env, pnms -> npar = length(pnms). Sizes: y, weights, mu, sqrtrwt,
 * wtres n; offset, gamma, sqrtXwt n * npar. Buffers mapped and mutated as for lmer. */
int lme4_nls_Create(lme4_dvec y, lme4_dvec weights, lme4_dvec offset, lme4_dvec mu,
                    lme4_dvec sqrtXwt, lme4_dvec sqrtrwt, lme4_dvec wtres, lme4_dvec gamma,
                    lme4_nlmod_fn model, void *env, int npar, lme4_nlsResp **out);
void lme4_nlsResp_free(lme4_nlsResp *resp);
int lme4_nls_Laplace(lme4_nlsResp *resp, double ldL2, double ldRX2, double sqrL, double *out);
/* R: nls_updateMu(ptr, gamma), gamma of length n * npar; writes the returned wrss. */
int lme4_nls_updateMu(lme4_nlsResp *resp, const double *gamma, int n, double *out);
/* R: resp$wrss() = .Call(lm_wrss, ptr()) on the nls pointer (as lme4_glm_wrss). */
int lme4_nls_wrss(lme4_nlsResp *resp, double *out);
/* R: nlmerLaplace(pp, rp, theta, u0, beta0, verbose, uOnly, tol, maxit): setTheta,
 * setU0, setBeta0, prssUpdate (PRSS iterations, step halving), Laplace. */
int lme4_nlmerLaplace(lme4_merPredD *pp, lme4_nlsResp *rp,
                      const double *theta, int n_theta, const double *u0, int n_u0,
                      const double *beta0, int n_beta0, int verbose, int uOnly,
                      double tol, int maxit, double *out);

#ifdef __cplusplus
}
#endif

#endif /* LME4_CAPI_H */
