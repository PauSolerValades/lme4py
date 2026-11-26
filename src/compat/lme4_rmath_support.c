/*
 * lme4_rmath_support.c — standalone reimplementations of the R-Matrix helpers
 * that lme4's C++ core depends on.
 *
 * Adapted from R's Matrix package (GPL >= 2, same as this project), with the
 * R API removed. Origin references are given for each so a later agent can
 * compare.
 *
 * Currently provides:
 *   M_cholmod_factor_ldetA(L)  -- log(det(A)) from a CHOLMOD factor L,
 *                                 where L is the factor of A (A = L L').
 *   M_cholmod_factor_ldetL2(L) -- alias used by lme4 (R's remap.h maps
 *                                 M_chm_factor_ldetL2 -> M_cholmod_factor_ldetA).
 *
 * Origin: Matrix/src/cholmod-common.c, function cholmod_factor_ldetA().
 */
#include "cholmod.h"
#include "lme4_rmath_support.h"

#include <math.h>

double M_cholmod_factor_ldetA(cholmod_factor *L)
{
    int i, j, p;
    double ans = 0;

    if (L->is_super) {
        int *lpi = (int *) L->pi;
        int *lsup = (int *) L->super;
        for (i = 0; i < L->nsuper; i++) {
            int nrp1 = 1 + lpi[i + 1] - lpi[i];
            int nc = lsup[i + 1] - lsup[i];
            double *x = (double *) L->x + ((int *) L->px)[i];
            long jn;
            int jj;
            for (jn = 0, jj = 0; jj < nc; jj++, jn += nrp1)
                ans += 2.0 * log(fabs(x[jn]));
        }
    } else {
        int *li = (int *) L->i;
        int *lp = (int *) L->p;
        double *lx = (double *) L->x;
        for (j = 0; j < L->n; j++) {
            /* bound checked before reading li[p] (R's original reads first) */
            for (p = lp[j]; p < lp[j + 1] && li[p] != j; p++)
                ;
            if (p == lp[j + 1]) {
                /* structural zero on the diagonal: singular factor.
                 * R calls error(); we return NaN so the caller can flag it
                 * (see lme4_status LME4_ERR_NOT_SPD). */
                return nan("");
            }
            ans += log(lx[p] * ((L->is_ll) ? lx[p] : 1.0));
        }
    }
    return ans;
}

double M_cholmod_factor_ldetL2(cholmod_factor *L)
{
    return M_cholmod_factor_ldetA(L);
}