/*
 * Acceptance test for the vendored CHOLMOD, using lme4's call sequence:
 *   final_ll=1 -> analyze -> factorize_p(beta=1) -> solve -> ldetA.
 *
 * cholmod_factorize_p(A, beta, ...) factors:
 *   - beta*I + A      if A is symmetric (stype != 0)
 *   - beta*I + A*A'   if A is unsymmetric (stype == 0)  <-- lme4's mode:
 *     lme4 passes LamtUt (q x n, rectangular) and gets chol(LamtUt LamtUt' + I).
 * M_cholmod_factor_ldetA returns log(det(M)) (= "ldetL2" = log(det(L)^2)).
 *
 * Expected values are exact fractions worked out by hand (shown per case).
 */
#include <stdio.h>
#include <math.h>
#include "cholmod.h"
#include "lme4_rmath_support.h"

static int check(const char *what, double got, double want) {
    int ok = fabs(got - want) <= 1e-12 * fmax(1.0, fabs(want));
    printf("  %-8s got %.15g want %.15g %s\n", what, got, want, ok ? "ok" : "FAIL");
    return ok;
}

/* Factor beta=1 version of A (CSC), solve M x = b, compare x and log(det M). */
static int run_case(const char *name, int nrow, int ncol, int stype,
                    const int *colptr, const int *rowind, const double *vals,
                    const double *b, const double *x_want, double ldet_want,
                    cholmod_common *c) {
    printf("%s\n", name);
    int nnz = colptr[ncol];
    cholmod_sparse *A = cholmod_allocate_sparse(nrow, ncol, nnz, 1, 1, stype,
                                                CHOLMOD_REAL, c);
    for (int j = 0; j <= ncol; j++) ((int *) A->p)[j] = colptr[j];
    for (int k = 0; k < nnz; k++) {
        ((int *) A->i)[k] = rowind[k];
        ((double *) A->x)[k] = vals[k];
    }

    cholmod_factor *L = cholmod_analyze(A, c);
    double beta[2] = {1.0, 0.0};
    if (!L || !cholmod_factorize_p(A, beta, NULL, 0, L, c)) {
        printf("  FAIL: analyze/factorize\n");
        return 0;
    }
    int ok = 1;
    if (!L->is_ll || L->is_super) {
        printf("  FAIL: expected simplicial LL' (is_ll=%d is_super=%d)\n",
               (int) L->is_ll, (int) L->is_super);
        ok = 0;
    }

    int m = nrow; /* M is nrow x nrow in both modes */
    cholmod_dense *bd = cholmod_allocate_dense(m, 1, m, CHOLMOD_REAL, c);
    for (int i = 0; i < m; i++) ((double *) bd->x)[i] = b[i];
    cholmod_dense *x = cholmod_solve(CHOLMOD_A, L, bd, c);
    char label[16];
    for (int i = 0; i < m; i++) {
        snprintf(label, sizeof label, "x[%d]", i);
        ok &= check(label, ((double *) x->x)[i], x_want[i]);
    }
    ok &= check("ldetA", M_cholmod_factor_ldetA(L), ldet_want);

    cholmod_free_dense(&x, c);
    cholmod_free_dense(&bd, c);
    cholmod_free_factor(&L, c);
    cholmod_free_sparse(&A, c);
    return ok;
}

int main(void) {
    cholmod_common c;
    cholmod_start(&c);
    c.final_ll = 1; /* lme4: d_L.cholmod().final_ll = 1 */
    int ok = 1;

    /* Case 1: symmetric A = [2 -1 0; -1 2 -1; 0 -1 2], lower triangle stored.
     * M = A + I = [3 -1 0; -1 3 -1; 0 -1 3], det(M) = 21.
     * M x = [1,2,3]  =>  x = [17, 30, 31] / 21. */
    {
        int cp[] = {0, 2, 4, 5};
        int ri[] = {0, 1, 1, 2, 2};
        double v[] = {2, -1, 2, -1, 2};
        double b[] = {1, 2, 3};
        double xw[] = {17.0 / 21, 30.0 / 21, 31.0 / 21};
        ok &= run_case("case 1: symmetric, beta*I + A", 3, 3, -1,
                       cp, ri, v, b, xw, log(21.0), &c);
    }

    /* Case 2 (lme4 mode): rectangular A = [1 2 0; 0 1 3] (2x3), unsymmetric.
     * A A' = [5 2; 2 10],  M = A A' + I = [6 2; 2 11], det(M) = 62.
     * M x = [1,2]  =>  x = [7, 10] / 62. */
    {
        int cp[] = {0, 1, 3, 4};
        int ri[] = {0, 0, 1, 1};
        double v[] = {1, 2, 1, 3};
        double b[] = {1, 2};
        double xw[] = {7.0 / 62, 10.0 / 62};
        ok &= run_case("case 2: rectangular, beta*I + A*A' (lme4 mode)", 2, 3, 0,
                       cp, ri, v, b, xw, log(62.0), &c);
    }

    cholmod_finish(&c);
    printf(ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 1;
}
