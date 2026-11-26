// Acceptance test for src/core/lme4CholmodDecomposition.h (port of lme4 2.0-6),
// used exactly as merPredD uses it (predModule.cpp):
//   ctor:    final_ll = 1; analyzePattern(LamtUt * LamtUt')   (once)
//   updateL: factorize_p(LamtUt, {}, 1.)   => LamtUt LamtUt' + I   (each theta)
//            ldL2 = M_chm_factor_ldetL2(factor())
//   solve:   solveInPlace(v, CHOLMOD_P), _L, _Lt, _Pt   (two halves of A^-1)
//
// Case: rectangular A (4x6) with a non-trivial AMD permutation. Entry (2,3) is
// stored as an explicit zero at analysis time (like theta[2] = 0 at lme4's
// start), then changed to 1.5 without changing the pattern. (A control with the
// zero pruned before analysis gives the same results, so this case checks value
// updates after analysis, not pattern sensitivity; see DESIGN D4.)
// Expected values: numpy.linalg.solve / slogdet on dense A A' + I (independent
// implementation), b = [1,2,3,4]; command in the DESIGN D4 log.
#include "lme4CholmodDecomposition.h"
#include "lme4_rmath_support.h"
#include <cmath>
#include <cstdio>

typedef Eigen::SparseMatrix<double> SpMat;

static bool check(const char *what, double got, double want) {
    bool ok = std::fabs(got - want) <= 1e-12 * std::fmax(1.0, std::fabs(want));
    std::printf("  %-10s got %.17g want %.17g %s\n", what, got, want, ok ? "ok" : "FAIL");
    return ok;
}

static SpMat make_A(double v) {
    SpMat A(4, 6);
    A.insert(0, 0) = 1; A.insert(0, 1) = 1; A.insert(0, 2) = 1; A.insert(0, 5) = 2;
    A.insert(1, 0) = 2; A.insert(1, 3) = 1;
    A.insert(2, 1) = 1; A.insert(2, 3) = v; A.insert(2, 4) = 1;  // (2,3) explicit even if 0
    A.insert(3, 2) = 3; A.insert(3, 4) = 0.5;
    A.makeCompressed();
    return A;
}

int main() {
    bool ok = true;
    lme4::lme4CholmodDecomposition<SpMat> L;
    SpMat A = make_A(0.0);
    std::printf("A nnz stored = %ld (expect 11, incl. explicit zero)\n", (long) A.nonZeros());
    ok &= (A.nonZeros() == 11);

    L.cholmod().final_ll = 1;
    L.analyzePattern(A * A.transpose());
    ok &= (L.info() == Eigen::Success);

    const double want_x[2][4] = {
        {-0.2644082710074791, 0.42146942366915974, 1.01847778266608, 0.41794984601847784},
        {-0.15638034410844628, 0.26381647549530762, 0.48657455683003126, 0.41227841501564128}};
    const double want_ld[2] = {7.0357086432925975, 7.5590382554433839};
    const double vals[2] = {0.0, 1.5};

    for (int k = 0; k < 2; ++k) {
        std::printf("factorize_p with A(2,3) = %g\n", vals[k]);
        A.coeffRef(2, 3) = vals[k];          // value change only; pattern fixed
        L.factorize_p(A, Eigen::ArrayXi(), 1.);
        cholmod_factor *f = L.factor();
        std::printf("  factor: is_ll=%d is_super=%d ordering=%d perm=[%d %d %d %d]\n",
                    (int) f->is_ll, (int) f->is_super, (int) f->ordering,
                    ((int *) f->Perm)[0], ((int *) f->Perm)[1],
                    ((int *) f->Perm)[2], ((int *) f->Perm)[3]);
        ok &= f->is_ll && !f->is_super;
        ok &= check("ldL2", M_cholmod_factor_ldetL2(f), want_ld[k]);

        Eigen::VectorXd full(4), steps(4);
        full << 1, 2, 3, 4;
        steps = full;
        L.solveInPlace(full, CHOLMOD_A);
        L.solveInPlace(steps, CHOLMOD_P);
        L.solveInPlace(steps, CHOLMOD_L);
        L.solveInPlace(steps, CHOLMOD_Lt);
        L.solveInPlace(steps, CHOLMOD_Pt);
        char lab[16];
        for (int i = 0; i < 4; ++i) {
            std::snprintf(lab, sizeof lab, "A x[%d]", i);
            ok &= check(lab, full[i], want_x[k][i]);
            std::snprintf(lab, sizeof lab, "PLLtPt[%d]", i);
            ok &= check(lab, steps[i], want_x[k][i]);
        }
    }
    std::printf(ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 1;
}
