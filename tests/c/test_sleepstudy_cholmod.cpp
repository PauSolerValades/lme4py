// Real data: R's sleepstudy LamtUt (36 x 180) through the ported
// lme4CholmodDecomposition, in merPredD's sequence. Must reproduce R's
// pp$ldL2() and fill-reducing permutation (L@perm) at theta0 and at the optimum.
//   ctor:    final_ll = 1; analyzePattern(LamtUt LamtUt') with LamtUt at theta0
//   updateL: factorize_p(LamtUt, {}, 1.); ldL2 = M_chm_factor_ldetL2(factor())
#include "lme4CholmodDecomposition.h"
#include "lme4_rmath_support.h"
#include "fixture_io.h"
#include <cmath>
#include <cstdio>

int main(int argc, char **argv) {
    Fixture fx(argc > 1 ? argv[1] : "tests/fixtures/sleepstudy_ml");
    bool ok = true;
    typedef Eigen::SparseMatrix<double> SpMat;

    SpMat A0 = fx.csc("LamtUt_t0");
    lme4::lme4CholmodDecomposition<SpMat> L;
    L.cholmod().final_ll = 1;
    L.analyzePattern(A0 * A0.transpose());
    ok &= (L.info() == Eigen::Success);

    for (const char *tag : {"t0", "hat"}) {
        std::string t(tag);
        SpMat A = fx.csc("LamtUt_" + t);
        // lme4 keeps one LamtUt buffer: pattern fixed, only values change
        bool same = A.nonZeros() == A0.nonZeros() &&
            std::equal(A.outerIndexPtr(), A.outerIndexPtr() + A.cols() + 1, A0.outerIndexPtr()) &&
            std::equal(A.innerIndexPtr(), A.innerIndexPtr() + A.nonZeros(), A0.innerIndexPtr());
        L.factorize_p(A, Eigen::ArrayXi(), 1.);
        cholmod_factor *f = L.factor();
        double ld = M_cholmod_factor_ldetL2(f), ld_r = fx.f8("ldL2_" + t)[0];
        auto perm_r = fx.i4("perm_" + t);
        int perm_diff = 0;
        for (size_t k = 0; k < perm_r.size(); ++k) perm_diff += ((int *) f->Perm)[k] != perm_r[k];
        bool ld_ok = std::fabs(ld - ld_r) <= 1e-12 * std::fabs(ld_r);
        std::printf("theta_%s: pattern same=%d | is_ll=%d super=%d ordering=%d | "
                    "perm mismatches=%d/36 | ldL2 ours=%.17g R=%.17g diff=%.3g ulps=%lld %s\n",
                    tag, (int) same, (int) f->is_ll, (int) f->is_super, (int) f->ordering,
                    perm_diff, ld, ld_r, ld - ld_r,
                    (long long) std::llround((ld - ld_r) / (std::nextafter(ld_r, INFINITY) - ld_r)),
                    ld_ok && perm_diff == 0 && same ? "ok" : "FAIL");
        ok &= same && ld_ok && perm_diff == 0 && f->is_ll && !f->is_super && f->ordering == 2;
    }
    std::printf(ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 1;
}
