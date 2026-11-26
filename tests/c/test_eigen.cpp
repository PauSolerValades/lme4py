// Acceptance test for vendored Eigen (RcppEigen 0.3.4.0.2 copy) + vendored
// CHOLMOD, compiled with lme4's flags (-DNDEBUG -DEIGEN_DONT_VECTORIZE).
//
// 1. Eigen::CholmodDecomposition with lme4's settings (Eigen's default init,
//    then cholmod().final_ll = 1), sparse symmetric A, shift 1:
//    A = [2 -1 0; -1 2 -1; 0 -1 2], M = A + I, det(M) = 21,
//    M x = [1,2,3] => x = [17, 30, 31] / 21.
// 2. Eigen::LLT (lme4's d_RX type), dense M = [6 2; 2 11], det 62,
//    M x = [1,2] => x = [7, 10] / 62.
extern "C" {
#include "cholmod.h"   // RcppEigen removed this include from <Eigen/CholmodSupport>
}
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/CholmodSupport>
#include <cmath>
#include <cstdio>

static bool check(const char *what, double got, double want) {
    bool ok = std::fabs(got - want) <= 1e-12 * std::fmax(1.0, std::fabs(want));
    std::printf("  %-8s got %.17g want %.17g %s\n", what, got, want, ok ? "ok" : "FAIL");
    return ok;
}

int main() {
    bool ok = true;

    std::printf("case 1: Eigen::CholmodDecomposition, lme4 settings, A + I\n");
    Eigen::SparseMatrix<double> A(3, 3);
    A.insert(0, 0) = 2; A.insert(1, 0) = -1; A.insert(1, 1) = 2;
    A.insert(2, 1) = -1; A.insert(2, 2) = 2;   // lower triangle (Eigen::Lower)
    A.makeCompressed();
    Eigen::CholmodDecomposition<Eigen::SparseMatrix<double>> L;
    L.cholmod().final_ll = 1;                  // predModule.cpp: force LL'
    L.setShift(1.0);                           // factor A + 1*I
    L.analyzePattern(A);
    L.factorize(A);
    ok &= (L.info() == Eigen::Success);
    Eigen::Vector3d b(1, 2, 3);
    Eigen::Vector3d x = L.solve(b);
    ok &= check("x[0]", x[0], 17.0 / 21);
    ok &= check("x[1]", x[1], 30.0 / 21);
    ok &= check("x[2]", x[2], 31.0 / 21);
    ok &= check("logdet", L.logDeterminant(), std::log(21.0));

    std::printf("case 2: Eigen::LLT (dense, lme4's RX)\n");
    Eigen::Matrix2d M; M << 6, 2, 2, 11;
    Eigen::LLT<Eigen::MatrixXd> llt(M);
    Eigen::Vector2d y = llt.solve(Eigen::Vector2d(1, 2));
    ok &= check("x[0]", y[0], 7.0 / 62);
    ok &= check("x[1]", y[1], 10.0 / 62);
    double ld = 2 * llt.matrixL().toDenseMatrix().diagonal().array().log().sum();
    ok &= check("logdet", ld, std::log(62.0));

#ifdef EIGEN_VECTORIZE
    std::printf("FAIL: EIGEN_VECTORIZE is on; lme4 builds with EIGEN_DONT_VECTORIZE\n");
    ok = false;
#endif
    std::printf(ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 1;
}
