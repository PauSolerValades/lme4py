// -*- mode: C++; c-indent-level: 4; c-basic-offset: 4; tab-width: 8 -*-
//
// predModule.h: predictor module using Eigen
//
// Copyright (C)       2011 Douglas Bates, Martin Maechler and Ben Bolker
//
// This file is part of lme4.
//
// lme4python port of lme4 2.0-6 src/lme4CholmodDecomposition.h (GPL >= 2).
// Changes from upstream, and nothing else:
//   - R includes replaced by CHOLMOD + Eigen includes (RcppEigen removed
//     <cholmod.h> from <Eigen/CholmodSupport>, so it is included first).
//     R_MATRIX_CHOLMOD(x) then falls back to cholmod_x in Eigen's header.
//   - Eigen_cholmod_wrap / Rcpp::wrap removed (R SEXP conversion only).
//   - Track V (DESIGN E5): R's CHOLMOD error handler. In R the constructor's
//     R_MATRIX_CHOLMOD(start) is Matrix's M_cholmod_start, which installs
//     R_MATRIX_CHOLMOD(error_handler) (Matrix 1.7-5 inst/include/Matrix/stubs.c):
//     status < 0 -> Rf_error, else Rf_warning, texts below. Here the constructor
//     installs chm_error_handler: warnings are queued (thread-local) for the C API
//     (lme4_last_warning), an error is kept and thrown as lme4::RError (errors.h:
//     R's Rf_error longjmps, so not a retryable runtime_error, DESIGN E11) by
//     chm_check() right after the CHOLMOD call (R longjmps out of CHOLMOD), i.e.
//     after analyzePattern (hides Eigen's, adds the check), factorize_p and solve.
//     solveInPlace no longer dereferences a NULL result (throws lme4::RError).

#ifndef LME4_CHOLMODDECOMPOSITION_H
#define LME4_CHOLMODDECOMPOSITION_H

extern "C" {
#include "cholmod.h"
}
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/CholmodSupport>
#include "errors.h"
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace lme4 {

    // CHOLMOD messages of the current C API call in this thread (R: its warning list
    // and the pending Rf_error). Reset by the C API at the start of each call.
    struct chm_messages { std::vector<std::string> warnings; std::string error; };
    inline chm_messages& chm_pending() { thread_local chm_messages m; return m; }

    // Matrix's R_MATRIX_CHOLMOD(error_handler), same formats.
    inline void chm_error_handler(int status, const char *file, int line, const char *message) {
        chm_messages& m = chm_pending();
        if (!m.error.empty()) return;           // R stopped at the first error
        const char *fmt = status < 0 ? "CHOLMOD error '%s' at file '%s', line %d"
                                     : "CHOLMOD warning '%s' at file '%s', line %d";
        int n = std::snprintf(nullptr, 0, fmt, message, file, line);
        std::string txt(n > 0 ? n : 0, '\0');
        if (n > 0) std::snprintf(&txt[0], n + 1, fmt, message, file, line);
        if (status < 0) m.error = txt; else m.warnings.push_back(txt);
    }

    // Throw the pending CHOLMOD error, if any (where R's Rf_error would have left).
    inline void chm_check() {
        std::string& e = chm_pending().error;
        if (!e.empty()) { std::string msg; msg.swap(e); throw RError(msg); }
    }

    /* A wrapper around Eigen's CholmodDecomposition class that provides some extra
       functionality and member access required by lme4.
    */
    template<typename _MatrixType, int _UpLo = Eigen::Lower>
    class lme4CholmodDecomposition : public Eigen::CholmodDecomposition<_MatrixType, _UpLo> {
      protected:
        typedef Eigen::CholmodDecomposition<_MatrixType, _UpLo> Base;
        using Base::m_factorizationIsOk;
        using Base::m_analysisIsOk;

      public:
        lme4CholmodDecomposition() { cholmod().error_handler = chm_error_handler; }

        void analyzePattern(const typename Base::MatrixType& matrix) {
            Base::analyzePattern(matrix);
            chm_check();
        }

        cholmod_common& cholmod() const {
            return const_cast<lme4CholmodDecomposition<_MatrixType, _UpLo>*>(this)->Base::cholmod();
        }

        cholmod_factor* factor() const { return Base::m_cholmodFactor; }

        void factorize_p(const typename Base::MatrixType& matrix, Eigen::ArrayXi fset, double beta=0.) {
            // FIXME: add forceRectangular flag to allow backward compatibility;
            // restore an appropriate version of the square/rectangular test
            eigen_assert(m_analysisIsOk && "You must first call analyzePattern()");
            cholmod_sparse    A = 
                // **SKIP square test because we only call this function
                //   in lme4 when we want to treat the input as a rectangular
                //   matrix
                // (!forceRectangularmatrix.rows() == matrix.cols()) ?
                // viewAsCholmod(matrix.template selfadjointView<_UpLo>()) :
                viewAsCholmod(matrix);
            double beta_[2]; beta_[0] = beta; beta_[1] = 0.0;

            R_MATRIX_CHOLMOD(factorize_p)(
                &A, beta_, fset.data(), fset.size(), factor(), &cholmod());
            chm_check();

            this->m_info = Eigen::Success;
            m_factorizationIsOk = true;
        }

        template<typename OtherDerived>
        void solveInPlace(const Eigen::MatrixBase<OtherDerived>& _other, int type) const {
            OtherDerived& other = _other.const_cast_derived();
            eigen_assert(m_factorizationIsOk &&
                         "The decomposition is not in a valid state for solving, you must first call either compute() or symbolic()/numeric()");
            eigen_assert((Eigen::Index) (factor()->n) == other.rows());

            // note: cd stands for Cholmod Dense
            cholmod_dense b_cd = viewAsCholmod(other.const_cast_derived());
            // m_cholmodFactor
            cholmod_dense* x_cd = R_MATRIX_CHOLMOD(solve)(
                type, factor(), &b_cd, &cholmod());
            chm_check();
            if(!x_cd) {
                this->m_info = Eigen::NumericalIssue;
                // no handler call (NULL Common); upstream dereferences NULL: fatal
                throw RError("cholmod_solve failed");
            }
            typename Base::Scalar* xpt =
                reinterpret_cast<typename Base::Scalar*>(x_cd->x);
            std::copy(xpt, xpt + other.rows() * other.cols(), other.data());
            R_MATRIX_CHOLMOD(free_dense)(&x_cd, &cholmod());
        }
    };

} // namespace lme4

#endif // LME4_CHOLMODDECOMPOSITION_H
