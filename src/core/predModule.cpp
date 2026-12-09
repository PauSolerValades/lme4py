//
// predModule.cpp: implementation of predictor module using Eigen
//
// Copyright (C) 2011-2013 Douglas Bates, Martin Maechler, Ben Bolker and Steve Walker
//
// This file is part of lme4.
//
// lme4python port of lme4 2.0-6 src/predModule.cpp (GPL >= 2).
// Changes from upstream, and nothing else:
//   - <RcppEigenStubs.cpp> and `using Rcpp::as` removed; lme4_rmath_support.h
//     and <iostream> included instead.
//   - asMMatWritable(SEXP) removed: it only obtained a stable writable pointer
//     from an R vector; the constructor now receives the Eigen::Map directly,
//     and its initializer list copies the Maps (views, no data copied).
//   - Rcpp::Rcout -> std::cout; Rcpp::stop(msg) -> throw lme4::RcppStopped(msg)
//     (errors.h: not a std::runtime_error, as Rcpp::exception is not; DESIGN E11);
//     upstream's invalid_argument / runtime_error throws unchanged;
//     ::Rf_warning(msg) -> message on std::cerr (no R warning channel).
//   - condVar(): ported back by Track N (verbatim body). Rcpp::Environment rho ->
//     its fields as arguments (terms, nlevs, nctot, offsets; flist only gave the
//     count and names: nf = terms.size(), names stay in the caller);
//     Rcpp::List of 3-d arrays -> std::vector of column-major buffers (each
//     ncti * ncti * nli, R's dim c(ncti, ncti, nli)).
//   - Norm_Rand, Random_Normal, MCMC_beta_u removed (R's RNG; not in this slice).

#include "predModule.h"
#include "errors.h"
#include "lme4_rmath_support.h"
#include <iostream>

namespace lme4 {
    using     std::invalid_argument;
    using     std::runtime_error;

    using   Eigen::ArrayXd;

    typedef Eigen::Map<MatrixXd>  MMat;
    typedef Eigen::Map<VectorXd>  MVec;
    typedef Eigen::Map<VectorXi>  MiVec;

    merPredD::merPredD(const MMap& X, const MSpMatrixd& Lambdat, const MSpMatrixd& LamtUt,
                       const MiVec& Lind, const MMap& RZX, const MSpMatrixd& Ut,
                       const MVec& Utr, const MMap& V, const MMap& VtV,
                       const MVec& Vtr, const MVec& Xwts, const MSpMatrixd& Zt,
                       const MVec& beta0, const MVec& delb, const MVec& delu,
                       const MVec& theta, const MVec& u0)
        : d_X(       X),
          d_RZX(     RZX),
          d_V(       V),
          d_VtV(     VtV),
          d_Zt(      Zt),
          d_Ut(      Ut),
          d_LamtUt(  LamtUt),
          d_Lambdat( Lambdat),
          d_theta(   theta),
          d_Vtr(     Vtr),
          d_Utr(     Utr),
          d_Xwts(    Xwts),
          d_beta0(   beta0),
          d_delb(    delb),
          d_delu(    delu),
          d_u0(      u0),
          d_Lind(    Lind),
          d_N(       d_X.rows()),
          d_p(       d_X.cols()),
          d_q(       d_Zt.rows()),
          d_RX(      d_p)
    {                           // Check consistency of dimensions
        if (d_N != d_Zt.cols())
            throw invalid_argument("Z dimension mismatch");
        if (d_Lind.size() != d_Lambdat.nonZeros())
            throw invalid_argument("size of Lind does not match nonzeros in Lambda");
        // checking of the range of Lind is now done in R code for reference class
	// initialize beta0, u0, delb, delu and VtV

	if (d_V.cols() > 0) {
	    d_VtV.setZero();
	    d_VtV.selfadjointView<Eigen::Upper>().rankUpdate(d_V.adjoint());
	}
        d_RX.compute(d_VtV);    // ensure d_RX is initialized even in the 0-column X case

        setTheta(d_theta);          // starting values into Lambda
        d_L.cholmod().final_ll = 1; // force an LL' decomposition
        updateLamtUt();
        d_L.analyzePattern(d_LamtUt * d_LamtUt.transpose()); // perform symbolic analysis
        if (d_L.info() != Eigen::Success)
            throw runtime_error("CholeskyDecomposition.analyzePattern failed");
    }

    void merPredD::updateLamtUt() {
        // This complicated code bypasses problems caused by Eigen's
        // sparse/sparse matrix multiplication pruning zeros.  The
        // Cholesky decomposition croaks if the structure of d_LamtUt changes.
        MVec(d_LamtUt.valuePtr(), d_LamtUt.nonZeros()).setZero();
        for (Index j = 0; j < d_Ut.outerSize(); ++j) {
            for(MSpMatrixd::InnerIterator rhsIt(d_Ut, j); rhsIt; ++rhsIt) {
                Scalar                        y(rhsIt.value());
                Index                         k(rhsIt.index());
                MSpMatrixd::InnerIterator prdIt(d_LamtUt, j);
                for (MSpMatrixd::InnerIterator lhsIt(d_Lambdat, k); lhsIt; ++lhsIt) {
                    Index                     i = lhsIt.index();
                    while (prdIt && prdIt.index() != i) ++prdIt;
                    if (!prdIt) throw runtime_error("logic error in updateLamtUt");
                    prdIt.valueRef()           += lhsIt.value() * y;
                }
            }
        }
    }

    VectorXd merPredD::b(const double& f) const {return d_Lambdat.adjoint() * u(f);}

    VectorXd merPredD::beta(const double& f) const {return d_beta0 + f * d_delb;}

    VectorXd merPredD::linPred(const double& f) const {
        return d_X * beta(f) + d_Zt.adjoint() * b(f);
    }

    std::vector<VectorXd> merPredD::condVar(const std::vector<VectorXi>& trmlst,
                                            const VectorXi& nl, const VectorXi& nct,
                                            const VectorXi& off) const {
        const int nf(trmlst.size());
        // trmlst : terms : list with one element per factor, indicating corresponding term
        // nf : : number of unique factors
        // nl : nlevs : number of levels for each unique factor
        // nct : nctot : total number of components per factor
        // off : offsets : points to where each term starts
        std::vector<VectorXd> ans(nf);
        const SpMatrixd d_Lambda(d_Lambdat.adjoint());
        for (int i = 0; i < nf; i++) {
            int         ncti(nct[i]), nli(nl[i]);
            VectorXd ansi(ncti * ncti * nli);
            const VectorXi& trms(trmlst[i]);
            // ncti : total number of components in factor i
            // nli : number of levels in factor i
            // ansi : array in which to store condVar's for factor i
            // trms : pointers to terms corresponding to factor i
            if (trms.size() == 1) { // simple case
                int offset = off[trms[0] - 1];
                for (int j = 0; j < nli; ++j) {
                    MatrixXd LvT(d_Lambdat.innerVectors(offset + j * ncti, ncti));
                    MatrixXd Lv(LvT.adjoint());
                    d_L.solveInPlace(LvT, CHOLMOD_A);
                    MatrixXd rr(Lv * LvT);
                    std::copy(rr.data(), rr.data() + rr.size(), &ansi[j * ncti * ncti]);
                }
            } else {
                throw std::runtime_error("multiple terms per factor not yet written");
            }
            ans[i] = ansi;
        }
        return ans;
    }

    VectorXd merPredD::u(const double& f) const {return d_u0 + f * d_delu;}

    merPredD::Scalar merPredD::sqrL(const double& f) const {return u(f).squaredNorm();}

    void merPredD::updateL() {
        updateLamtUt();
        // More complicated code to handle the case of zeros in
        // potentially nonzero positions.  The factorize_p method is
        // for a SparseMatrix<double>, not a MappedSparseMatrix<double>.
        SpMatrixd  m(d_LamtUt.rows(), d_LamtUt.cols());
        m.resizeNonZeros(d_LamtUt.nonZeros());
        std::copy(d_LamtUt.valuePtr(),
                  d_LamtUt.valuePtr() + d_LamtUt.nonZeros(),
                  m.valuePtr());
        std::copy(d_LamtUt.innerIndexPtr(),
                  d_LamtUt.innerIndexPtr() + d_LamtUt.nonZeros(),
                  m.innerIndexPtr());
        std::copy(d_LamtUt.outerIndexPtr(),
                  d_LamtUt.outerIndexPtr() + d_LamtUt.cols() + 1,
                  m.outerIndexPtr());
        d_L.factorize_p(m, Eigen::ArrayXi(), 1.);
        d_ldL2 = ::M_chm_factor_ldetL2(d_L.factor());
    }

    void merPredD::setTheta(const VectorXd& theta) {

        if (theta.size() != d_theta.size()) {
            std::cout << "(" << theta.size() << "!=" <<
                d_theta.size() << ")" << std::endl;
            // char errstr[100];
            // sprintf(errstr,"theta size mismatch (%d != %d)",
            //      theta.size(),d_theta.size());
            throw invalid_argument("theta size mismatch");
        }
        // update theta
        std::copy(theta.data(), theta.data() + theta.size(), 
                  d_theta.data());
        // update Lambdat
        int    *lipt = d_Lind.data();
        double *LamX = d_Lambdat.valuePtr(), *thpt = d_theta.data();
        for (int i = 0; i < d_Lind.size(); ++i) {
            LamX[i] = thpt[lipt[i] - 1];
        }
    }

    void merPredD::setZt(const VectorXd& ZtNonZero) {
        double *ZtX = d_Zt.valuePtr(); // where the nonzero values of Zt live
        std::copy(ZtNonZero.data(), ZtNonZero.data() + ZtNonZero.size(), ZtX);
    }


    merPredD::Scalar merPredD::solve() {
        d_delu          = d_Utr - d_u0;
        d_L.solveInPlace(d_delu, CHOLMOD_P);
        d_L.solveInPlace(d_delu, CHOLMOD_L);    // d_delu now contains cu
        d_CcNumer       = d_delu.squaredNorm(); // numerator of convergence criterion

        d_delb          = d_RX.matrixL().solve(d_Vtr - d_RZX.adjoint() * d_delu);
        d_CcNumer      += d_delb.squaredNorm(); // increment CcNumer
        d_RX.matrixU().solveInPlace(d_delb);

        d_delu         -= d_RZX * d_delb;
        d_L.solveInPlace(d_delu, CHOLMOD_Lt);
        d_L.solveInPlace(d_delu, CHOLMOD_Pt);
        return d_CcNumer;
    }

    merPredD::Scalar merPredD::solveU() {
        d_delb.setZero(); // in calculation of linPred delb should be zero after solveU
        d_delu          = d_Utr - d_u0;
        d_L.solveInPlace(d_delu, CHOLMOD_P);
        d_L.solveInPlace(d_delu, CHOLMOD_L);    // d_delu now contains cu
        d_CcNumer       = d_delu.squaredNorm(); // numerator of convergence criterion
        d_L.solveInPlace(d_delu, CHOLMOD_Lt);
        d_L.solveInPlace(d_delu, CHOLMOD_Pt);
  return d_CcNumer;
    }

    void merPredD::updateXwts(const ArrayXd& sqrtXwt) {
        if (d_Xwts.size() != sqrtXwt.size())
            throw invalid_argument("updateXwts: dimension mismatch");
        std::copy(sqrtXwt.data(), sqrtXwt.data() + sqrtXwt.size(), d_Xwts.data());
        if (sqrtXwt.size() == d_V.rows()) { // W is diagonal
            d_V              = d_Xwts.asDiagonal() * d_X;
            for (int j = 0; j < d_N; ++j)
                for (MSpMatrixd::InnerIterator Utj(d_Ut, j), Ztj(d_Zt, j);
                     Utj && Ztj; ++Utj, ++Ztj)
                    Utj.valueRef() = Ztj.value() * d_Xwts.data()[j];
        } else {
            SpMatrixd      W(d_V.rows(), sqrtXwt.size());
            const double *pt = sqrtXwt.data();
            W.reserve(sqrtXwt.size());
            for (Index j = 0; j < W.cols(); ++j, ++pt) {
                W.startVec(j);
                W.insertBack(j % d_V.rows(), j) = *pt;
            }
            W.finalize();
            d_V              = W * d_X;
            SpMatrixd      Ut(d_Zt * W.adjoint());
            if (Ut.cols() != d_Ut.cols())
                throw std::runtime_error("Size mismatch in updateXwts");

            // More complex code to handle the pruning of zeros
            MVec(d_Ut.valuePtr(), d_Ut.nonZeros()).setZero();
            for (int j = 0; j < d_Ut.outerSize(); ++j) {
                MSpMatrixd::InnerIterator lhsIt(d_Ut, j);
                for (SpMatrixd::InnerIterator  rhsIt(Ut, j); rhsIt; ++rhsIt, ++lhsIt) {
                    Index                         k(rhsIt.index());
                    while (lhsIt && lhsIt.index() != k) ++lhsIt;
                    if (lhsIt.index() != k)
                        throw std::runtime_error("Pattern mismatch in updateXwts");
                    lhsIt.valueRef() = rhsIt.value();
                }
            }
        }
	// avoid crossprod of n-by-0 matrix: GH #794
        if (d_V.cols() > 0) d_VtV.setZero().selfadjointView<Eigen::Upper>().rankUpdate(d_V.adjoint());
        updateL();
    }

    void merPredD::updateDecomp() {
        updateDecomp(NULL);
    }
    
    // using a point so as to detect NULL
    void merPredD::updateDecomp(const MatrixXd* xPenalty) {  // update L, RZX and RX
        int debug=0;
        
        if (debug) std::cout << "start updateDecomp" << std::endl;
        updateL();
        if (debug) {
            std::cout << "updateDecomp 2: dimensions (RZX, LamtUt,V)" << 
                d_RZX.cols() << " " << d_RZX.rows() << " " <<
                d_LamtUt.cols() << " " << d_LamtUt.rows() << " " <<
                d_V.cols() << " " << d_V.rows() << " " <<
                std::endl;
        }
        if (d_LamtUt.cols() != d_V.rows()) {
            std::cerr << "Warning: dimension mismatch in updateDecomp()" << std::endl;
            // std::cout << "WARNING: dimension mismatch in updateDecomp(): " <<
            // " LamtUt=" << d_LamtUt.rows() << "x" << d_LamtUt.cols() << 
            // "; V=" << d_V.rows() << "x" << d_V.cols() << " " <<
            // std::endl;
        }
        d_RZX         = d_LamtUt * d_V;
        if (debug) std::cout << "updateDecomp 3" << std::endl;
        if (d_p > 0) {
            d_L.solveInPlace(d_RZX, CHOLMOD_P);
            d_L.solveInPlace(d_RZX, CHOLMOD_L);
            if (debug) std::cout << "updateDecomp 4" << std::endl;
            MatrixXd      VtVdown(d_VtV);
            
            if (xPenalty == NULL)
                d_RX.compute(VtVdown.selfadjointView<Eigen::Upper>().rankUpdate(d_RZX.adjoint(), -1));
            else {
                d_RX.compute(VtVdown.selfadjointView<Eigen::Upper>().rankUpdate(d_RZX.adjoint(), -1).rankUpdate(*xPenalty, 1));
            }
            if (debug) std::cout << "updateDecomp 5" << std::endl;
            if (d_RX.info() != Eigen::Success)
                throw RcppStopped("Downdated VtV is not positive definite");
            d_ldRX2         = 2. * d_RX.matrixLLT().diagonal().array().abs().log().sum();
            if (debug) std::cout << "updateDecomp 6" << std::endl;
        }
    }

    void merPredD::updateRes(const VectorXd& wtres) {
        if (d_V.rows() != wtres.size())
            throw invalid_argument("updateRes: dimension mismatch");
        d_Vtr           = d_V.adjoint() * wtres;
        d_Utr           = d_LamtUt * wtres;
    }

    void merPredD::installPars(const Scalar& f) {
        d_u0 = u(f);
        d_beta0 = beta(f);
        d_delb.setZero();
        d_delu.setZero();
    }

    void merPredD::setBeta0(const VectorXd& nBeta) {
        if (nBeta.size() != d_p) throw invalid_argument("setBeta0: dimension mismatch");
        std::copy(nBeta.data(), nBeta.data() + d_p, d_beta0.data());
    }

    void merPredD::setDelb(const VectorXd& newDelb) {
        if (newDelb.size() != d_p)
            throw invalid_argument("setDelb: dimension mismatch");
        std::copy(newDelb.data(), newDelb.data() + d_p, d_delb.data());
    }

    void merPredD::setDelu(const VectorXd& newDelu) {
        if (newDelu.size() != d_q)
            throw invalid_argument("setDelu: dimension mismatch");
        std::copy(newDelu.data(), newDelu.data() + d_q, d_delu.data());
    }

    void merPredD::setU0(const VectorXd& newU0) {
        if (newU0.size() != d_q) throw invalid_argument("setU0: dimension mismatch");
        std::copy(newU0.data(), newU0.data() + d_q, d_u0.data());
    }

    VectorXi merPredD::Pvec() const {
        int*                 ppt((int*)d_L.factor()->Perm);
        VectorXi             ans(d_q);
        std::copy(ppt, ppt + d_q, ans.data());
        return ans;
    }

    MatrixXd merPredD::RX() const {
        return d_RX.matrixU();
    }

    MatrixXd merPredD::RXi() const { // inverse RX
        return d_RX.matrixU().solve(MatrixXd::Identity(d_p,d_p));
    }

    MatrixXd merPredD::unsc() const { // unscaled var-cov mat of FE
        // R translation: tcrossprod(RXi)
        return MatrixXd(MatrixXd(d_p, d_p).setZero().
                        selfadjointView<Eigen::Lower>().
                        rankUpdate(RXi()));
    }

    VectorXd merPredD::RXdiag() const {
        return d_RX.matrixLLT().diagonal();
    }
}
