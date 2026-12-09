// respModule.cpp: response modules using Eigen
//
// Copyright (C) 2011-2012 Douglas Bates, Martin Maechler and Ben Bolker
//
// This file is part of lme4.
//
// lme4python port of lme4 2.1-0 src/respModule.cpp (GPL >= 2; was 2.0-6 until
// Track M1, which ported 2.1-0's d_phi in sqrtWrkWt and the -2 in glmResp::Laplace).
// Changes from upstream, and nothing else:
//   - Rcpp using-declarations removed; <stdexcept> included.
//   - M_LN_SQRT_2PI (from R's Rmath.h) defined here with Rmath's literal.
//   - constructors: SEXP args -> Eigen::Map (see respModule.h); the
//     initializer lists copy the Maps (views, no data copied).
//   - glmResp restored (TRACK_Y1): family passed as (family, link, theta)
//     strings (+ glm::closures since Track Q1, passed through to glmFamily).
//   - nlsResp restored (Track N1, DESIGN D39): updateMu's R evaluation (copy lp
//     into the environment, d_nlmod.eval, attr "gradient") is one call of the
//     nlsModel callback into temporaries, then R's copies into d_mu / d_sqrtXwt;
//     a failed callback throws lme4::RError (errors.h; R: the evaluation's error
//     longjmps, it is not a retryable runtime_error, DESIGN E11). R's
//     "dimension mismatch" check is the caller's (the callback writes n values).

#include "respModule.h"
#include "errors.h"
#include <cmath>
#include <stdexcept>

#ifndef M_LN_SQRT_2PI
#define M_LN_SQRT_2PI	0.918938533204672741780329736406	/* log(sqrt(2*pi)) */
#endif

namespace lme4 {
    using Eigen::ArrayXd;
    using Eigen::VectorXd;

    using std::copy;
    using std::invalid_argument;

    typedef Eigen::Map<VectorXd>  MVec;

    lmResp::lmResp(const MVec& y, const MVec& weights, const MVec& offset, const MVec& mu,
                   const MVec& sqrtXwt, const MVec& sqrtrwt, const MVec& wtres)
        : d_y(      y),
          d_weights(weights),
          d_offset( offset),
          d_mu(     mu),
          d_sqrtXwt(sqrtXwt),
          d_sqrtrwt(sqrtrwt),
          d_wtres(  wtres) {
        updateWrss();
        d_ldW = d_weights.array().log().sum();
    }

    /** 
     * Update the (conditional) mean response and weighted residuals
     * 
     * @param gamma New value of the linear predictor
     * @return updated sum of squared, weighted residuals
     */
    double lmResp::updateMu(const VectorXd& gamma) {
        if (gamma.size() != d_offset.size())
            throw invalid_argument("updateMu: Size mismatch");
        d_mu = d_offset + gamma;
        return updateWrss();
    }

    /** 
     * Update the wtres vector and return its sum of squares
     *   wtres <- sqrtrwt * (y - mu)
     *   return(wrss <- sum(wtres^2))
     *
     * @return Updated weighted residual sum of squares
     */
    double lmResp::updateWrss() {
        d_wtres = d_sqrtrwt.cwiseProduct(d_y - d_mu);
        d_wrss  = d_wtres.squaredNorm();
        return d_wrss;
    }

    /** 
     * Set a new value of the offset.
     *
     * The values are copied into the d_offset member because that member is mapped. 
     * @param oo New value of the offset
     */
    void lmResp::setOffset(const VectorXd& oo) {
        if (oo.size() != d_offset.size())
            throw invalid_argument("setOffset: Size mismatch");
        d_offset = oo;          // this copies the values
    }

    void lmResp::setResp(const VectorXd& yy) {
        if (yy.size() != d_y.size())
            throw invalid_argument("setResp: Size mismatch");
        d_y = yy;
    }

    void lmResp::setWeights(const VectorXd& ww) {
        if (ww.size() != d_weights.size())
            throw invalid_argument("setWeights: Size mismatch");
        d_weights = ww;
        d_sqrtrwt = ww.array().sqrt();
        d_ldW = ww.array().log().sum();
    }

    lmerResp::lmerResp(const MVec& y, const MVec& weights, const MVec& offset, const MVec& mu,
                       const MVec& sqrtXwt, const MVec& sqrtrwt, const MVec& wtres)
        : lmResp(y, weights, offset, mu, sqrtXwt, sqrtrwt, wtres),
          d_reml(0) {
    }

    double lmerResp::Laplace(double ldL2, double ldRX2, double sqrL) const {
        double lnum = std::log(2.* M_PI * (d_wrss + sqrL));
        if (d_reml == 0) return ldL2 - d_ldW + d_y.size() * (1. + lnum - std::log(d_y.size()));
        double nmp = d_y.size() - d_reml;
        return ldL2 - d_ldW + ldRX2 + nmp * (1. + lnum - std::log(nmp));
    }
  
    double lmerResp::Laplace(double ldL2, double ldRX2, double sqrL, double sigma_sq) const {
      double df = d_y.size() - d_reml;
      
      double result = df * (2.0 * M_LN_SQRT_2PI + std::log(sigma_sq)); // (2pi sigma_sq)^-df/2
      result += (d_wrss + sqrL) / sigma_sq; // exp(-1/2sigma_sq x |pwrss|)
      result += ldL2 + (d_reml > 0 ? ldRX2 : 0.0); // det|LL'|^-1/2 and similar REML penalty
      result += -d_ldW; // subtract prior weights factor
      return result;
    }

    void lmerResp::setReml(int rr) {
        if (rr < 0) throw invalid_argument("setReml: negative value for REML not meaningful");
        d_reml = rr;
    }

    glmResp::glmResp(const std::string& family, const std::string& link, double theta,
                     const MVec& y, const MVec& weights, const MVec& offset,
                     const MVec& mu, const MVec& sqrtXwt, const MVec& sqrtrwt,
                     const MVec& wtres, const MVec& eta, const MVec& n,
                     const glm::closures& cl)
        : lmResp(y, weights, offset, mu, sqrtXwt, sqrtrwt, wtres),
          d_fam(family, link, theta, cl),
          d_eta(eta),
          d_n(n) {
    }

    double  glmResp::aic() const {
        return d_fam.aic(d_y, d_n, d_mu, d_weights, resDev());
    }

    ArrayXd glmResp::devResid() const {
        return d_fam.devResid(d_y, d_mu, d_weights);
    }

    ArrayXd glmResp::muEta() const {
        return d_fam.muEta(d_eta);
    }

    ArrayXd glmResp::variance() const {
        return d_fam.variance(d_mu);
    }

    ArrayXd glmResp::wrkResids() const {
        return (d_y - d_mu).array() / muEta();
    }

    ArrayXd glmResp::wrkResp() const {
        return (d_eta - d_offset).array() + wrkResids();
    }

    ArrayXd glmResp::wtWrkResp() const {
        return wrkResp() * sqrtWrkWt();
    }

    ArrayXd glmResp::sqrtWrkWt() const {
                                // d_phi reweights the deviance/data-fit
                                // curvature only (d_phi==1 reproduces the
                                // original formula exactly); the
                                // random-effects prior penalty is untouched
                                // -- see misc/README_Gamma_GLMMs.md
        return muEta() * (d_weights.array() / (d_phi * variance())).sqrt();
    }

    double glmResp::Laplace(double ldL2, double ldRX2, double sqrL) const {
        // aic() dispatches to the family's aic() method (glmFamily.cpp),
        // a direct C++ port of the base R family$aic() convention (e.g.
        // Gamma()$aic, gaussian()$aic, inverse.gaussian()$aic). For
        // families with a freely-estimated dispersion parameter, that
        // convention bakes in a "+2" bookkeeping constant for the
        // dispersion parameter's own AIC penalty, meant to be cancelled
        // by the "p - aic/2" trick in stats::logLik.glm() (p includes
        // the dispersion parameter when useSc/hasFreeDispersion is TRUE).
        // Fixed-dispersion families (Poisson, binomial) have no such
        // constant in their aic() to begin with, so are unaffected.
        double ans = ldL2 + sqrL + aic();
        if (hasFreeDispersion()) ans -= 2.;
        return ans;
    }

    double glmResp::resDev() const {
        return devResid().sum();
    }

    double glmResp::updateMu(const VectorXd& gamma) {
        d_eta = d_offset + gamma; // lengths are checked here
        d_mu  = d_fam.linkInv(d_eta);
        return updateWrss();
    }

    double glmResp::updateWts() {
        d_sqrtrwt = (d_weights.array() / variance()).sqrt();
        d_sqrtXwt = muEta() * d_sqrtrwt.array();
        return updateWrss();
    }

    void glmResp::setN(const VectorXd& n) {
        if (n.size() != d_n.size())
            throw invalid_argument("n size mismatch");
        d_n = n;
    }

    nlsResp::nlsResp(const MVec& y, const MVec& weights, const MVec& offset, const MVec& mu,
                     const MVec& sqrtXwt, const MVec& sqrtrwt, const MVec& wtres,
                     const MVec& gamma, nlsModel mm, void *ee, int pp)
        : lmResp(y, weights, offset, mu, sqrtXwt, sqrtrwt, wtres),
          d_gamma(gamma),
          d_nlenv(ee),
          d_nlmod(mm),
          d_npar(pp) {
    }

    double nlsResp::Laplace(double ldL2, double ldRX2, double sqrL) const {
        double lnum = 2.* M_PI * (d_wrss + sqrL), n = d_y.size();
        return ldL2 + n * (1 + std::log(lnum / n));
    }

    double nlsResp::updateMu(const VectorXd& gamma) {
        int             n = d_y.size();
        if (gamma.size() != d_gamma.size())
            throw invalid_argument("size mismatch in updateMu");
        std::copy(gamma.data(), gamma.data() + gamma.size(), d_gamma.data());
        const VectorXd lp(d_gamma + d_offset); // linear predictor
        const double  *gg = lp.data();

        // R: copy block p of lp into d_nlenv[[d_pnames[p]]], evaluate d_nlmod
        VectorXd rr(n), gr((Eigen::Index) n * d_npar);
        if (d_nlmod(d_nlenv, gg, n, d_npar, rr.data(), gr.data()) != 0)
            throw RError("nonlinear model evaluation failed");
        std::copy(rr.data(), rr.data() + n, d_mu.data());
        std::copy(gr.data(), gr.data() + gr.size(), d_sqrtXwt.data());
        return updateWrss();
    }
}
