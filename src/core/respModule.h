// -*- mode: C++; c-indent-level: 4; c-basic-offset: 4; tab-width: 8 -*-
//
// respModule.h: response modules using Eigen
//
// Copyright (C) 2011-2012 Douglas Bates, Martin Maechler and Ben Bolker
//
// This file is part of lme4.
//
// lme4python port of lme4 2.1-0 src/respModule.h (GPL >= 2; was 2.0-6 until
// Track M1, which ported 2.1-0's glmResp d_phi/phi()/setPhi()/hasFreeDispersion()).
// Changes from upstream, and nothing else:
//   - "glmFamily.h" (Rcpp) replaced by our ported "glmFamily.h"; Rcpp
//     using-declarations and `using glm::glmFamily` removed.
//   - constructors: the 7 SEXP args become Eigen::Map views over the caller's
//     buffers (what Rcpp::as<MVec> produced in R), same order.
//   - glmResp restored (TRACK_Y1): its family arg is (family, link, theta)
//     strings, not an Rcpp::List; since Track Q1 (+ glm::closures, the
//     family's R closures as C callbacks), passed through to glmFamily.
//   - nlsResp restored (Track N1, DESIGN D39): R's model call + environment
//     (Rcpp::Language d_nlmod, Rcpp::Environment d_nlenv) and CharacterVector
//     d_pnames become a C callback, its user data and the parameter count.

#ifndef LME4_RESPMODULE_H
#define LME4_RESPMODULE_H

#include <Eigen/Dense>
#include "glmFamily.h"

namespace lme4 {
    typedef Eigen::Map<Eigen::VectorXd> MVec;

    class lmResp {
    protected:
        double d_wrss, /**< current weighted sum of squared residuals */
            d_ldW;     /**< sum of log prior weights (i.e. log determinant of 
                        * the diagonal weights matrix) */
        MVec d_y,      /**< response vector */
            d_weights, /**< prior weights - always present even if unity */
            d_offset,  /**< offset in the model */
            d_mu,      /**< mean response from current linear predictor */
            d_sqrtXwt, /**< Square roots of the "X weights".  For
                        * lmResp and lmerResp these are the same as
                        * the sqrtrwt.  For glmResp and nlsResp they
                        * incorporate the gradient of the eta to mu
                        * mapping.*/
            d_sqrtrwt,    /**< Square roots of the residual weights */
            d_wtres;      /**< Current weighted residuals */
    public:
        lmResp(const MVec&,const MVec&,const MVec&,const MVec&,const MVec&,const MVec&,const MVec&);

        const MVec&    sqrtXwt() const {return d_sqrtXwt;}
                                /**< return a const reference to d_sqrtXwt */
        const MVec&         mu() const {return d_mu;} 
                                /**< return a const reference to d_mu */
        const MVec&     offset() const {return d_offset;}
                                /**< return a const reference to d_offset */
        const MVec&    sqrtrwt() const {return d_sqrtrwt;}
                                /**< return a const reference to d_sqrtrwt */
        const MVec&    weights() const {return d_weights;}
                                /**< return a const reference to d_weights */
        const MVec&      wtres() const {return d_wtres;}
                                /**< return a const reference to d_wtres */
        const MVec&          y() const {return d_y;}
                                /**< return a const reference to d_y */
        double            wrss() const {return d_wrss;}
                                /**< return the weighted sum of squared residuals */
        double        updateMu(const Eigen::VectorXd&);
        double       updateWts()       {return updateWrss();}
                                /**< update the weights.  For a
                                 * glmResp this done separately from
                                 * updating the mean, because of the
                                 * iterative reweighting. */
        double      updateWrss(); /**< update the weighted residuals and d_wrss */
        void         setOffset(const Eigen::VectorXd&);
                                /**< set a new value of the offset */
        void           setResp(const Eigen::VectorXd&);
                                /**< set a new value of the response, y */
        void        setWeights(const Eigen::VectorXd&);
                                /**< set a new value of the prior weights */
    };

    class lmerResp : public lmResp {
    private:
        int d_reml;             /**< 0 for evaluating the deviance, p
                                 * for evaluating the REML criterion. */
    public:
        lmerResp(const MVec&,const MVec&,const MVec&,const MVec&,const MVec&,const MVec&,const MVec&);

        double         Laplace(double,double,double) const;
  double         Laplace(double,double,double,double) const;
        int               REML() const {return d_reml;}
        void           setReml(int);
    };

    class glmResp : public lmResp {
    protected:
        glm::glmFamily d_fam;
        MVec           d_eta, d_n;
        double     d_phi = 1.0;
                                /**< dispersion multiplier for the working
                                 * weights/precision (deviance term only,
                                 * not the random-effects prior penalty);
                                 * 1.0 reproduces the original disp-blind
                                 * behaviour. Profiled via a nested
                                 * fixed-point loop in glmerLaplace() for
                                 * families with an estimated dispersion
                                 * (currently just Gamma); see
                                 * misc/README_Gamma_GLMMs.md */
    public:
        glmResp(const std::string& family, const std::string& link, double theta,
                const MVec& y, const MVec& weights, const MVec& offset,
                const MVec& mu, const MVec& sqrtXwt, const MVec& sqrtrwt,
                const MVec& wtres, const MVec& eta, const MVec& n,
                const glm::closures& cl = glm::closures());   // Track Q1: R's family closures

        Eigen::ArrayXd   devResid() const;
        Eigen::ArrayXd      muEta() const;
        Eigen::ArrayXd  sqrtWrkWt() const;
        Eigen::ArrayXd   variance() const;
        Eigen::ArrayXd  wrkResids() const;
        Eigen::ArrayXd    wrkResp() const;
        Eigen::ArrayXd  wtWrkResp() const;

        const MVec&           eta() const {return d_eta;}
        const MVec&             n() const {return d_n;}

        const std::string& family() const {return d_fam.fam();}
        const std::string&   link() const {return d_fam.lnk();}
        bool     hasFreeDispersion() const {return d_fam.hasFreeDispersion();}

        double                aic() const;
        double            Laplace(double,double,double) const;
        double             resDev() const;
        double              theta() const {return d_fam.theta();}
                                //< negative binomial distribution only
        double                phi() const {return d_phi;}
        double           updateMu(const Eigen::VectorXd&);
        double          updateWts();

        void                 setN(const Eigen::VectorXd&);
        void               setPhi(const double& nphi) {d_phi = nphi;}
        void             setTheta(const double& ntheta) {d_fam.setTheta(ntheta);}
                                // negative binomial distribution only
    };

    /** The nonlinear model, where R evaluates d_nlmod in d_nlenv after copying
     * block p of the linear predictor into the variable d_pnames[p] (DESIGN D39).
     * Given lp (n * npar, block p = parameter p), write the model value (n) to
     * mu and its gradient (n x npar, column-major: R's "gradient" attribute) to
     * grad; return 0, or nonzero on failure (R: an error in the evaluation). */
    typedef int (*nlsModel)(void *env, const double *lp, int n, int npar,
                            double *mu, double *grad);

    class nlsResp : public lmResp {
    protected:
        MVec            d_gamma;
        void           *d_nlenv;   /**< R: Environment d_nlenv (callback user data) */
        nlsModel        d_nlmod;   /**< R: Language d_nlmod */
        int             d_npar;    /**< R: d_pnames.size() */
    public:
        nlsResp(const MVec&,const MVec&,const MVec&,const MVec&,const MVec&,const MVec&,
                const MVec&,const MVec&,nlsModel,void*,int);

        double            Laplace(double, double, double) const;
        double           updateMu(const Eigen::VectorXd&);
    };
}

#endif
