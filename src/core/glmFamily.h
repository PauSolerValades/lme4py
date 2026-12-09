// -*- mode: C++; c-indent-level: 4; c-basic-offset: 4; tab-width: 8 -*-
//
// glmFamily.h: glm family class using Eigen
//
// Copyright (C)       2012 Douglas Bates, Martin Maechler and Ben Bolker
//
// This file is part of lme4.
//
// lme4python port of lme4 2.1-0 src/glmFamily.h (GPL >= 2; was 2.0-6 until
// Track M1, which ported 2.1-0's hasFreeDispersion()).
// Changes from upstream, and nothing else:
//   - <RcppEigen.h> replaced by <Eigen/Dense>; Rcpp members (d_devRes,
//     d_variance, d_aic, d_linkFun, d_linkInv, d_muEta, d_rho) removed; since
//     Track Q1 the first five are C callbacks (below), d_aic/d_rho are gone.
//   - glmFamily's Rcpp::List constructor replaced by (family, link, theta,
//     closures); an unsupported family/link without callbacks throws
//     std::runtime_error, so the C API reports "... not supported" (TRACK_Y1).
//   - base glmDist::aic() and hasFreeDispersion() throw lme4::RError (errors.h,
//     DESIGN E11) instead of Rf_eval-ing an R closure (2.1-0 reads the R family's $dispersion in the latter, with
//     a one-time warning, and keeps d_familyName, d_hasDispersionField,
//     d_dispersionField, d_warnedNoDispersion for it: dropped).
//   - Track Q1 (DESIGN D42, E10 = A): the R closures (d_linkFun, d_linkInv,
//     d_muEta, d_variance, d_devRes) are C callbacks in a `closures` struct
//     handed to every glmLink/glmDist (R: the family list); the base methods
//     call them where upstream Rf_evals the closure (a failure: lme4::RError,
//     fatal like R's longjmp, not a retryable runtime_error). A link/family name with
//     no C++ class is accepted only when its callbacks are given. No aic or
//     $dispersion callback: the base glmDist's aic()/hasFreeDispersion() still
//     throw (unreachable from glmer here: every family glmer accepts is native).

#ifndef LME4_GLMFAMILY_H
#define LME4_GLMFAMILY_H

#include <Eigen/Dense>
#include <string>

namespace glm {
    using Eigen::ArrayXd;

    /** R's family closures as C callbacks (Track Q1): write n values to out,
     *  return 0; nonzero = the closure failed (R: an error in Rf_eval). Must
     *  not unwind. Null = no closure (the base method then throws). */
    typedef int (*vecClosure)(void *env, const double *x, int n, double *out);
    typedef int (*devResClosure)(void *env, const double *y, const double *mu,
                                 const double *wt, int n, double *out);
    struct closures {
        vecClosure    linkfun = nullptr, linkinv = nullptr, mu_eta = nullptr,
                      variance = nullptr;
        devResClosure dev_resids = nullptr;
        void         *env = nullptr;
    };

    class glmDist {
    protected:
        closures d_cl;   /**< R: d_devRes, d_variance (R closures as callbacks) */
    public:
        glmDist(const closures& cl) : d_cl(cl) {}
        virtual ~glmDist() {}

        virtual const ArrayXd variance(const ArrayXd&) const;
        virtual const ArrayXd devResid(const ArrayXd&, const ArrayXd&, const ArrayXd&) const;
        virtual double             aic(const ArrayXd&, const ArrayXd&, const ArrayXd&,
                                       const ArrayXd&, double) const;
        /**< in keeping with the botched up nomenclature in the R glm function,
         *   the value of aic is the deviance */
        virtual double           theta() const;
        virtual void          setTheta(const double&);
        /**< whether this family has a free/estimated dispersion parameter
         *   (Gamma, gaussian, inverse.gaussian) vs. a fixed one (poisson,
         *   binomial, negative binomial) -- mirrors hasNoScale() in
         *   R/utilities.R. */
        virtual bool  hasFreeDispersion() const;
    };

    class binomialDist : public glmDist {
    public:
        binomialDist(const closures& cl) : glmDist(cl) {}
        const ArrayXd variance(const ArrayXd&) const;
        const ArrayXd devResid(const ArrayXd&, const ArrayXd&, const ArrayXd&) const;
        double             aic(const ArrayXd&, const ArrayXd&, const ArrayXd&,
                               const ArrayXd&, double) const;
        bool  hasFreeDispersion() const {return false;}
    };

    class gammaDist : public glmDist {
    public:
        gammaDist(const closures& cl) : glmDist(cl) {}
        const ArrayXd variance(const ArrayXd&) const;
        const ArrayXd devResid(const ArrayXd&, const ArrayXd&, const ArrayXd&) const;
        double             aic(const ArrayXd&, const ArrayXd&, const ArrayXd&,
                               const ArrayXd&, double) const;
        bool  hasFreeDispersion() const {return true;}
    };

    class GaussianDist : public glmDist {
    public:
        GaussianDist(const closures& cl) : glmDist(cl) {}
        const ArrayXd variance(const ArrayXd&) const;
        const ArrayXd devResid(const ArrayXd&, const ArrayXd&, const ArrayXd&) const;
        double             aic(const ArrayXd&, const ArrayXd&, const ArrayXd&,
                               const ArrayXd&, double) const;
        bool  hasFreeDispersion() const {return true;}
    };

    class inverseGaussianDist : public glmDist {
    public:
        inverseGaussianDist(const closures& cl) : glmDist(cl) {}
        const ArrayXd variance(const ArrayXd&) const;
        const ArrayXd devResid(const ArrayXd&, const ArrayXd&, const ArrayXd&) const;
        double             aic(const ArrayXd&, const ArrayXd&, const ArrayXd&,
                               const ArrayXd&, double) const;
        bool  hasFreeDispersion() const {return true;}
    };

    class negativeBinomialDist : public glmDist {
    protected:
        double  d_theta;
    public:
        negativeBinomialDist(const closures& cl, double theta) : glmDist(cl), d_theta(theta) {}
        const ArrayXd variance(const ArrayXd&) const;
        const ArrayXd devResid(const ArrayXd&, const ArrayXd&, const ArrayXd&) const;
        double             aic(const ArrayXd&, const ArrayXd&, const ArrayXd&,
                               const ArrayXd&, double) const;
        double           theta() const {return d_theta;}
        void          setTheta(const double& ntheta) {d_theta = ntheta;}
        bool  hasFreeDispersion() const {return false;}
    };

    class PoissonDist : public glmDist {
    public:
        PoissonDist(const closures& cl) : glmDist(cl) {}
        const ArrayXd variance(const ArrayXd&) const;
        const ArrayXd devResid(const ArrayXd&, const ArrayXd&, const ArrayXd&) const;
        double             aic(const ArrayXd&, const ArrayXd&, const ArrayXd&,
                               const ArrayXd&, double) const;
        bool  hasFreeDispersion() const {return false;}
    };

    class glmLink {
    protected:
        closures d_cl;   /**< R: d_linkFun, d_linkInv, d_muEta (callbacks) */
    public:
        glmLink(const closures& cl) : d_cl(cl) {}
        virtual ~glmLink() {}

        virtual const ArrayXd linkFun(const ArrayXd&) const;
        virtual const ArrayXd linkInv(const ArrayXd&) const;
        virtual const ArrayXd   muEta(const ArrayXd&) const;
    };

    class cauchitLink : public glmLink {
    public:
        cauchitLink(const closures& cl) : glmLink(cl) {}
        const ArrayXd linkFun(const ArrayXd&) const;
        const ArrayXd linkInv(const ArrayXd&) const;
        const ArrayXd   muEta(const ArrayXd&) const;
    };

    class cloglogLink : public glmLink {
    public:
        cloglogLink(const closures& cl) : glmLink(cl) {}
        const ArrayXd linkInv(const ArrayXd&) const;
        const ArrayXd   muEta(const ArrayXd&) const;
    };

    class identityLink : public glmLink {
    public:
        identityLink(const closures& cl) : glmLink(cl) {}
        const ArrayXd linkFun(const ArrayXd&) const;
        const ArrayXd linkInv(const ArrayXd&) const;
        const ArrayXd   muEta(const ArrayXd&) const;
    };

    class  inverseLink : public glmLink {
    public:
        inverseLink(const closures& cl) : glmLink(cl) {}
        const ArrayXd linkFun(const ArrayXd&) const;
        const ArrayXd linkInv(const ArrayXd&) const;
        const ArrayXd   muEta(const ArrayXd&) const;
    };

    class logLink : public glmLink {
    public:
        logLink(const closures& cl) : glmLink(cl) {}
        const ArrayXd linkFun(const ArrayXd&) const;
        const ArrayXd linkInv(const ArrayXd&) const;
        const ArrayXd   muEta(const ArrayXd&) const;
    };

    class logitLink : public glmLink {
    public:
        logitLink(const closures& cl) : glmLink(cl) {}
        const ArrayXd linkFun(const ArrayXd&) const;
        const ArrayXd linkInv(const ArrayXd&) const;
        const ArrayXd   muEta(const ArrayXd&) const;
    };

    class probitLink : public glmLink {
    public:
        probitLink(const closures& cl) : glmLink(cl) {}
        const ArrayXd linkFun(const ArrayXd&) const;
        const ArrayXd linkInv(const ArrayXd&) const;
        const ArrayXd   muEta(const ArrayXd&) const;
    };

    class glmFamily {
    protected:
        std::string  d_family, d_linknam; /**< as in the R glmFamily object */
        glmDist     *d_dist;
        glmLink     *d_link;
    public:
        glmFamily(const std::string& family, const std::string& link, double theta = 0.,
                  const closures& cl = closures());
        ~glmFamily();           /**< explicit destructor to call delete on d_dist and d_link */
        const std::string& fam() const {return d_family;}
        const std::string& lnk() const {return d_linknam;}

        //@{ Application of functions from the family using compiled code when available
        const ArrayXd devResid(const ArrayXd& y, const ArrayXd& mu, const ArrayXd& wt) const {return d_dist->devResid(y, mu, wt);}
        const ArrayXd  linkFun(const ArrayXd&  mu) const {return d_link->linkFun(mu);}
        const ArrayXd  linkInv(const ArrayXd& eta) const {return d_link->linkInv(eta);}
        const ArrayXd    muEta(const ArrayXd& eta) const {return d_link->muEta(eta);}
        const ArrayXd variance(const ArrayXd&  mu) const {return d_dist->variance(mu);}
        double             aic(const ArrayXd& y, const ArrayXd& n, const ArrayXd& mu,
                               const ArrayXd& wt, double dev) const {return d_dist->aic(y, n, mu, wt, dev);}
        double           theta() const {return d_dist->theta();}
        void          setTheta(const double& theta) {d_dist->setTheta(theta);}
        bool  hasFreeDispersion() const {return d_dist->hasFreeDispersion();}
        //@}
    };

}

#endif /* LME4_GLMFAMILY_H */