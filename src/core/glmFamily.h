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
//     d_variance, d_aic, d_linkFun, d_linkInv, d_muEta, d_rho) removed: the
//     R-callback constructors/paths cannot be ported through a C boundary.
//   - glmFamily's Rcpp::List constructor replaced by (family, link, theta)
//     strings; an unsupported family/link throws std::runtime_error, so the C
//     API reports "family/link not supported" (TRACK_Y1).
//   - base glmDist/glmLink methods throw instead of Rf_eval-ing an R closure;
//     so does base glmDist::hasFreeDispersion() (2.1-0 reads the R family's
//     $dispersion there, with a one-time warning, and keeps d_familyName,
//     d_hasDispersionField, d_dispersionField, d_warnedNoDispersion for it:
//     dropped, the base glmDist is never constructed here).

#ifndef LME4_GLMFAMILY_H
#define LME4_GLMFAMILY_H

#include <Eigen/Dense>
#include <string>

namespace glm {
    using Eigen::ArrayXd;

    class glmDist {
    public:
        glmDist() {}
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
        binomialDist() : glmDist() {}
        const ArrayXd variance(const ArrayXd&) const;
        const ArrayXd devResid(const ArrayXd&, const ArrayXd&, const ArrayXd&) const;
        double             aic(const ArrayXd&, const ArrayXd&, const ArrayXd&,
                               const ArrayXd&, double) const;
        bool  hasFreeDispersion() const {return false;}
    };

    class gammaDist : public glmDist {
    public:
        gammaDist() : glmDist() {}
        const ArrayXd variance(const ArrayXd&) const;
        const ArrayXd devResid(const ArrayXd&, const ArrayXd&, const ArrayXd&) const;
        double             aic(const ArrayXd&, const ArrayXd&, const ArrayXd&,
                               const ArrayXd&, double) const;
        bool  hasFreeDispersion() const {return true;}
    };

    class GaussianDist : public glmDist {
    public:
        GaussianDist() : glmDist() {}
        const ArrayXd variance(const ArrayXd&) const;
        const ArrayXd devResid(const ArrayXd&, const ArrayXd&, const ArrayXd&) const;
        double             aic(const ArrayXd&, const ArrayXd&, const ArrayXd&,
                               const ArrayXd&, double) const;
        bool  hasFreeDispersion() const {return true;}
    };

    class inverseGaussianDist : public glmDist {
    public:
        inverseGaussianDist() : glmDist() {}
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
        negativeBinomialDist(double theta) : glmDist(), d_theta(theta) {}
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
        PoissonDist() : glmDist() {}
        const ArrayXd variance(const ArrayXd&) const;
        const ArrayXd devResid(const ArrayXd&, const ArrayXd&, const ArrayXd&) const;
        double             aic(const ArrayXd&, const ArrayXd&, const ArrayXd&,
                               const ArrayXd&, double) const;
        bool  hasFreeDispersion() const {return false;}
    };

    class glmLink {
    public:
        glmLink() {}
        virtual ~glmLink() {}

        virtual const ArrayXd linkFun(const ArrayXd&) const;
        virtual const ArrayXd linkInv(const ArrayXd&) const;
        virtual const ArrayXd   muEta(const ArrayXd&) const;
    };

    class cauchitLink : public glmLink {
    public:
        cauchitLink() : glmLink() {}
        const ArrayXd linkFun(const ArrayXd&) const;
        const ArrayXd linkInv(const ArrayXd&) const;
        const ArrayXd   muEta(const ArrayXd&) const;
    };

    class cloglogLink : public glmLink {
    public:
        cloglogLink() : glmLink() {}
        const ArrayXd linkInv(const ArrayXd&) const;
        const ArrayXd   muEta(const ArrayXd&) const;
    };

    class identityLink : public glmLink {
    public:
        identityLink() : glmLink() {}
        const ArrayXd linkFun(const ArrayXd&) const;
        const ArrayXd linkInv(const ArrayXd&) const;
        const ArrayXd   muEta(const ArrayXd&) const;
    };

    class  inverseLink : public glmLink {
    public:
        inverseLink() : glmLink() {}
        const ArrayXd linkFun(const ArrayXd&) const;
        const ArrayXd linkInv(const ArrayXd&) const;
        const ArrayXd   muEta(const ArrayXd&) const;
    };

    class logLink : public glmLink {
    public:
        logLink() : glmLink() {}
        const ArrayXd linkFun(const ArrayXd&) const;
        const ArrayXd linkInv(const ArrayXd&) const;
        const ArrayXd   muEta(const ArrayXd&) const;
    };

    class logitLink : public glmLink {
    public:
        logitLink() : glmLink() {}
        const ArrayXd linkFun(const ArrayXd&) const;
        const ArrayXd linkInv(const ArrayXd&) const;
        const ArrayXd   muEta(const ArrayXd&) const;
    };

    class probitLink : public glmLink {
    public:
        probitLink() : glmLink() {}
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
        glmFamily(const std::string& family, const std::string& link, double theta = 0.);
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