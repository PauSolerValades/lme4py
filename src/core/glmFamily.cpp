//
// glmFamily.cpp: implementation of glmFamily and related classes using Eigen
//
// Copyright (C) 2011-2012 Douglas Bates, Martin Maechler and Ben Bolker
//
// This file is part of lme4.
//
// lme4python port of lme4 2.1-0 src/glmFamily.cpp (GPL >= 2; was 2.0-6 until
// Track M1: 2.1-0 only adds the $dispersion members of the R-list constructor,
// not ported, see glmFamily.h).
// Changes from upstream, and nothing else:
//   - Rcpp/R headers dropped; <Rmath.h> -> "Rmath.h" (src/compat, ported
//     nmath, D27), <R.h>/<Rinternals.h> gone. Rcpp::Rcout debug blocks that
//     would reference Rcpp removed (debug was 0, never taken).
//   - negativeBinomial's theta lookup (R environment) dropped: theta is an
//     argument; glmFamily's constructor takes family/link strings (upstream:
//     Rcpp::List) plus the closures (Track Q1).
//   - upstream's aic/devResid debug prints dropped (guarded by debug=0).
//   - Track Q1 (DESIGN D42): base glmLink::linkFun/linkInv/muEta and
//     glmDist::variance/devResid call the family's C callbacks (closures) where
//     upstream Rf_evals the R closure; glmFamily builds the base classes for a
//     name with no C++ class when callbacks are given (R: always, from the list).
//   - Errors (DESIGN E11): upstream's invalid_argument / runtime_error throws are
//     kept; where upstream evaluates R code (closures, base aic, $dispersion) a
//     failure is lme4::RError (errors.h), not a retryable runtime_error: R's error
//     longjmps past profilePhi's catch (std::runtime_error&). glmFamily's
//     constructor refuses an unsupported name with runtime_error (as upstream's
//     "glmFamily requires a list of (S3) class" check there).

#include "glmFamily.h"
#include "errors.h"
#include "Rmath.h"
#include <limits>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>

using Eigen::ArrayXd;
using std::log;
using std::exp;

namespace glm {
    /** Cumulative probability function of the complement of the Gumbel distribution
     *
     * (i.e. pgumbel(q,0.,1.,0) == 1 - pgumbel2(-q,0.,1.,0))
     *
     * @param q the quantile at which to evaluate the cumulative probability
     * @param loc location parameter
     * @param scale scale parameter
     * @param lower_tail when zero evaluate the complement of the cdf
     *
     * @return Cumulative probability value or its complement, according to the value of lower_tail
     */
    static inline double
    pgumbel2(const double& q, const double& loc, const double& scale, int lower_tail) {
        double qq = (q - loc) / scale;
        qq = -std::exp(qq);
        return lower_tail ? -expm1(qq) : std::exp(qq);
    }

    /**
     * density of the complement of the Gumbel distribution
     *
     * @param x numeric argument
     * @param loc location parameter
     * @param scale scale parameter
     * @param give_log should the logarithm of the density be returned
     *
     * @return density or its logarithm, according to the value of give_log
     */
    static inline double
    dgumbel2(const double& x, const double& loc, const double& scale, int give_log) {
        double xx = (x - loc) / scale;
        xx = xx - std::exp(xx) - std::log(scale);
        return give_log ? xx : std::exp(xx);
    }

    //@{ Templated scalar functors used in links, inverse links, etc.
    template <typename T>
    struct logN0 : public std::function<T(T)> {
        const T operator()(const T& x) const {return x ? std::log(x) : T();}
    };

    template <typename T>
    struct safemult : public std::function<T(T,T)> {
        const T operator()(const T& x, const T& y) const {return x ? (x*y) : T();}
    };

    static inline ArrayXd Y_log_Y(const ArrayXd& y, const ArrayXd& mu) {
        // return y * (y/mu).unaryExpr(logN0<double>());
        return y * (y/mu).unaryExpr(logN0<double>());
    }

    static inline double Y_log_Y(const double y, const double mu) {
        double v=(y/mu);  // BMB: could do this better if I understood templates
        return y * ( v ? std::log(v) : v );
    }

    template<typename T>
    struct Round : public std::function<T(T)> {
        const T operator()(const T& x) const {return nearbyint(x);}
    };

    template<typename T>
    struct x1mx : public std::function<T(T)> {
        const T operator() (const T& x) const {
            return T(std::max(std::numeric_limits<T>::epsilon(), x * (1 - x)));
        }
    };

    template<typename T>
    struct Lgamma : public std::function<T(T)> {
        const T operator() (const T& x) const {
            return lgamma(x);
        }
    };

    template<typename T>
    struct cauchitinv : public std::function<T(T)> {
        const T operator() (const T& x) const {
            return T(std::min(1.-std::numeric_limits<T>::epsilon(),
                              ::Rf_pcauchy(double(x), 0., 1., 1, 0)));
        }
    };

    template<typename T>
    struct cauchit : public std::function<T(T)> {
        const T operator() (const T& x) const {
            return T(::Rf_qcauchy(double(x), 0., 1., 1, 0));
        }
    };

    template<typename T>
    struct cauchitmueta : public std::function<T(T)> {
        const T operator() (const T& x) const {
            return T(::Rf_dcauchy(double(x), 0., 1., 0));
        }
    };

    // TODO: (re)consider clamping this (and the other inverse-link functions)
    // * warn on active clamp?
    // * clamp from both sides?
    // * intercept problems elsewhere?
    // * allow toggling of clamp activity by user?
    // (applies to logitmueta too)
    template<typename T>
    struct logitinv : public std::function<T(T)> {
        const T operator() (const T& x) const {
            return T(std::max(std::numeric_limits<T>::epsilon(),
                              std::min(1.-std::numeric_limits<T>::epsilon(),
                                       Rf_plogis(double(x), 0., 1., 1, 0))));
        }
    };

    template<typename T>
    struct logit : public std::function<T(T)> {
        const T operator() (const T& x) const {
            return T(::Rf_qlogis(double(x), 0., 1., 1, 0));
        }
    };

    template<typename T>
    struct logitmueta : public std::function<T(T)> {
        const T operator() (const T& x) const {
            return T(std::max(std::numeric_limits<T>::epsilon(),
                              Rf_dlogis(double(x), 0., 1., 0)));
        }
    };

    template<typename T>
    struct probitinv : public std::function<T(T)> {
        const T operator() (const T& x) const {
            return T(std::min(1.-std::numeric_limits<T>::epsilon(),
                              ::Rf_pnorm5(double(x), 0., 1., 1, 0)));
        }
    };

    template<typename T>
    struct probit : public std::function<T(T)> {
        const T operator() (const T& x) const {
            return T(::Rf_qnorm5(double(x), 0., 1., 1, 0));
        }
    };

    template<typename T>
    struct probitmueta : public std::function<T(T)> {
        const T operator() (const T& x) const {
            return T(::Rf_dnorm4(double(x), 0., 1., 0));
        }
    };

    template<typename T>
    struct clogloginv : public std::function<T(T)> {
        const T operator() (const T& x) const {
            return T(std::max(std::numeric_limits<T>::epsilon(),
                              std::min(1.-std::numeric_limits<T>::epsilon(),
                                       pgumbel2(double(x), 0., 1., 1))));
        }
    };

    template<typename T>
    struct cloglogmueta : public std::function<T(T)> {
        const T operator() (const T& x) const {
            return T(std::max(std::numeric_limits<T>::epsilon(),
                              dgumbel2(double(x), 0., 1., 0)));
        }
    };
    //@}

    template<typename T>
    struct boundexp : public std::function<T(T)> {
        const T operator() (const T& x) const {
            return T(std::max(std::numeric_limits<T>::epsilon(),
                              exp(double(x))));
        }
    };


    template<typename T>
    struct inverse : public std::function<T(T)> {
        const T operator() (const T& x) const {
          return T(std::max(std::numeric_limits<T>::epsilon(),
                            pow(double(x), -1)));
        }
    };


    //@{
    double                binomialDist::aic     (const ArrayXd& y, const ArrayXd& n, const ArrayXd& mu,
                                                 const ArrayXd& wt, double dev) const {
        ArrayXd    m((n > 1).any() ? n : wt);
        ArrayXd   yy((m * y).unaryExpr(Round<double>()));
        m = m.unaryExpr(Round<double>());
        double ans(0.);
        for (int i=0; i < mu.size(); ++i)
            ans += (m[i] <= 0. ? 0. : wt[i]/m[i]) * ::Rf_dbinom(yy[i], m[i], mu[i], true);
        return (-2. * ans);
    }
    const ArrayXd         binomialDist::devResid(const ArrayXd& y, const ArrayXd& mu, const ArrayXd& wt) const {
        return 2. * wt * (Y_log_Y(y, mu) + Y_log_Y(1. - y, 1. - mu));
    }
    const ArrayXd         binomialDist::variance(const ArrayXd& mu) const {return mu.unaryExpr(x1mx<double>());}
    //@}

    //@{
    double                   gammaDist::aic     (const ArrayXd& y, const ArrayXd& n, const ArrayXd& mu,
                                                 const ArrayXd& wt, double dev) const {
        double   nn(wt.sum());
        double disp(dev/nn);
        double   ans(0), invdisp(1./disp);
        for (int i = 0; i < mu.size(); ++i)
            ans += wt[i] * ::Rf_dgamma(y[i], invdisp, mu[i] * disp, true);
        return -2. * ans + 2.;
    }
    const ArrayXd            gammaDist::devResid(const ArrayXd& y, const ArrayXd& mu, const ArrayXd& wt) const {
        return -2. * wt * ((y/mu).unaryExpr(logN0<double>()) - (y - mu)/mu);
    }
    const ArrayXd            gammaDist::variance(const ArrayXd& mu) const {return mu.square();}
    //@}

    //@{
    double                GaussianDist::aic     (const ArrayXd& y, const ArrayXd& n, const ArrayXd& mu,
                                                 const ArrayXd& wt, double dev) const {
        double   nn(mu.size());
        return nn * (std::log(2. * M_PI * dev/nn) + 1.) + 2. - wt.log().sum();
    }
    const ArrayXd         GaussianDist::devResid(const ArrayXd& y, const ArrayXd& mu, const ArrayXd& wt) const {
        return wt * (y - mu).square();
    }
    const ArrayXd         GaussianDist::variance(const ArrayXd& mu) const {return ArrayXd::Ones(mu.size());}
    //@}

    //@{
    double         inverseGaussianDist::aic     (const ArrayXd& y, const ArrayXd& n, const ArrayXd& mu,
        const ArrayXd& wt, double dev) const {
        double wtsum(wt.sum());
        return wtsum * (std::log(dev/wtsum * 2. * M_PI) + 1.) + 3. * (y.log() * wt).sum() + 2.;
    }
    const ArrayXd  inverseGaussianDist::devResid(const ArrayXd& y, const ArrayXd& mu, const ArrayXd& wt) const {
        return wt * ((y - mu).square())/(y * mu.square());
    }
    const ArrayXd  inverseGaussianDist::variance(const ArrayXd& mu) const {return mu.cube();}
    //@}

    //@{
    double        negativeBinomialDist::aic     (const ArrayXd& y, const ArrayXd& n, const ArrayXd& mu,
                                                 const ArrayXd& wt, double dev) const {
        return 2. * (wt * (y + d_theta) * (mu + d_theta).log() -
                     y * mu.log() + (y + 1).unaryExpr(Lgamma<double>()) -
                     d_theta * std::log(d_theta) + lgamma(d_theta) -
                     (d_theta + y).unaryExpr(Lgamma<double>())).sum();
    }
    const ArrayXd negativeBinomialDist::devResid(const ArrayXd &y, const ArrayXd &mu, const ArrayXd &wt) const {
        return 2. * wt * (Y_log_Y(y, mu) - (y + d_theta) * ((y + d_theta)/(mu + d_theta)).log());
    }
    const ArrayXd negativeBinomialDist::variance(const ArrayXd &mu) const {
        return mu + mu.square()/d_theta;
    }
    //@}

    //@{
    double                 PoissonDist::aic     (const ArrayXd& y, const ArrayXd& n, const ArrayXd& mu,
                                                 const ArrayXd& wt, double dev) const {
        double ans(0.);
        for (int i = 0; i < mu.size(); ++i) ans += ::Rf_dpois(y[i], mu[i], true) * wt[i];
        return (-2. * ans);
    }
    const ArrayXd          PoissonDist::devResid(const ArrayXd& y, const ArrayXd& mu, const ArrayXd& wt) const {
        return 2. * wt * (y * (y/mu).unaryExpr(logN0<double>()) - (y - mu));
    }
    const ArrayXd          PoissonDist::variance(const ArrayXd& mu) const {return mu;}
    //@}

    //@{
    const ArrayXd  cauchitLink::linkFun(const ArrayXd&  mu) const {return  mu.unaryExpr(cauchit<double>());}
    const ArrayXd  cauchitLink::linkInv(const ArrayXd& eta) const {return eta.unaryExpr(cauchitinv<double>());}
    const ArrayXd  cauchitLink::muEta(  const ArrayXd& eta) const {return eta.unaryExpr(cauchitmueta<double>());}
    //@}

    //@{
    const ArrayXd      logLink::linkFun(const ArrayXd&  mu) const {return  mu.log();}
    const ArrayXd      logLink::linkInv(const ArrayXd& eta) const {return eta.unaryExpr(boundexp<double>());}
    const ArrayXd      logLink::muEta(  const ArrayXd& eta) const {return eta.unaryExpr(boundexp<double>());}
    //@}

    //@{
    const ArrayXd    logitLink::linkFun(const ArrayXd&  mu) const {return  mu.unaryExpr(logit<double>());}
    const ArrayXd    logitLink::linkInv(const ArrayXd& eta) const {return eta.unaryExpr(logitinv<double>());}
    const ArrayXd    logitLink::muEta(  const ArrayXd& eta) const {return eta.unaryExpr(logitmueta<double>());}
    //@}

    //@{
    const ArrayXd   probitLink::linkFun(const ArrayXd&  mu) const {return  mu.unaryExpr(probit<double>());}
    const ArrayXd   probitLink::linkInv(const ArrayXd& eta) const {return eta.unaryExpr(probitinv<double>());}
    const ArrayXd   probitLink::muEta(  const ArrayXd& eta) const {return eta.unaryExpr(probitmueta<double>());}
    //@}

    //@{
    const ArrayXd identityLink::linkFun(const ArrayXd&  mu) const {return  mu;}
    const ArrayXd identityLink::linkInv(const ArrayXd& eta) const {return eta;}
    const ArrayXd identityLink::muEta(  const ArrayXd& eta) const {return ArrayXd::Ones(eta.size());}
    //@}

    //@{
    const ArrayXd  inverseLink::linkFun(const ArrayXd&  mu) const {return mu.inverse();}
    const ArrayXd  inverseLink::linkInv(const ArrayXd& eta) const {return eta.inverse();}
    const ArrayXd  inverseLink::muEta(  const ArrayXd& eta) const {return -(eta.inverse().square());}
    //@}

    //@{
    const ArrayXd  cloglogLink::linkInv(const ArrayXd& eta) const {return eta.unaryExpr(clogloginv<double>());}
    const ArrayXd  cloglogLink::muEta(  const ArrayXd& eta) const {return eta.unaryExpr(cloglogmueta<double>());}
    //@}

    // Base methods: R evaluates the family's closure (Rf_eval); here the C
    // callback. No callback: fail loudly, as before Track Q1.
    // An error in R's closure longjmps past every C++ catch (e.g. profilePhi's
    // catch (std::runtime_error&) in external.cpp): lme4::RError, not a runtime_error.
    using lme4::RError;
    static ArrayXd callClosure(vecClosure f, void *env, const ArrayXd& x,
                               const char *what, const char *nm) {
        if (!f) throw std::invalid_argument(std::string(what) + " not supported");  // caller's family lacks it (E11: ValueError)
        ArrayXd res(x.size());
        if (f(env, x.data(), int(x.size()), res.data()) != 0)
            throw RError(std::string("family callback '") + nm + "' failed");
        return res;
    }
    const ArrayXd glmDist::variance(const ArrayXd& mu) const {
        return callClosure(d_cl.variance, d_cl.env, mu, "family", "variance");
    }
    const ArrayXd glmDist::devResid(const ArrayXd& y, const ArrayXd& mu, const ArrayXd& wt) const {
        if (!d_cl.dev_resids) throw std::invalid_argument("family not supported");
        ArrayXd res(mu.size());
        if (d_cl.dev_resids(d_cl.env, y.data(), mu.data(), wt.data(), int(mu.size()),
                            res.data()) != 0)
            throw RError("family callback 'dev.resids' failed");
        return res;
    }
    double glmDist::aic(const ArrayXd&, const ArrayXd&, const ArrayXd&,
                        const ArrayXd&, double) const {
        throw std::invalid_argument("family not supported");
    }
    const ArrayXd glmLink::linkFun(const ArrayXd& mu) const {
        return callClosure(d_cl.linkfun, d_cl.env, mu, "link", "linkfun");
    }
    const ArrayXd glmLink::linkInv(const ArrayXd& eta) const {
        return callClosure(d_cl.linkinv, d_cl.env, eta, "link", "linkinv");
    }
    const ArrayXd glmLink::muEta(const ArrayXd& eta) const {
        return callClosure(d_cl.mu_eta, d_cl.env, eta, "link", "mu.eta");
    }

    glmFamily::glmFamily(const std::string& family, const std::string& link, double theta,
                         const closures& cl)
        : d_family(family), d_linknam(link), d_dist(nullptr), d_link(nullptr) {
        if (d_linknam == "cauchit")  {d_link = new cauchitLink(cl);}
        else if (d_linknam == "cloglog")  {d_link = new cloglogLink(cl);}
        else if (d_linknam == "identity") {d_link = new identityLink(cl);}
        else if (d_linknam == "inverse")  {d_link = new inverseLink(cl);}
        else if (d_linknam == "log")      {d_link = new logLink(cl);}
        else if (d_linknam == "logit")    {d_link = new logitLink(cl);}
        else if (d_linknam == "probit")   {d_link = new probitLink(cl);}
        else if (cl.linkfun || cl.linkinv || cl.mu_eta) {d_link = new glmLink(cl);}
        else throw std::invalid_argument("link '" + d_linknam + "' not supported");

        if (d_family  == "binomial")         {d_dist = new binomialDist(cl);}
        else if (d_family  == "Gamma")            {d_dist = new gammaDist(cl);}
        else if (d_family  == "gaussian")         {d_dist = new GaussianDist(cl);}
        else if (d_family  == "inverse.gaussian") {d_dist = new inverseGaussianDist(cl);}
        else if (d_family.substr(0, 18) ==
                 "Negative Binomial(")        {d_dist = new negativeBinomialDist(cl, theta);}
        else if (d_family  == "poisson")          {d_dist = new PoissonDist(cl);}
        else if (cl.variance || cl.dev_resids)    {d_dist = new glmDist(cl);}
        else { delete d_link; d_link = nullptr;
               throw std::invalid_argument("family '" + d_family + "' not supported"); }
    }

    glmFamily::~glmFamily() {
        delete d_dist;
        delete d_link;
    }

    double glmDist::theta() const {
        throw std::invalid_argument("theta accessor applies only to negative binomial");
    }

    void   glmDist::setTheta(const double& theta) {
        throw std::invalid_argument("setTheta applies only to negative binomial");
    }

    bool   glmDist::hasFreeDispersion() const {
        throw std::invalid_argument("family not supported");
    }
}