// lme4_capi.cpp — C interface (src/lme4_capi.h, DESIGN D6) over the ported core.
//
// lme4python port of the lmer/merPredD entries of lme4 2.0-6 src/external.cpp
// (GPL >= 2). Changes from upstream, and nothing else:
//   - SEXP/XPtr -> lme4_* structs and opaque handles; Rcpp::as<Map>(SEXP) ->
//     Eigen::Map over the struct's buffer (no copy, mutated in place as in R).
//   - BEGIN_RCPP/END_RCPP -> catch at the C boundary: status code and
//     lme4_last_error() (R: the exception message becomes an R error).
//   - Added (not in R): validation of the struct sizes/indices, see
//     docs/tracks/TRACK_A_NOTES.md (A2). R builds these arrays consistently in
//     its own code; a C caller can pass anything, and a mismatch would make the
//     core read/write out of bounds (Eigen asserts are off: -DNDEBUG).
//   - lmer_dev: verbatim except XPtr -> pointer.
//   - v5 (Track P): NelderMead_* entries of the CALLDEF table, verbatim switch /
//     setter calls (incl. upstream's NelderMead_setFtol_abs -> setFtol_rel);
//     Rf_asReal/asInteger/asLogical done by the caller.
//   - v10 (Track M1): lme4 2.1-0's glmer entries: glm_phi; glmerLaplace/glmerAGQ take
//     dispProfile, maxPhiIter, qEff (CALLDEF 9 / 10 args) and run profilePhi()
//     (PIRLS refresh, Gamma dispersion loop); internal_glmerWrkIter divides resDev by
//     phi; glmerAGQ: devcCol(..., phi) and Laplace() for the fit term. Verbatim.
//   - v11 (Track N1, DESIGN D39): merPredDCreate's validation accepts R's nlmer shapes
//     (N = nrow(X) a multiple of n = nrow(V); Ut, LamtUt q x n; Xwts of length N).
//     nls_Create/nls_Laplace/nls_updateMu and nlmerLaplace
//     with its static pwrss/nstepFac/prssUpdate, verbatim (Rprintf -> rprintf: std::cout, flushed);
//     R's model evaluation is the caller's callback (respModule.h nlsModel).
//   - Errors (DESIGN E11): lme4's classes are kept (src/core/errors.h): invalid_argument,
//     runtime_error (the only retryable one: profilePhi's catch), RcppStopped / RError
//     (fatal). guard() maps invalid_argument -> LME4_ERR_ARGUMENT, any other
//     std::exception -> LME4_ERR_RUNTIME.
//   - v12 (Track Q1, DESIGN D42): glm_Create/glmFamily_Create take the family's
//     closures as C callbacks (lme4_family_fns -> glm::closures, field by field).
//   - v7 (Track V, DESIGN E5): R's CHOLMOD error handler (lme4CholmodDecomposition.h).
//     guard() resets its messages per call; a CHOLMOD error becomes LME4_ERR_RUNTIME
//     with R's text (R: Rf_error), warnings stay readable via lme4_last_warning().
#include "lme4_capi.h"
#include "glmFamily.h"
#include "optimizer.h"
#include "predModule.h"
#include "respModule.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

using lme4::glmResp;
using lme4::lmerResp;
using lme4::merPredD;
using lme4::lmResp;
using lme4::nlsResp;
using glm::glmFamily;

struct lme4_merPredD : merPredD { using merPredD::merPredD; };
struct lme4_lmerResp : lmerResp { using lmerResp::lmerResp; };
struct lme4_glmResp : glmResp { using glmResp::glmResp; };
struct lme4_glmFamily : glmFamily { using glmFamily::glmFamily; };
struct lme4_nlsResp : nlsResp { using nlsResp::nlsResp; };
struct lme4_NelderMead : optimizer::Nelder_Mead { using optimizer::Nelder_Mead::Nelder_Mead; };

namespace {
    typedef Eigen::Map<Eigen::MatrixXd>              MMat;
    typedef Eigen::Map<Eigen::VectorXd>              MVec;
    typedef Eigen::Map<Eigen::VectorXi>              MiVec;
    typedef Eigen::Map<Eigen::SparseMatrix<double>>  MSp;

    thread_local std::string last_error;

    // BEGIN_RCPP / END_RCPP
    template <typename F> int guard(F f) {
        lme4::chm_pending() = lme4::chm_messages();
        try {
            f();
            lme4::chm_check();   // an unchecked CHOLMOD error: R would have stopped
            last_error.clear();
            return LME4_OK;
        } catch (const std::invalid_argument &e) {
            last_error = e.what(); return LME4_ERR_ARGUMENT;
        } catch (const std::exception &e) {
            last_error = e.what(); return LME4_ERR_RUNTIME;
        } catch (...) {
            last_error = "unknown C++ exception"; return LME4_ERR_INTERNAL;
        }
    }

    void need(bool ok, const std::string &what) {
        if (!ok) throw std::invalid_argument(what);
    }
    void chk(const lme4_dvec &v, long len, const char *nm) {
        need(v.len >= 0 && (v.x || v.len == 0), std::string(nm) + ": bad vector");
        if (len >= 0) need(v.len == len, std::string(nm) + ": length mismatch");
    }
    void chk(const lme4_dmat &m, long nr, long nc, const char *nm) {
        need(m.nrow >= 0 && m.ncol >= 0 && (m.x || (long) m.nrow * m.ncol == 0),
             std::string(nm) + ": bad matrix");
        need(m.nrow == nr && m.ncol == nc, std::string(nm) + ": dimension mismatch");
    }
    // A CSC that is safe to iterate: colptr monotone from 0 to nnz, rows in range.
    void chk(const lme4_csc &s, long nr, long nc, const char *nm) {
        std::string n(nm);
        need(s.nrow >= 0 && s.ncol >= 0 && s.nnz >= 0 && s.colptr &&
             (s.nnz == 0 || (s.values && s.rowind)), n + ": bad sparse matrix");
        need(s.nrow == nr && s.ncol == nc, n + ": dimension mismatch");
        need(s.colptr[0] == 0 && s.colptr[s.ncol] == s.nnz, n + ": bad colptr");
        for (int j = 0; j < s.ncol; ++j) {
            need(s.colptr[j] <= s.colptr[j + 1], n + ": bad colptr");
            for (int k = s.colptr[j]; k < s.colptr[j + 1]; ++k)
                need(s.rowind[k] >= 0 && s.rowind[k] < s.nrow &&
                     (k == s.colptr[j] || s.rowind[k - 1] < s.rowind[k]),
                     n + ": row indices out of range or not increasing");
        }
    }

    MMat  map(const lme4_dmat &m) { return MMat(m.x, m.nrow, m.ncol); }
    MVec  map(const lme4_dvec &v) { return MVec(v.x, v.len); }
    MiVec map(const lme4_ivec &v) { return MiVec(v.x, v.len); }
    MSp   map(const lme4_csc &s) {
        return MSp(s.nrow, s.ncol, s.nnz, s.colptr, s.rowind, s.values);
    }

    // external.cpp lmer_dev, verbatim (XPtr -> pointer)
    double lmer_dev(merPredD *ppt, lmerResp *rpt, const Eigen::VectorXd& theta) {
        int debug=0;
        double val;

        ppt->setTheta(theta);

        ppt->updateXwts(rpt->sqrtXwt());
        ppt->updateDecomp();
        rpt->updateMu(ppt->linPred(0.));
        ppt->updateRes(rpt->wtres());
        ppt->solve();
        rpt->updateMu(ppt->linPred(1.));
        val=rpt->Laplace(ppt->ldL2(), ppt->ldRX2(), ppt->sqrL(1.));
        if (debug) {
            std::cout.precision(10);
            std::cout << "lmer_dev: theta=" <<
                ppt->theta() << ", val=" << val << std::endl;
        }

        return val;
    }

    void need_ptr(const void *p) { need(p != nullptr, "NULL pointer argument"); }
}

extern "C" {

const char *lme4_last_error(void) { return last_error.c_str(); }
int lme4_capi_version(void) { return LME4_CAPI_VERSION; }
int lme4_last_warning_count(void) { return (int) lme4::chm_pending().warnings.size(); }
const char *lme4_last_warning(int i) {
    const std::vector<std::string>& w = lme4::chm_pending().warnings;
    return i >= 0 && i < (int) w.size() ? w[i].c_str() : nullptr;
}

int lme4_merPredDCreate(lme4_dmat X, lme4_csc Lambdat, lme4_csc LamtUt,
                        lme4_ivec Lind, lme4_dmat RZX, lme4_csc Ut,
                        lme4_dvec Utr, lme4_dmat V, lme4_dmat VtV,
                        lme4_dvec Vtr, lme4_dvec Xwts, lme4_csc Zt,
                        lme4_dvec beta0, lme4_dvec delb, lme4_dvec delu,
                        lme4_dvec theta, lme4_dvec u0,
                        lme4_merPredD **out) {
    return guard([&] {
        need_ptr(out);
        *out = nullptr;
        need(X.nrow >= 0 && X.ncol >= 0 && Zt.nrow >= 0 && V.nrow >= 0, "bad dimensions");
        // N = nrow(X); n = nrow(V) = the number of observations: n == N but for nlmer
        // (v11), where X stacks one block of n rows per parameter (N = n * s, R's
        // merPredD$new(n = ...)) and Ut, LamtUt are q x n.
        const long N = X.nrow, n = V.nrow, p = X.ncol, q = Zt.nrow;
        need(N == 0 || (n > 0 && N % n == 0), "V: nrow(V) must divide nrow(X)");
        chk(X, N, p, "X");
        chk(Zt, q, N, "Zt");
        chk(Ut, q, n, "Ut");
        chk(LamtUt, q, n, "LamtUt");
        chk(Lambdat, q, q, "Lambdat");
        chk(RZX, q, p, "RZX");
        chk(V, n, p, "V");
        chk(VtV, p, p, "VtV");
        chk(Utr, q, "Utr");  chk(Vtr, p, "Vtr");
        chk(Xwts, N, "Xwts");          // updateXwts multiplies Zt (q x N) by it
        chk(beta0, p, "beta0");  chk(delb, p, "delb");
        chk(delu, q, "delu");  chk(u0, q, "u0");
        chk(theta, -1, "theta");
        need(Lind.len >= 0 && (Lind.x || Lind.len == 0), "Lind: bad vector");
        for (int i = 0; i < Lind.len; ++i)   // R checks this in AllClass.R
            need(Lind.x[i] >= 1 && Lind.x[i] <= theta.len, "Lind: index out of range");
        *out = new lme4_merPredD(map(X), map(Lambdat), map(LamtUt), map(Lind),
                                 map(RZX), map(Ut), map(Utr), map(V), map(VtV),
                                 map(Vtr), map(Xwts), map(Zt), map(beta0),
                                 map(delb), map(delu), map(theta), map(u0));
    });
}

void lme4_merPredD_free(lme4_merPredD *pp) { delete pp; }

#define GETTER_VEC(NAME, CALL)                                          \
    int lme4_##NAME(lme4_merPredD *pp, double fac, double *out) {       \
        return guard([&] {                                              \
            need_ptr(pp); need_ptr(out);                                \
            Eigen::VectorXd v(pp->CALL(fac));                           \
            std::copy(v.data(), v.data() + v.size(), out);              \
        });                                                             \
    }
GETTER_VEC(merPredDbeta, beta)
GETTER_VEC(merPredDu, u)
GETTER_VEC(merPredDb, b)
GETTER_VEC(merPredDlinPred, linPred)
#undef GETTER_VEC

int lme4_merPredDsqrL(lme4_merPredD *pp, double fac, double *out) {
    return guard([&] { need_ptr(pp); need_ptr(out); *out = pp->sqrL(fac); });
}
int lme4_merPredDldL2(lme4_merPredD *pp, double *out) {
    return guard([&] { need_ptr(pp); need_ptr(out); *out = pp->ldL2(); });
}
int lme4_merPredDldRX2(lme4_merPredD *pp, double *out) {
    return guard([&] { need_ptr(pp); need_ptr(out); *out = pp->ldRX2(); });
}

// v4 (Track H): external.cpp merPredDRX / merPredDunsc (wrap(MatrixXd) -> R matrix,
// column-major, as Eigen's default storage).
#define GETTER_MAT(NAME, CALL)                                          \
    int lme4_##NAME(lme4_merPredD *pp, double *out) {                   \
        return guard([&] {                                              \
            need_ptr(pp); need_ptr(out);                                \
            Eigen::MatrixXd m(pp->CALL());                              \
            std::copy(m.data(), m.data() + m.size(), out);              \
        });                                                             \
    }
GETTER_MAT(merPredDRX, RX)
GETTER_MAT(merPredDunsc, unsc)
#undef GETTER_MAT

// v5 (Track N): external.cpp merPredDL (wrap(L()) -> R copies the factor with
// Matrix's CHF2M); here a view of the cholmod_factor, the caller copies.
int lme4_merPredDL(lme4_merPredD *pp, lme4_chmfactor *out) {
    return guard([&] {
        need_ptr(pp); need_ptr(out);
        const cholmod_factor *L = pp->L().factor();
        need(L != nullptr && L->itype == CHOLMOD_INT && L->xtype == CHOLMOD_REAL &&
             L->dtype == CHOLMOD_DOUBLE, "merPredDL: no numeric factor");
        lme4_chmfactor f = {};
        f.n = (int) L->n; f.minor = (int) L->minor; f.ordering = L->ordering;
        f.is_ll = L->is_ll; f.is_super = L->is_super; f.is_monotonic = L->is_monotonic;
        f.Perm = (const int *) L->Perm; f.ColCount = (const int *) L->ColCount;
        f.x = (const double *) L->x;
        if (L->is_super) {
            f.nsuper = (int) L->nsuper; f.ssize = (int) L->ssize; f.xsize = (int) L->xsize;
            f.maxcsize = (int) L->maxcsize; f.maxesize = (int) L->maxesize;
            f.super = (const int *) L->super; f.pi = (const int *) L->pi;
            f.px = (const int *) L->px; f.s = (const int *) L->s;
        } else {
            f.nzmax = (int) L->nzmax;
            f.p = (const int *) L->p; f.i = (const int *) L->i; f.nz = (const int *) L->nz;
            f.next = (const int *) L->next; f.prev = (const int *) L->prev;
        }
        *out = f;
    });
}

// v5 (Track N): external.cpp merPredDcondVar(ptr, rho); rho's fields as arrays
// (Rcpp::Environment -> arguments), the returned list concatenated into `out`.
// Added (A2): checks that every column condVar reads lies inside Lambdat.
int lme4_merPredDcondVar(lme4_merPredD *pp, int nf, const int *nlevs, const int *nctot,
                         const int *terms_p, const int *terms,
                         const int *offsets, int n_offsets, double *out) {
    return guard([&] {
        need_ptr(pp); need_ptr(out);
        need(nf >= 0 && (nf == 0 || (nlevs && nctot && terms_p && terms_p[0] == 0)),
             "condVar: bad factor arrays");
        need(n_offsets >= 0 && (offsets || n_offsets == 0), "condVar: bad offsets");
        const long q = pp->Lambdat().cols();
        std::vector<Eigen::VectorXi> trmlst(nf);
        for (int i = 0; i < nf; ++i) {
            const int nt = terms_p[i + 1] - terms_p[i];
            need(nt >= 0 && (terms || nt == 0), "condVar: bad terms");
            need(nlevs[i] >= 0 && nctot[i] >= 0, "condVar: bad nlevs/nctot");
            trmlst[i] = Eigen::Map<const Eigen::VectorXi>(terms + terms_p[i], nt);
            if (nt == 1) {
                const int t = terms[terms_p[i]];
                need(t >= 1 && t <= n_offsets && offsets[t - 1] >= 0 &&
                     offsets[t - 1] + (long) nlevs[i] * nctot[i] <= q,
                     "condVar: term outside Lambdat");
            }
        }
        std::vector<Eigen::VectorXd> ans(pp->condVar(
            trmlst, Eigen::Map<const Eigen::VectorXi>(nlevs, nf),
            Eigen::Map<const Eigen::VectorXi>(nctot, nf),
            Eigen::Map<const Eigen::VectorXi>(offsets, n_offsets)));
        for (const Eigen::VectorXd& a : ans) out = std::copy(a.data(), a.data() + a.size(), out);
    });
}

// v3: R's initializePtr methods (external.cpp merPredDsetTheta, ...UpdateXwts,
// ...UpdateDecomp, lm_updateMu). The core checks sizes (as in R); the boundary
// only checks pointers and, for xPenalty, its shape (A2).
int lme4_merPredDsetTheta(lme4_merPredD *pp, const double *theta, int n_theta) {
    return guard([&] {
        need_ptr(pp); need(n_theta >= 0 && (theta || n_theta == 0), "theta: bad vector");
        pp->setTheta(Eigen::Map<const Eigen::VectorXd>(theta, n_theta));
    });
}
int lme4_merPredDupdateXwts(lme4_merPredD *pp, const double *wts, int n_wts) {
    return guard([&] {
        need_ptr(pp); need(n_wts >= 0 && (wts || n_wts == 0), "wts: bad vector");
        pp->updateXwts(Eigen::Map<const Eigen::ArrayXd>(wts, n_wts));
    });
}
int lme4_merPredDupdateDecomp(lme4_merPredD *pp, const double *xPenalty, int nrow, int ncol) {
    return guard([&] {
        need_ptr(pp);
        if (!xPenalty) { pp->updateDecomp(NULL); return; }
        const long p = pp->beta0().size();
        need(nrow == p && ncol == p, "xPenalty: must be p x p");
        const Eigen::MatrixXd xp(Eigen::Map<const Eigen::MatrixXd>(xPenalty, nrow, ncol));
        pp->updateDecomp(&xp);
    });
}

int lme4_lmer_Create(lme4_dvec y, lme4_dvec weights, lme4_dvec offset,
                     lme4_dvec mu, lme4_dvec sqrtXwt, lme4_dvec sqrtrwt,
                     lme4_dvec wtres, lme4_lmerResp **out) {
    return guard([&] {
        need_ptr(out);
        *out = nullptr;
        chk(y, -1, "y");
        const long n = y.len;
        chk(weights, n, "weights"); chk(offset, n, "offset"); chk(mu, n, "mu");
        chk(sqrtXwt, n, "sqrtXwt"); chk(sqrtrwt, n, "sqrtrwt"); chk(wtres, n, "wtres");
        *out = new lme4_lmerResp(map(y), map(weights), map(offset), map(mu),
                                 map(sqrtXwt), map(sqrtrwt), map(wtres));
    });
}

void lme4_lmerResp_free(lme4_lmerResp *resp) { delete resp; }

int lme4_lmer_setREML(lme4_lmerResp *resp, int reml) {
    return guard([&] { need_ptr(resp); resp->setReml(reml); });
}

int lme4_lm_wrss(lme4_lmerResp *resp, double *out) {
    return guard([&] { need_ptr(resp); need_ptr(out); *out = resp->wrss(); });
}

int lme4_lm_updateMu(lme4_lmerResp *resp, const double *gamma, int n, double *out) {
    return guard([&] {
        need_ptr(resp); need_ptr(out); need(n >= 0 && (gamma || n == 0), "gamma: bad vector");
        *out = resp->updateMu(Eigen::Map<const Eigen::VectorXd>(gamma, n));
    });
}

int lme4_lmer_Deviance(lme4_merPredD *pp, lme4_lmerResp *resp,
                       const double *theta, int n_theta, double *out) {
    return guard([&] {
        need_ptr(pp); need_ptr(resp); need_ptr(out);
        need(n_theta >= 0 && (theta || n_theta == 0), "theta: bad vector");
        *out = lmer_dev(pp, resp, Eigen::Map<const Eigen::VectorXd>(theta, n_theta));
    });
}

// ---- v5: external.cpp NelderMead_* -------------------------------------------
int lme4_NelderMead_Create(lme4_dvec lb, lme4_dvec ub, lme4_dvec xstep0, lme4_dvec x,
                           lme4_dvec xtol, lme4_NelderMead **out) {
    return guard([&] {
        need_ptr(out);
        *out = nullptr;
        chk(x, -1, "x");
        chk(lb, x.len, "lb"); chk(ub, x.len, "ub"); chk(xstep0, x.len, "xstep0");
        chk(xtol, x.len, "xtol");      // the core reads xtol_abs[i] for i < n unchecked
        *out = new lme4_NelderMead(map(lb), map(ub), map(xstep0), map(x),
                                   optimizer::nl_stop(map(xtol)));
    });
}

void lme4_NelderMead_free(lme4_NelderMead *nm) { delete nm; }

int lme4_NelderMead_newf(lme4_NelderMead *nm, double f, int *status) {
    return guard([&] {
        need_ptr(nm); need_ptr(status);
        switch (nm->newf(f)) {
        case optimizer::nm_evals:         *status = -4; break;
        case optimizer::nm_forced:        *status = -3; break;
        case optimizer::nm_nofeasible:    *status = -2; break;
        case optimizer::nm_x0notfeasible: *status = -1; break;
        case optimizer::nm_active:        *status =  0; break;
        case optimizer::nm_minf_max:      *status =  1; break;
        case optimizer::nm_fcvg:          *status =  2; break;
        case optimizer::nm_xcvg:          *status =  3; break;
        }
    });
}

int lme4_NelderMead_setForce_stop(lme4_NelderMead *nm, int stp) {
    return guard([&] { need_ptr(nm); nm->setForce_stop(stp); });
}
int lme4_NelderMead_setFtol_abs(lme4_NelderMead *nm, double fta) {
    return guard([&] { need_ptr(nm); nm->setFtol_rel(fta); });   // sic (upstream)
}
int lme4_NelderMead_setFtol_rel(lme4_NelderMead *nm, double ftr) {
    return guard([&] { need_ptr(nm); nm->setFtol_rel(ftr); });
}
int lme4_NelderMead_setIprint(lme4_NelderMead *nm, int ip) {
    return guard([&] { need_ptr(nm); nm->set_Iprint(ip); });
}
int lme4_NelderMead_setMaxeval(lme4_NelderMead *nm, int mm) {
    return guard([&] { need_ptr(nm); nm->set_Maxeval(mm); });
}
int lme4_NelderMead_setMinf_max(lme4_NelderMead *nm, double mm) {
    return guard([&] { need_ptr(nm); nm->setMinf_max(mm); });
}
int lme4_NelderMead_value(lme4_NelderMead *nm, double *out) {
    return guard([&] { need_ptr(nm); need_ptr(out); *out = nm->value(); });
}
int lme4_NelderMead_xeval(lme4_NelderMead *nm, double *out) {
    return guard([&] {
        need_ptr(nm); need_ptr(out);
        const Eigen::VectorXd &v = nm->xeval();
        std::copy(v.data(), v.data() + v.size(), out);
    });
}
int lme4_NelderMead_xpos(lme4_NelderMead *nm, double *out) {
    return guard([&] {
        need_ptr(nm); need_ptr(out);
        const Eigen::VectorXd &v = nm->xpos();
        std::copy(v.data(), v.data() + v.size(), out);
    });
}

// ---- v8 (TRACK_Y1): external.cpp glm_*/glmFamily_*/glmerLaplace/glmerAGQ ----

// v12: R's family list closures (NULL fns = none)
static glm::closures closures_of(const lme4_family_fns *fns) {
    glm::closures cl;
    if (fns) {
        cl.linkfun = fns->linkfun; cl.linkinv = fns->linkinv; cl.mu_eta = fns->mu_eta;
        cl.variance = fns->variance; cl.dev_resids = fns->dev_resids; cl.env = fns->env;
    }
    return cl;
}

int lme4_glm_Create(const char *family, const char *link, double theta,
                    const lme4_family_fns *fns, lme4_dvec y, lme4_dvec weights, lme4_dvec offset,
                    lme4_dvec mu, lme4_dvec sqrtXwt, lme4_dvec sqrtrwt,
                    lme4_dvec wtres, lme4_dvec eta, lme4_dvec n,
                    lme4_glmResp **out) {
    return guard([&] {
        need_ptr(out); need_ptr(family); need_ptr(link);
        *out = nullptr;
        chk(y, -1, "y");
        const long nn = y.len;
        chk(weights, nn, "weights"); chk(offset, nn, "offset"); chk(mu, nn, "mu");
        chk(sqrtXwt, nn, "sqrtXwt"); chk(sqrtrwt, nn, "sqrtrwt"); chk(wtres, nn, "wtres");
        chk(eta, nn, "eta"); chk(n, nn, "n");
        *out = new lme4_glmResp(family, link, theta, map(y), map(weights), map(offset),
                                map(mu), map(sqrtXwt), map(sqrtrwt), map(wtres),
                                map(eta), map(n), closures_of(fns));
    });
}

void lme4_glmResp_free(lme4_glmResp *resp) { delete resp; }

#define GLM_ARR(NAME, CALL)                                             \
    int lme4_##NAME(lme4_glmResp *resp, double *out) {                  \
        return guard([&] {                                              \
            need_ptr(resp); need_ptr(out);                              \
            Eigen::ArrayXd a(resp->CALL());                             \
            std::copy(a.data(), a.data() + a.size(), out);              \
        });                                                             \
    }
GLM_ARR(glm_devResid, devResid)
GLM_ARR(glm_muEta, muEta)
GLM_ARR(glm_sqrtWrkWt, sqrtWrkWt)
GLM_ARR(glm_variance, variance)
GLM_ARR(glm_wrkResids, wrkResids)
GLM_ARR(glm_wrkResp, wrkResp)
GLM_ARR(glm_wtWrkResp, wtWrkResp)
#undef GLM_ARR

int lme4_glm_aic(lme4_glmResp *resp, double *out) {
    return guard([&] { need_ptr(resp); need_ptr(out); *out = resp->aic(); });
}
int lme4_glm_setN(lme4_glmResp *resp, const double *n, int n_len) {
    return guard([&] {
        need_ptr(resp); need(n_len >= 0 && (n || n_len == 0), "n: bad vector");
        resp->setN(Eigen::Map<const Eigen::VectorXd>(n, n_len));
    });
}
const char *lme4_glm_family(lme4_glmResp *resp) { return resp ? resp->family().c_str() : nullptr; }
const char *lme4_glm_link(lme4_glmResp *resp) { return resp ? resp->link().c_str() : nullptr; }
int lme4_glm_wrss(lme4_glmResp *resp, double *out) {
    return guard([&] { need_ptr(resp); need_ptr(out); *out = resp->wrss(); });
}

int lme4_glm_resDev(lme4_glmResp *resp, double *out) {
    return guard([&] { need_ptr(resp); need_ptr(out); *out = resp->resDev(); });
}
int lme4_glm_setTheta(lme4_glmResp *resp, double ntheta) {
    return guard([&] { need_ptr(resp); resp->setTheta(ntheta); });
}
int lme4_glm_theta(lme4_glmResp *resp, double *out) {
    return guard([&] { need_ptr(resp); need_ptr(out); *out = resp->theta(); });
}
int lme4_glm_updateWts(lme4_glmResp *resp, double *out) {
    return guard([&] { need_ptr(resp); need_ptr(out); *out = resp->updateWts(); });
}
int lme4_glm_Laplace(lme4_glmResp *resp, double ldL2, double ldRX2, double sqrL, double *out) {
    return guard([&] {
        need_ptr(resp); need_ptr(out);
        *out = resp->Laplace(ldL2, ldRX2, sqrL);
    });
}
int lme4_glm_updateMu(lme4_glmResp *resp, const double *gamma, int n, double *out) {
    return guard([&] {
        need_ptr(resp); need_ptr(out); need(n >= 0 && (gamma || n == 0), "gamma: bad vector");
        *out = resp->updateMu(Eigen::Map<const Eigen::VectorXd>(gamma, n));
    });
}
int lme4_glm_setOffset(lme4_glmResp *resp, const double *offset, int n) {
    return guard([&] {
        need_ptr(resp); need(n >= 0 && (offset || n == 0), "offset: bad vector");
        resp->setOffset(Eigen::Map<const Eigen::VectorXd>(offset, n));
    });
}
int lme4_glm_mu(lme4_glmResp *resp, double *out) {
    return guard([&] {
        need_ptr(resp); need_ptr(out);
        const Eigen::VectorXd &v = resp->mu();
        std::copy(v.data(), v.data() + v.size(), out);
    });
}
int lme4_glm_eta(lme4_glmResp *resp, double *out) {
    return guard([&] {
        need_ptr(resp); need_ptr(out);
        const Eigen::VectorXd &v = resp->eta();
        std::copy(v.data(), v.data() + v.size(), out);
    });
}

int lme4_glmFamily_Create(const char *family, const char *link, double theta,
                          const lme4_family_fns *fns, lme4_glmFamily **out) {
    return guard([&] {
        need_ptr(out); need_ptr(family); need_ptr(link);
        *out = nullptr;
        *out = new lme4_glmFamily(family, link, theta, closures_of(fns));
    });
}

void lme4_glmFamily_free(lme4_glmFamily *fam) { delete fam; }

#define GLMF_ARR(NAME, CALL)                                            \
    int lme4_##NAME(lme4_glmFamily *fam, const double *x, int n, double *out) { \
        return guard([&] {                                              \
            need_ptr(fam); need_ptr(out);                               \
            need(n >= 0 && (x || n == 0), "input: bad vector");         \
            Eigen::ArrayXd a(fam->CALL(Eigen::Map<const Eigen::ArrayXd>(x, n))); \
            std::copy(a.data(), a.data() + a.size(), out);              \
        });                                                             \
    }
GLMF_ARR(glmFamily_link, linkFun)
GLMF_ARR(glmFamily_linkInv, linkInv)
GLMF_ARR(glmFamily_muEta, muEta)
GLMF_ARR(glmFamily_variance, variance)
#undef GLMF_ARR

int lme4_glmFamily_devResid(lme4_glmFamily *fam, const double *y, const double *mu,
                            const double *wt, int n, double *out) {
    return guard([&] {
        need_ptr(fam); need_ptr(out);
        need(n >= 0 && ((y && mu && wt) || n == 0), "devResid: bad vectors");
        Eigen::ArrayXd a(fam->devResid(Eigen::Map<const Eigen::ArrayXd>(y, n),
                                       Eigen::Map<const Eigen::ArrayXd>(mu, n),
                                       Eigen::Map<const Eigen::ArrayXd>(wt, n)));
        std::copy(a.data(), a.data() + a.size(), out);
    });
}

int lme4_glmFamily_aic(lme4_glmFamily *fam, const double *y, const double *n,
                       const double *mu, const double *wt, int n_len,
                       double dev, double *out) {
    return guard([&] {
        need_ptr(fam); need_ptr(out);
        need(n_len >= 0 && ((y && n && mu && wt) || n_len == 0), "aic: bad vectors");
        *out = fam->aic(Eigen::Map<const Eigen::ArrayXd>(y, n_len),
                        Eigen::Map<const Eigen::ArrayXd>(n, n_len),
                        Eigen::Map<const Eigen::ArrayXd>(mu, n_len),
                        Eigen::Map<const Eigen::ArrayXd>(wt, n_len), dev);
    });
}

int lme4_glmFamily_setTheta(lme4_glmFamily *fam, double ntheta) {
    return guard([&] { need_ptr(fam); fam->setTheta(ntheta); });
}
int lme4_glmFamily_theta(lme4_glmFamily *fam, double *out) {
    return guard([&] { need_ptr(fam); need_ptr(out); *out = fam->theta(); });
}

// external.cpp pwrss/internal_glmerWrkIter, verbatim (debug Rcpp::Rcout dropped;
// pwrssUpdate's verbose prints restored by Track Q1).
static double internal_glmerWrkIter(merPredD *pp, glmResp *rp, bool uOnly) {
        pp->updateXwts(rp->sqrtWrkWt());
        pp->updateDecomp();
        pp->updateRes(rp->wtWrkResp());
        if (uOnly) pp->solveU();
        else pp->solve();
        rp->updateMu(pp->linPred(1.));
                                // deviance/data-fit term reweighted by
                                // 1/phi (phi==1 reproduces the original
                                // formula exactly); the ||u||^2 penalty
                                // (sqrL) is untouched -- see
                                // misc/README_Gamma_GLMMs.md
        return rp->resDev() / rp->phi() + pp->sqrL(1.);
}

static void pwrssUpdate(glmResp *rp, merPredD *pp, bool uOnly,
                        double tol, int maxit, int verbose) {
    double oldpdev = std::numeric_limits<double>::max();
    double pdev;
    int maxstephalfit = 20;
    bool   cvgd = false, verb = verbose > 2, moreverb = verbose > 10;
    // Track Q1: R's verbose prints restored (Rcpp::Rcout -> std::cout, same ostream
    // formatting; std::endl flushes as Rcout's does); debug (= 0) blocks still dropped.

    pdev = oldpdev; // define so debugging statements work on first step
    for (int i = 0; i < maxit; i++) {
        if (verb) std::cout << "*** pwrssUpdate step " << i << std::endl;
        Eigen::VectorXd   olddelu(pp->delu()), olddelb(pp->delb());
        pdev = internal_glmerWrkIter(pp, rp, uOnly);
        if (verb) {
            std::cout << "pdev=" << pdev <<
                "; delu_min: " << pp->delu().minCoeff() <<
                "; delu_max: " << pp->delu().maxCoeff() <<
                "; delb_min: " << pp->delb().minCoeff() <<
                "; delb_max: " << pp->delb().maxCoeff() <<
                std::endl;
        }
        if (std::abs((oldpdev - pdev) / pdev) < tol) {cvgd = true; break;}

        if (std::isnan(pdev) || (pdev > oldpdev)) {
            // PWRSS step led to _larger_ deviation, or nan; try step halving
            if (verb) std::cout << "\npwrssUpdate: Entering step halving loop" << std::endl;
            for (int k = 0; k < maxstephalfit &&
                     (std::isnan(pdev) || (pdev > oldpdev)); k++) {
                pp->setDelu((olddelu + pp->delu())/2.);
                if (!uOnly) pp->setDelb((olddelb + pp->delb())/2.);
                rp->updateMu(pp->linPred(1.));
                pdev = rp->resDev() + pp->sqrL(1.);
                if (moreverb) {
                    std::cout << "step-halving iteration " <<
                        k << ":  pdev=" << pdev <<
                        "; delu_min: " << pp->delu().minCoeff() <<
                        "; delu_max: " << pp->delu().maxCoeff() <<
                        "; delb_min: " << pp->delb().minCoeff() <<
                        "; delb_max: " << pp->delb().maxCoeff() <<
                        std::endl;
                }
            }
            if (std::isnan(pdev)) {
                throw std::runtime_error("PIRLS loop resulted in NaN value");
            }
            if ((pdev - oldpdev) > tol) {
                throw std::runtime_error("(maxstephalfit) PIRLS step-halvings failed to reduce deviance in pwrssUpdate");
            }
        } // step-halving
        oldpdev = pdev;
    } // pwrss loop
    if (!cvgd)
        throw std::runtime_error("pwrssUpdate did not converge in (maxit) iterations");
}

int lme4_pwrssUpdate(lme4_merPredD *pp, lme4_glmResp *rp, int uOnly,
                     double tol, int maxit, int verbose) {
    return guard([&] {
        need_ptr(pp); need_ptr(rp);
        pwrssUpdate(rp, pp, uOnly, tol, maxit, verbose);
    });
}

// external.cpp (2.1-0) profilePhi, verbatim (comments shortened): PIRLS, with a nested
// fixed-point loop on phi for free-dispersion families when dispProfile; then the
// factorization is rebuilt at the accepted mean. false: even the fallback failed.
static bool profilePhi(glmResp *rp, merPredD *pp, bool uOnly, double tol,
                        int maxit, int verb, bool dispProfile, int maxPhiIter,
                        double qEff) {
    if (rp->hasFreeDispersion() && dispProfile) {
        double phi = 1.;
        double lastGoodPhi = 1.;
        double n = rp->weights().sum();
        if (std::isfinite(qEff)) n -= qEff;
        double phiTol = 1e-8;
        for (int outer = 0; outer < maxPhiIter; ++outer) {
            rp->setPhi(phi);
            try {
                pwrssUpdate(rp, pp, uOnly, tol, maxit, verb);
            } catch (std::runtime_error&) {
                // discard delu/delb and retry once at the last phi that succeeded
                pp->setDelu(Eigen::VectorXd::Zero(pp->u0().size()));
                pp->setDelb(Eigen::VectorXd::Zero(pp->beta0().size()));
                rp->updateMu(pp->linPred(1.));
                phi = lastGoodPhi;
                rp->setPhi(phi);
                try {
                    pwrssUpdate(rp, pp, uOnly, tol, maxit, verb);
                } catch (std::runtime_error&) {
                    return false;   // caller reports a flat sentinel deviance
                }
                break;
            }
            double phiNew = rp->resDev() / n;
            bool cvgd = std::abs(phiNew - phi) / phi < phiTol;
            lastGoodPhi = phi;
            // damped update in log space
            phi = std::exp(0.9 * std::log(phi) + 0.1 * std::log(phiNew));
            if (cvgd) break;
        }
        rp->setPhi(phi);
    } else {
        // fixed-dispersion family (phi stays 1), or disp_method="old/buggy"
        pwrssUpdate(rp, pp, uOnly, tol, maxit, verb);
    }
    // PIRLS updates mu after forming the working factorization. Rebuild
    // it at the accepted mean and final phi before Laplace or AGQ uses it.
    pp->updateXwts(rp->sqrtWrkWt());
    pp->updateDecomp();
    return true;
}

int lme4_glmerLaplace(lme4_merPredD *pp, lme4_glmResp *rp, int nAGQ,
                      double tol, int maxit, int verbose,
                      int dispProfile, int maxPhiIter, double qEff, double *out) {
    return guard([&] {
        need_ptr(pp); need_ptr(rp); need_ptr(out);
        bool    uOnly(nAGQ);
        if (!profilePhi(rp, pp, uOnly, tol, maxit, verbose, dispProfile, maxPhiIter, qEff)) {
            *out = 1e10;
            return;
        }
        *out = rp->Laplace(pp->ldL2(), pp->ldRX2(), pp->sqrL(1.));
    });
}

int lme4_glm_phi(lme4_glmResp *resp, double *out) {
    return guard([&] { need_ptr(resp); need_ptr(out); *out = resp->phi(); });
}

static Eigen::ArrayXd devcCol(const Eigen::VectorXi& fac,
                              const Eigen::ArrayXd& u, const Eigen::ArrayXd& devRes,
                              double phi) {
    Eigen::ArrayXd ans(u.square());
    for (int i = 0; i < devRes.size(); ++i) ans[fac[i] - 1] += devRes[i] / phi;
    return ans;
}

static double sqrt2pi = std::sqrt(2. * M_PI);

int lme4_glmerAGQ(lme4_merPredD *pp, lme4_glmResp *rp, double tol, int maxit,
                  lme4_dmat GQmat, lme4_ivec fac, double verbose,
                  int dispProfile, int maxPhiIter, double qEff, double *out) {
    return guard([&] {
        need_ptr(pp); need_ptr(rp); need_ptr(out);
        const MiVec ff(map(fac));
        if (ff.size() != rp->mu().size())
            throw std::invalid_argument("size of fac must match dimension of response vector");

        if (!profilePhi(rp, pp, true, tol, maxit, (int) verbose, dispProfile, maxPhiIter, qEff)) {
            *out = 1e10;
            return;
        }
        double phi(rp->phi());

        const Eigen::ArrayXd devc0(devcCol(ff, pp->u(1.).array(), rp->devResid(), phi));
        const unsigned int q(pp->u0().size());
        if (pp->L().factor()->nzmax != (int) q)
            throw std::invalid_argument("AGQ only defined for a single scalar random-effects term");
        const Eigen::ArrayXd sd(Eigen::Map<const Eigen::ArrayXd>(
            (double*) pp->L().factor()->x, q).inverse());

        MMat GQm = map(GQmat);
        Eigen::ArrayXd mult(q);
        mult.setZero();
        for (int i = 0; i < GQm.rows(); ++i) {
            double zknot(GQm(i, 0));
            if (zknot == 0)
                mult += Eigen::ArrayXd::Constant(q, GQm(i, 1));
            else {
                pp->setU0(zknot * sd.matrix()); // to be added to current delu
                rp->updateMu(pp->linPred(1.));
                mult += (-0.5 * (devcCol(ff, pp->u(1.).array(), rp->devResid(), phi) - devc0) -
                         GQm(i, 2)).exp() * GQm(i, 1)/sqrt2pi;
            }
        }
        pp->setU0(Eigen::VectorXd::Zero(q)); // restore settings from pwrssUpdate
        rp->updateMu(pp->linPred(1.));
        // the density-based fit term of glmerLaplace (includes the phi-dependent
        // normalizing constant via aic()), not the bare deviance sum devc0.sum()
        *out = rp->Laplace(pp->ldL2(), 0., pp->sqrL(1.)) -
               2 * std::log(mult.prod());
    });
}

// --- v11 (Track N1): nlmer. external.cpp's static helpers, verbatim (Rprintf -> rprintf).
// R's Rprintf: printf formatting to the console, visible at once; here std::cout (fd 1,
// as Track P's Nelder_Mead lines), flushed per call.
static void rprintf(const char *fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    std::cout << buf << std::flush;
}

static inline double pwrss(lmResp *rp, merPredD *pp, double fac) {
    return rp->wrss() + (fac ? pp->sqrL(fac) : pp->u0().squaredNorm());
}

// called only from prssUpdate() :
static void nstepFac(nlsResp *rp, merPredD *pp, double prss0, int verb) {
    for (double fac = 1.; fac > 0.001; fac /= 2.) {
        double prss1 = rp->updateMu(pp->linPred(fac)) + pp->sqrL(fac);
        if (verb > 3)
            rprintf("   nstepFac(), fac=%6.4f, prss0-prss1=%10g\n",
                    fac, prss0 - prss1);
        if (prss1 < prss0) {
            pp->installPars(fac);
            return;
        }
    }
    throw std::runtime_error("step factor reduced below 0.001 without reducing pwrss");
}

static void prssUpdate(nlsResp *rp, merPredD *pp, int verb, bool uOnly,
                       double tol, int maxit) {
    bool cvgd(false);
    for (int it=0; it < maxit; ++it) {
        rp->updateMu(pp->linPred(0.));
        pp->updateXwts(rp->sqrtXwt());
        pp->updateDecomp();
        pp->updateRes(rp->wtres());
        double pwrs0(pwrss(rp, pp, 0.)),
            ccrit((uOnly ? pp->solveU() : pp->solve())/pwrs0);
        if (verb > 3)
            rprintf(" it=%d, pwrs0=%10g, ccrit=%10g, tol=%10g\n",
                    it, pwrs0, ccrit, tol);
        if (ccrit < tol) {
            cvgd = true;
            break;
        }
        nstepFac(rp, pp, pwrs0, verb);
    }
    if (!cvgd) throw std::runtime_error("prss{Update} failed to converge in 'maxit' iterations");
}

int lme4_nls_Create(lme4_dvec y, lme4_dvec weights, lme4_dvec offset, lme4_dvec mu,
                    lme4_dvec sqrtXwt, lme4_dvec sqrtrwt, lme4_dvec wtres, lme4_dvec gamma,
                    lme4_nlmod_fn model, void *env, int npar, lme4_nlsResp **out) {
    return guard([&] {
        need_ptr(out);
        *out = nullptr;
        need(model != nullptr, "model: NULL callback");
        need(npar >= 0, "npar: negative");
        chk(y, -1, "y");
        const long n = y.len, N = n * (long) npar;
        chk(weights, n, "weights");  chk(mu, n, "mu");
        chk(sqrtrwt, n, "sqrtrwt");  chk(wtres, n, "wtres");
        chk(offset, N, "offset");  chk(gamma, N, "gamma");  chk(sqrtXwt, N, "sqrtXwt");
        *out = new lme4_nlsResp(map(y), map(weights), map(offset), map(mu), map(sqrtXwt),
                                map(sqrtrwt), map(wtres), map(gamma),
                                (lme4::nlsModel) model, env, npar);
    });
}

void lme4_nlsResp_free(lme4_nlsResp *resp) { delete resp; }

int lme4_nls_Laplace(lme4_nlsResp *resp, double ldL2, double ldRX2, double sqrL, double *out) {
    return guard([&] { need_ptr(resp); need_ptr(out); *out = resp->Laplace(ldL2, ldRX2, sqrL); });
}

int lme4_nls_updateMu(lme4_nlsResp *resp, const double *gamma, int n, double *out) {
    return guard([&] {
        need_ptr(resp); need_ptr(out);
        need(n >= 0 && (gamma || n == 0), "gamma: bad vector");
        *out = resp->updateMu(Eigen::Map<const Eigen::VectorXd>(gamma, n));
    });
}

int lme4_nls_wrss(lme4_nlsResp *resp, double *out) {
    return guard([&] { need_ptr(resp); need_ptr(out); *out = resp->wrss(); });
}

int lme4_nlmerLaplace(lme4_merPredD *pp, lme4_nlsResp *rp,
                      const double *theta, int n_theta, const double *u0, int n_u0,
                      const double *beta0, int n_beta0, int verbose, int uOnly,
                      double tol, int maxit, double *out) {
    return guard([&] {
        need_ptr(pp); need_ptr(rp); need_ptr(out);
        need(n_theta >= 0 && (theta || n_theta == 0), "theta: bad vector");
        need(n_u0 >= 0 && (u0 || n_u0 == 0), "u0: bad vector");
        need(n_beta0 >= 0 && (beta0 || n_beta0 == 0), "beta0: bad vector");
        pp->setTheta(Eigen::Map<const Eigen::VectorXd>(theta, n_theta));
        pp->setU0   (Eigen::Map<const Eigen::VectorXd>(u0, n_u0));
        pp->setBeta0(Eigen::Map<const Eigen::VectorXd>(beta0, n_beta0));
        prssUpdate(rp, pp, verbose, uOnly, tol, maxit);
        *out = rp->Laplace(pp->ldL2(), pp->ldRX2(), pp->sqrL(1.));
    });
}

} // extern "C"
