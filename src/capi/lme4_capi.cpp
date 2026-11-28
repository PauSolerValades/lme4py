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
//   - v7 (Track V, DESIGN E5): R's CHOLMOD error handler (lme4CholmodDecomposition.h).
//     guard() resets its messages per call; a CHOLMOD error becomes LME4_ERR_RUNTIME
//     with R's text (R: Rf_error), warnings stay readable via lme4_last_warning().
#include "lme4_capi.h"
#include "optimizer.h"
#include "predModule.h"
#include "respModule.h"

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>

using lme4::lmerResp;
using lme4::merPredD;

struct lme4_merPredD : merPredD { using merPredD::merPredD; };
struct lme4_lmerResp : lmerResp { using lmerResp::lmerResp; };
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
        need(X.nrow >= 0 && X.ncol >= 0 && Zt.nrow >= 0, "bad dimensions");
        const long n = X.nrow, p = X.ncol, q = Zt.nrow;
        chk(X, n, p, "X");
        chk(Zt, q, n, "Zt");
        chk(Ut, q, n, "Ut");
        chk(LamtUt, q, n, "LamtUt");
        chk(Lambdat, q, q, "Lambdat");
        chk(RZX, q, p, "RZX");
        chk(V, n, p, "V");
        chk(VtV, p, p, "VtV");
        chk(Utr, q, "Utr");  chk(Vtr, p, "Vtr");
        chk(Xwts, -1, "Xwts");         // n, or longer for nlmer (updateXwts)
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

} // extern "C"
