// Acceptance test for the ported core (Track A), through the C interface only.
// R's sleepstudy construction arrays (init_pp_*, init_resp_*) -> merPredDCreate,
// lmer_Create, lmer_setREML (AllClass.R order) -> lmer_Deviance at theta_t0, then
// theta_hat (the order the fixture generator called R's devfun). After each call:
// deviance, ldL2 (rel <= 1e-12, ulps printed; target 0) and the mutated LamtUt
// buffer (exact x, i, p). After theta_hat: beta(1) vs R's fixef (rel <= 1e-12).
// Usage: test_sleepstudy_deviance <fixture dir> [perturb]
//   perturb: control run, y[0] and Zt.x[0] *= 1 + 1e-9 before Create; must FAIL.
#include "lme4_capi.h"
#include "fixture_io.h"
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>

static bool ok = true;

static int64_t ulps(double a, double b) {   // distance in representable doubles
    int64_t ia, ib;
    std::memcpy(&ia, &a, 8); std::memcpy(&ib, &b, 8);
    if (ia < 0) ia = INT64_MIN - ia;
    if (ib < 0) ib = INT64_MIN - ib;
    return ia > ib ? ia - ib : ib - ia;
}

static void cmp(const char *what, double ours, double r, double rtol = 1e-12) {
    double rel = std::fabs(ours - r) / std::fabs(r);
    bool good = rel <= rtol;
    std::printf("  %-12s ours=%.17g R=%.17g diff=%.3g rel=%.3g ulps=%" PRId64 " %s\n",
                what, ours, r, ours - r, rel, ulps(ours, r), good ? "ok" : "FAIL");
    ok &= good;
}

static void call(int status, const char *what) {
    if (status != LME4_OK) {
        std::printf("%s failed: status %d: %s\nFAIL\n", what, status, lme4_last_error());
        std::exit(1);
    }
}

// sparse dgCMatrix copy: the core writes values (and we keep the pattern alive)
struct Csc {
    std::vector<double> x; std::vector<int> i, p; int nrow, ncol;
    Csc(const Fixture &fx, const std::string &n)
        : x(fx.f8(n + ".x")), i(fx.i4(n + ".i")), p(fx.i4(n + ".p")),
          nrow((int) fx.dims.at(n)[0]), ncol((int) fx.dims.at(n)[1]) {}
    lme4_csc c() { return {x.data(), i.data(), p.data(), nrow, ncol, (int) x.size()}; }
};

// R's fixef from the YAML fixture (two known keys; values are %.17g)
static double yaml_value(const char *key) {
    std::ifstream in("tests/fixtures/lmer_sleepstudy_ml.yaml");
    std::string line;
    while (std::getline(in, line)) {
        size_t k = line.find(key);
        if (k != std::string::npos) return std::stod(line.substr(k + std::strlen(key)));
    }
    throw std::runtime_error(std::string("not in yaml: ") + key);
}

int main(int argc, char **argv) {
    Fixture fx(argc > 1 ? argv[1] : "tests/fixtures/sleepstudy_ml");
    bool perturb = argc > 2 && std::string(argv[2]) == "perturb";
    std::printf("lme4 C API version %d%s\n", lme4_capi_version(),
                perturb ? "  [CONTROL: y[0], Zt.x[0] perturbed by 1e-9 relative]" : "");

    // our own copies of every array R passes (the core mutates them)
    auto X = fx.f8("init_pp_X"), RZX = fx.f8("init_pp_RZX"), V = fx.f8("init_pp_V"),
         VtV = fx.f8("init_pp_VtV"), Utr = fx.f8("init_pp_Utr"), Vtr = fx.f8("init_pp_Vtr"),
         Xwts = fx.f8("init_pp_Xwts"), beta0 = fx.f8("init_pp_beta0"),
         delb = fx.f8("init_pp_delb"), delu = fx.f8("init_pp_delu"),
         theta = fx.f8("init_pp_theta"), u0 = fx.f8("init_pp_u0");
    auto Lind = fx.i4("init_pp_Lind");
    Csc Lambdat(fx, "init_pp_Lambdat"), LamtUt(fx, "init_pp_LamtUt"),
        Ut(fx, "init_pp_Ut"), Zt(fx, "init_pp_Zt");
    auto y = fx.f8("init_resp_y"), weights = fx.f8("init_resp_weights"),
         offset = fx.f8("init_resp_offset"), mu = fx.f8("init_resp_mu"),
         sqrtXwt = fx.f8("init_resp_sqrtXwt"), sqrtrwt = fx.f8("init_resp_sqrtrwt"),
         wtres = fx.f8("init_resp_wtres");
    int REML = fx.i4("init_resp_REML")[0];
    if (perturb) { y[0] *= 1 + 1e-9; Zt.x[0] *= 1 + 1e-9; }

    const int n = (int) fx.dims.at("init_pp_X")[0], p = (int) fx.dims.at("init_pp_X")[1];
    auto dv = [](std::vector<double> &v) { return lme4_dvec{v.data(), (int) v.size()}; };
    auto dm = [](std::vector<double> &v, int r, int c) { return lme4_dmat{v.data(), r, c}; };
    const int q = Zt.nrow;

    lme4_merPredD *pp = nullptr;
    call(lme4_merPredDCreate(dm(X, n, p), Lambdat.c(), LamtUt.c(),
                             lme4_ivec{Lind.data(), (int) Lind.size()}, dm(RZX, q, p),
                             Ut.c(), dv(Utr), dm(V, n, p), dm(VtV, p, p), dv(Vtr),
                             dv(Xwts), Zt.c(), dv(beta0), dv(delb), dv(delu),
                             dv(theta), dv(u0), &pp), "merPredDCreate");
    lme4_lmerResp *resp = nullptr;
    call(lme4_lmer_Create(dv(y), dv(weights), dv(offset), dv(mu), dv(sqrtXwt),
                          dv(sqrtrwt), dv(wtres), &resp), "lmer_Create");
    call(lme4_lmer_setREML(resp, REML), "lmer_setREML");

    for (const char *tag : {"t0", "hat"}) {
        std::string t(tag);
        auto th = fx.f8("theta_" + t);
        double dev, ldL2;
        call(lme4_lmer_Deviance(pp, resp, th.data(), (int) th.size(), &dev), "lmer_Deviance");
        call(lme4_merPredDldL2(pp, &ldL2), "merPredDldL2");
        std::printf("theta_%s = (%.17g, %.17g, %.17g)\n", tag, th[0], th[1], th[2]);
        cmp("deviance", dev, fx.f8("deviance_" + t)[0]);
        cmp("ldL2", ldL2, fx.f8("ldL2_" + t)[0]);
        // our LamtUt buffer, mutated in place by the core, vs R's pp$LamtUt
        Csc R(fx, "LamtUt_" + t);
        int xd = 0;
        for (size_t k = 0; k < R.x.size(); ++k) xd += std::memcmp(&LamtUt.x[k], &R.x[k], 8) != 0;
        bool same = LamtUt.x.size() == R.x.size() && xd == 0 && LamtUt.i == R.i && LamtUt.p == R.p;
        std::printf("  %-12s x: %d/%zu values differ (bitwise), i equal=%d, p equal=%d %s\n",
                    "LamtUt", xd, R.x.size(), (int) (LamtUt.i == R.i), (int) (LamtUt.p == R.p),
                    same ? "ok" : "FAIL");
        ok &= same;

        // consistency of the other getters (no R fixture for them): ML deviance
        // from wrss, sqrL, ldL2 (Laplace, REML = 0, unit weights) and mu = linPred(1)
        double wrss, sqrL, ldRX2;
        call(lme4_lm_wrss(resp, &wrss), "lm_wrss");
        call(lme4_merPredDsqrL(pp, 1., &sqrL), "merPredDsqrL");
        call(lme4_merPredDldRX2(pp, &ldRX2), "merPredDldRX2");
        double lnum = std::log(2. * M_PI * (wrss + sqrL));
        double dev2 = ldL2 - 0. + n * (1. + lnum - std::log((double) n));
        std::vector<double> lp(n), u(q), b(q);
        call(lme4_merPredDlinPred(pp, 1., lp.data()), "merPredDlinPred");
        call(lme4_merPredDu(pp, 1., u.data()), "merPredDu");
        call(lme4_merPredDb(pp, 1., b.data()), "merPredDb");
        double uu = 0; for (double v : u) uu += v * v;
        bool lp_eq = lp == mu;   // offset is 0: mu = offset + linPred(1), bitwise
        std::printf("  getters      wrss=%.17g sqrL=%.17g ldRX2=%.17g b[0..1]=(%.17g, %.17g)\n",
                    wrss, sqrL, ldRX2, b[0], b[1]);
        std::printf("  consistency  deviance from (ldL2, wrss, sqrL): ulps=%" PRId64
                    "; mu == linPred(1) bitwise=%d; |sqrL - sum(u^2)|/sqrL=%.3g\n",
                    ulps(dev2, dev), (int) lp_eq, std::fabs(sqrL - uu) / sqrL);
        ok &= ulps(dev2, dev) == 0 && lp_eq && std::fabs(sqrL - uu) <= 1e-14 * sqrL;
    }

    std::vector<double> beta(p);
    call(lme4_merPredDbeta(pp, 1., beta.data()), "merPredDbeta");
    std::printf("fixef after theta_hat (beta(fac = 1)) vs lmer_sleepstudy_ml.yaml:\n");
    cmp("(Intercept)", beta[0], yaml_value("\"(Intercept)\":"));
    cmp("Days", beta[1], yaml_value("Days:"));

    // error path: R's setTheta throws invalid_argument("theta size mismatch")
    double d;
    int st = lme4_lmer_Deviance(pp, resp, theta.data(), 2, &d);
    bool err_ok = st == LME4_ERR_ARGUMENT && std::string(lme4_last_error()) == "theta size mismatch";
    std::printf("error path: theta of length 2 -> status %d, \"%s\" %s\n", st, lme4_last_error(),
                err_ok ? "ok" : "FAIL");
    ok &= err_ok;

    // boundary validation (added in the C API, not in R): rejected before any write
    auto bad = [&](const char *what, std::vector<int> L, int rzx_rows, int p0) {
        lme4_merPredD *pb = nullptr;
        int s = lme4_merPredDCreate(dm(X, n, p), Lambdat.c(), LamtUt.c(),
                                    lme4_ivec{L.data(), (int) L.size()}, dm(RZX, rzx_rows, p),
                                    Ut.c(), dv(Utr), dm(V, n, p), dm(VtV, p, p), dv(Vtr),
                                    dv(Xwts), Zt.c(), dv(beta0), dv(delb), dv(delu),
                                    dv(theta), dv(u0), &pb);
        Zt.p[0] = p0;
        bool good = s == LME4_ERR_ARGUMENT && pb == nullptr;
        std::printf("error path: %s -> status %d, \"%s\" %s\n", what, s, lme4_last_error(),
                    good ? "ok" : "FAIL");
        ok &= good;
    };
    { auto L = Lind; L[5] = 4; bad("Lind[5] = 4 (> length(theta))", L, q, 0); }
    bad("RZX with q-1 rows", Lind, q - 1, 0);
    Zt.p[0] = 1; bad("Zt colptr[0] = 1", Lind, q, 0);

    lme4_merPredD_free(pp);
    lme4_lmerResp_free(resp);
    std::printf(ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 1;
}
