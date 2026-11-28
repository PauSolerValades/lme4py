// Track V (E5): the core's CHOLMOD error handler (Matrix stubs.c behaviour) through the
// C API only, on R's sleepstudy construction arrays (tests/fixtures/sleepstudy_ml).
//  1. errors: CHOLMOD's allocator (SuiteSparse_config hooks, not lme4 code) fails at
//     its k-th allocation (only that one), k = 0, 1, ...: every failing call returns LME4_ERR_RUNTIME
//     with "CHOLMOD error 'out of memory' at file '<file>', line <n>" (R: Rf_error),
//     none crashes (before Track V: NULL dereference in solveInPlace); merPredDCreate
//     too (no handle). With the allocator restored the deviance is bitwise the same.
//     Control: the allocator that never fails gives status 0. Control (Track V notes):
//     the pre-Track-V core returns status 0 for k < 16 and segfaults at k = 16.
//  2. warnings: lmer_Deviance at theta = (0, 1e20, 1e20) -> status 0, exactly R's two
//     warnings (text from tests/fixtures/leftovers/cholmod_notposdef/cholmod.txt, R's
//     devfun at that theta); the next call starts with none (per-call channel).
//     (After it R's devfun and ours return NaN at every theta: L keeps the failure.)
// Usage: test_cholmod_handler <sleepstudy_ml dir> <cholmod_notposdef dir>
#include "lme4_capi.h"
#include "fixture_io.h"
extern "C" {
#include "SuiteSparse_config.h"
}
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <set>

static bool ok = true;
// budget = k: the k-th allocation from now fails, only that one (budget then drops to -1).
static long budget = -1;
static bool take() { return budget < 0 || budget-- > 0; }
static void *f_malloc(size_t n) { return take() ? std::malloc(n) : nullptr; }
static void *f_calloc(size_t n, size_t s) { return take() ? std::calloc(n, s) : nullptr; }
static void *f_realloc(void *p, size_t n) { return take() ? std::realloc(p, n) : nullptr; }

static void check(bool good, const char *what) {
    std::printf("  %-66s %s\n", what, good ? "ok" : "FAIL");
    ok &= good;
}

struct Csc {
    std::vector<double> x; std::vector<int> i, p; int nrow, ncol;
    Csc(const Fixture &fx, const std::string &n)
        : x(fx.f8(n + ".x")), i(fx.i4(n + ".i")), p(fx.i4(n + ".p")),
          nrow((int) fx.dims.at(n)[0]), ncol((int) fx.dims.at(n)[1]) {}
    lme4_csc c() { return {x.data(), i.data(), p.data(), nrow, ncol, (int) x.size()}; }
};

static std::string fact(const std::string &file, const std::string &key) {
    std::ifstream in(file);
    std::string line;
    while (std::getline(in, line))
        if (line.compare(0, key.size() + 1, key + "\t") == 0) return line.substr(key.size() + 1);
    throw std::runtime_error("no " + key + " in " + file);
}

int main(int argc, char **argv) {
    if (argc < 3) { std::printf("usage: %s <sleepstudy_ml> <cholmod_notposdef>\n", argv[0]); return 2; }
    Fixture fx(argv[1]);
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
    const int n = (int) fx.dims.at("init_pp_X")[0], p = (int) fx.dims.at("init_pp_X")[1];
    const int q = Zt.nrow;
    auto dv = [](std::vector<double> &v) { return lme4_dvec{v.data(), (int) v.size()}; };
    auto dm = [](std::vector<double> &v, int r, int c) { return lme4_dmat{v.data(), r, c}; };
    auto create = [&](lme4_merPredD **pp) {
        return lme4_merPredDCreate(dm(X, n, p), Lambdat.c(), LamtUt.c(),
                                   lme4_ivec{Lind.data(), (int) Lind.size()}, dm(RZX, q, p),
                                   Ut.c(), dv(Utr), dm(V, n, p), dm(VtV, p, p), dv(Vtr),
                                   dv(Xwts), Zt.c(), dv(beta0), dv(delb), dv(delu),
                                   dv(theta), dv(u0), pp);
    };
    SuiteSparse_config_malloc_func_set(f_malloc);
    SuiteSparse_config_calloc_func_set(f_calloc);
    SuiteSparse_config_realloc_func_set(f_realloc);

    lme4_merPredD *pp = nullptr;
    lme4_lmerResp *resp = nullptr;
    check(create(&pp) == LME4_OK && lme4_lmer_Create(dv(y), dv(weights), dv(offset), dv(mu),
              dv(sqrtXwt), dv(sqrtrwt), dv(wtres), &resp) == LME4_OK, "construction");
    auto th = fx.f8("theta_hat");
    double dev0, dev;
    check(lme4_lmer_Deviance(pp, resp, th.data(), 3, &dev0) == LME4_OK &&
          lme4_last_warning_count() == 0, "theta_hat: status 0, no warnings");

    std::printf("1. errors (CHOLMOD's k-th allocation fails):\n");
    const std::string pre = "CHOLMOD error 'out of memory' at file '";
    std::set<std::string> msgs;
    int st, fails = 0, k = 0;
    bool eok = true;
    for (;; ++k) {                       // until a budget large enough for the whole call
        budget = k;
        st = lme4_lmer_Deviance(pp, resp, th.data(), 3, &dev);
        budget = -1;
        if (st == LME4_OK) break;
        std::string m = lme4_last_error();
        ++fails; msgs.insert(m);
        eok &= st == LME4_ERR_RUNTIME && m.compare(0, pre.size(), pre) == 0;
    }
    for (const std::string &m : msgs) std::printf("    %s\n", m.c_str());
    check(fails > 0 && eok, "lmer_Deviance: every failure LME4_ERR_RUNTIME, R's text");
    std::printf("    (%d failing budgets; budget %d succeeds)\n", fails, k);
    check(dev == dev0, "budget large enough: deviance bitwise as before");
    check(lme4_lmer_Deviance(pp, resp, th.data(), 3, &dev) == LME4_OK && dev == dev0,
          "control: allocator never failing -> status 0, same deviance");
    std::string rerr = fact("tests/fixtures/cholmod_handler/oom/facts.txt", "error");
    std::printf("    R (genuine OOM, larger model): %s\n", rerr.c_str());
    check(msgs.count(rerr) == 1, "R's genuine OOM text is among ours (byte-equal)");

    std::printf("2. warnings (R's devfun at theta = (0, 1e20, 1e20)):\n");
    std::string rw = fact(std::string(argv[2]) + "/cholmod.txt", "warnings_2");
    std::string rw1 = rw.substr(0, rw.find('\t'));
    check(rw == rw1 + "\t" + rw1, "R warned twice, same text");
    double big[3] = {0, 1e20, 1e20};
    st = lme4_lmer_Deviance(pp, resp, big, 3, &dev);
    int nw = lme4_last_warning_count();
    for (int k = 0; k < nw; ++k) std::printf("    warning %d: %s\n", k, lme4_last_warning(k));
    check(st == LME4_OK && std::isnan(dev), "status 0, deviance NaN (as R)");
    check(nw == 2 && rw1 == lme4_last_warning(0) && rw1 == lme4_last_warning(1),
          "2 warnings, byte-equal to R's");
    check(lme4_last_warning(2) == nullptr && lme4_last_warning(-1) == nullptr, "out of range -> NULL");
    double ld;
    check(lme4_merPredDldL2(pp, &ld) == LME4_OK && lme4_last_warning_count() == 0,
          "next call (merPredDldL2): no warnings (per-call channel)");

    int cfails = 0;
    bool cok = true;
    std::string clast;
    for (k = 0;; ++k) {
        lme4_merPredD *p2 = reinterpret_cast<lme4_merPredD *>(1);
        budget = k;
        st = create(&p2);
        budget = -1;
        if (st == LME4_OK) { lme4_merPredD_free(p2); break; }
        ++cfails; clast = lme4_last_error();
        cok &= st == LME4_ERR_RUNTIME && p2 == nullptr &&
               std::string(lme4_last_error()).compare(0, pre.size(), pre) == 0;
    }
    std::printf("    merPredDCreate: %d failing budgets, last error: %s\n", cfails, clast.c_str());
    check(cfails > 0 && cok, "merPredDCreate: LME4_ERR_RUNTIME, R's text, no handle");

    lme4_merPredD_free(pp);
    lme4_lmerResp_free(resp);
    std::printf(ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 1;
}
