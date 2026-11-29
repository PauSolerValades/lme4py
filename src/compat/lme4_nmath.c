/*
 * lme4_nmath.c — standalone C ports of the R 4.5.3 nmath functions the ported
 * glmFamily.cpp (lme4 2.0-6) calls, exposed under their Rf_* names (Rmath.h).
 *
 * Ported from R 4.5.3 src/nmath/{plogis,qlogis,dlogis,pnorm,qnorm,dnorm,
 * pcauchy,qcauchy,dcauchy,dbinom,dpois,dgamma,stirlerr,bd0,gamma,lgamma,
 * lgammacor,chebyshev,pgamma}.c, preserving the exact operation order. Only the
 * R error/reporting plumbing is dropped: MATHLIB_WARNING -> silent, R headers ->
 * <math.h>/<float.h>. R is the oracle (docs/DESIGN.md D6/D27).
 *
 * The negative-argument branches of gammafn/lgammafn (reflection via sin(pi y))
 * are ported for completeness but untested: no supported family calls them.
 */
#include "Rmath.h"
#include <math.h>
#include <float.h>

#ifndef LME4_PI
#define LME4_PI       3.141592653589793238462643383279502884
#endif
#define M_LN2           0.693147180559945309417232121458176568
#define M_2PI           6.283185307179586476925286766559005768
#define M_LN_2PI        1.837877066409345483560659472811235280
#define M_LN_SQRT_2PI   0.918938533204672741780329736405617640
#define M_LN_SQRT_PId2  0.225791352644727432363097614947441
#define M_1_SQRT_2PI    0.398942280401432677939946059934381868
#define M_SQRT_2PI      2.506628274631000502415765284811045253
#define M_SQRT_32       5.656854249492380195206754896838792314
#define LME4_INF        (1.0/0.0)
#define LME4_NAN        (0.0/0.0)
#define R_FINITE(x)     isfinite(x)
#define ISNAN(x)        isnan(x)
#define R_forceint(x)   nearbyint(x)
#define R_nonint(x)     (fabs((x) - R_forceint(x)) > 1e-7 * fmax2(1., fabs(x)))
#define give_log log_p   /* as R's dpq.h: density fns name their flag log_p */
#define R_D__0  (give_log ? -LME4_INF : 0.)
#define R_D__1  (give_log ? 0. : 1.)
#define R_D_exp(x) (give_log ?  (x) : exp(x))
static double fmax2(double x, double y) { return x > y ? x : y; }
static double lme4_sinpi(double y) { return sin(LME4_PI * y); }

/* R's Rtanpi() from cospi.c: tan(pi x), exact at k/4, NaN at half-integers. */
static double lme4_tanpi(double x)
{
    if (ISNAN(x)) return x;
    if (!R_FINITE(x)) return LME4_NAN;
    x = fmod(x, 1.);
    if (x <= -0.5) x++; else if (x > 0.5) x--;
    return (x == 0.) ? 0. :
        ((x == 0.5) ? LME4_NAN :
         ((x == 0.25) ? 1. :
          ((x == -0.25) ? -1. : tan(LME4_PI * x))));
}
static double stirlerr(double n);   /* fwd: gammafn() needs it */
static double lme4_tanpi(double x);  /* fwd: qcauchy() needs it (R's Rtanpi) */

/* DPQ.h macros (lower_tail, log_p) */
static double R_D_val  (double x, int log_p) { return log_p ? log(x) : x; }
static double R_D_Clog (double p, int log_p) { return log_p ? log1p(-p) : (0.5 - p + 0.5); }
static double R_DT_qIv (double p, int lower_tail, int log_p) {
    return (log_p ? (lower_tail ? exp(p) : - expm1(p))
                  : (lower_tail ? p : (0.5 - p + 0.5)));
}
static double R_DT_CIv (double p, int lower_tail, int log_p) {
    return (log_p ? (lower_tail ? - expm1(p) : exp(p))
                  : (lower_tail ? (0.5 - p + 0.5) : p));
}
static double R_DT_0(int lower_tail, int log_p) {
    return lower_tail ? (log_p ? -LME4_INF : 0.) : (log_p ? 0. : 1.);
}
static double R_DT_1(int lower_tail, int log_p) {
    return lower_tail ? (log_p ? 0. : 1.) : (log_p ? -LME4_INF : 0.);
}

/* --- chebyshev.c --- */
double lme4_chebyshev_eval(double x, const double *a, const int n)
{
    double b0, b1, b2, twox;
    int i;
    if (n < 1 || n > 1000) return LME4_NAN;
    if (x < -1.1 || x > 1.1) return LME4_NAN;
    twox = x * 2;
    b2 = b1 = 0;
    b0 = 0;
    for (i = 1; i <= n; i++) {
        b2 = b1;
        b1 = b0;
        b0 = twox * b1 - b2 + a[n - i];
    }
    return (b0 - b2) * 0.5;
}

/* --- lgammacor.c --- */
static double lgammacor(double x)
{
    const double algmcs[15] = {
        +.1666389480451863247205729650822e+0, -.1384948176067563840732986059135e-4,
        +.9810825646924729426157171547487e-8, -.1809129475572494194263306266719e-10,
        +.6221098041892605227126015543416e-13, -.3399615005417721944303330599666e-15,
        +.2683181998482698748957538846666e-17, -.2868042435334643284144622399999e-19,
        +.3962837061046434803679306666666e-21, -.6831888753985766870111999999999e-23,
        +.1429227355942498147573333333333e-24, -.3547598158101070547199999999999e-26,
        +.1025680058010470912000000000000e-27, -.3401102254316748799999999999999e-29,
        +.1276642195630062933333333333333e-30
    };
    const int nalgm = 5;
    const double xbig = 94906265.62425156;
    if (x < 10) return LME4_NAN;
    else if (x < xbig) {
        double tmp = 10 / x;
        return lme4_chebyshev_eval(tmp * tmp * 2 - 1, algmcs, nalgm) / x;
    }
    return 1 / (x * 12);
}

/* --- gamma.c (positive + reflection) --- */
static double gammafn(double x)
{
    const double gamcs[42] = {
        +.8571195590989331421920062399942e-2, +.4415381324841006757191315771652e-2,
        +.5685043681599363378632664588789e-1, -.4219835396418560501012500186624e-2,
        +.1326808181212460220584006796352e-2, -.1893024529798880432523947023886e-3,
        +.3606925327441245256578082217225e-4, -.6056761904460864218485548290365e-5,
        +.1055829546302283344731823509093e-5, -.1811967365542384048291855891166e-6,
        +.3117724964715322277790254593169e-7, -.5354219639019687140874081024347e-8,
        +.9193275519859588946887786825940e-9, -.1577941280288339761767423273953e-9,
        +.2707980622934954543266540433089e-10, -.4646818653825730144081661058933e-11,
        +.7973350192007419656460767175359e-12, -.1368078209830916025799499172309e-12,
        +.2347319486563800657233471771688e-13, -.4027432614949066932766570534699e-14,
        +.6910051747372100912138336975257e-15, -.1185584500221992907052387126192e-15,
        +.2034148542496373955201026051932e-16, -.3490054341717405849274012949108e-17,
        +.5987993856485305567135051066026e-18, -.1027378057872228074490069778431e-18,
        +.1762702816060529824942759660748e-19, -.3024320653735306260958772112042e-20,
        +.5188914660218397839717833550506e-21, -.8902770842456576692449251601066e-22,
        +.1527474068493342602274596891306e-22, -.2620731256187362900257328332799e-23,
        +.4496464047830538670331046570666e-24, -.7714712731336877911703901525333e-25,
        +.1323635453126044036486572714666e-25, -.2270999412942928816702313813333e-26,
        +.3896418998003991449320816639999e-27, -.6685198115125953327792127999999e-28,
        +.1146998663140024384347613866666e-28, -.1967938586345134677295103999999e-29,
        +.3376448816585338090334890666666e-30, -.5793070335782135784625493333333e-31
    };
    const int ngam = 22;
    const double xmin = -170.5674972726612, xmax = 171.61447887182298;
    const double xsml = 2.2474362225598545e-308, dxrel = 1.490116119384765696e-8;
    int i;
    double y, value;
    (void) dxrel;
    if (ISNAN(x)) return x;
    if (x == 0 || (x < 0 && x == round(x))) return LME4_NAN;
    y = fabs(x);
    if (y <= 10) {
        int n = (int) x;
        if (x < 0) --n;
        y = x - n;
        --n;
        value = lme4_chebyshev_eval(y * 2 - 1, gamcs, ngam) + .9375;
        if (n == 0) return value;
        if (n < 0) {
            if (y < xsml) return (x > 0) ? LME4_INF : -LME4_INF;
            n = -n;
            for (i = 0; i < n; i++) value /= (x + i);
            return value;
        }
        for (i = 1; i <= n; i++) value *= (y + i);
        return value;
    } else {
        if (x > xmax) return LME4_INF;
        if (x < xmin) return 0.;
        if (y <= 50 && y == (int) y) {
            value = 1.;
            for (i = 2; i < y; i++) value *= i;
        } else {
            value = exp((y - 0.5) * log(y) - y + M_LN_SQRT_2PI +
                        ((2 * y == (int) 2 * y) ? stirlerr(y) : lgammacor(y)));
        }
        if (x > 0) return value;
        {
            double sinpiy = lme4_sinpi(y);
            if (sinpiy == 0) return LME4_INF;
            return -LME4_PI / (y * sinpiy * value);
        }
    }
}

/* --- lgamma.c --- */
static double lgammafn(double x)
{
    const double xmax = 2.5327372760800758e+305, dxrel = 1.490116119384765625e-8;
    double ans, y, sinpiy;
    if (ISNAN(x)) return x;
    if (x <= 0 && x == trunc(x)) return LME4_INF;
    y = fabs(x);
    if (y < 1e-306) return -log(y);
    if (y <= 10) return log(fabs(gammafn(x)));
    if (y > xmax) return LME4_INF;
    if (x > 0) {
        if (x > 1e17) return x * (log(x) - 1.);
        else if (x > 4934720.) return M_LN_SQRT_2PI + (x - 0.5) * log(x) - x;
        else return M_LN_SQRT_2PI + (x - 0.5) * log(x) - x + lgammacor(x);
    }
    sinpiy = fabs(lme4_sinpi(y));
    if (sinpiy == 0) return LME4_NAN;
    ans = M_LN_SQRT_PId2 + (x - 0.5) * log(y) - x - log(sinpiy) - lgammacor(y);
    (void) dxrel;
    return ans;
}

/* --- pgamma.c: logcf / log1pmx / lgamma1p --- */
static const double lme4_scalefactor =
    ((((4294967296.0 * 4294967296.0) * (4294967296.0 * 4294967296.0)) *
      ((4294967296.0 * 4294967296.0) * (4294967296.0 * 4294967296.0))) *
     (((4294967296.0 * 4294967296.0) * (4294967296.0 * 4294967296.0)) *
      ((4294967296.0 * 4294967296.0) * (4294967296.0 * 4294967296.0))));

static double logcf(double x, double i, double d, double eps)
{
    double c1 = 2 * d;
    double c2 = i + d;
    double c4 = c2 + d;
    double a1 = c2;
    double b1 = i * (c2 - i * x);
    double b2 = d * d * x;
    double a2 = c4 * c2 - b2;
    b2 = c4 * b1 - i * b2;
    while (fabs(a2 * b1 - a1 * b2) > fabs(eps * b1 * b2)) {
        double c3 = c2 * c2 * x;
        c2 += d; c4 += d;
        a1 = c4 * a2 - c3 * a1;
        b1 = c4 * b2 - c3 * b1;
        c3 = c1 * c1 * x;
        c1 += d; c4 += d;
        a2 = c4 * a1 - c3 * a2;
        b2 = c4 * b1 - c3 * b2;
        if (fabs(b2) > lme4_scalefactor) {
            a1 /= lme4_scalefactor; b1 /= lme4_scalefactor;
            a2 /= lme4_scalefactor; b2 /= lme4_scalefactor;
        } else if (fabs(b2) < 1 / lme4_scalefactor) {
            a1 *= lme4_scalefactor; b1 *= lme4_scalefactor;
            a2 *= lme4_scalefactor; b2 *= lme4_scalefactor;
        }
    }
    return a2 / b2;
}

static double log1pmx(double x)
{
    static const double minLog1Value = -0.79149064;
    if (x > 1 || x < minLog1Value) return log1p(x) - x;
    else {
        double r = x / (2 + x), y = r * r;
        if (fabs(x) < 1e-2) {
            const double two = 2;
            return r * ((((two / 9 * y + two / 7) * y + two / 5) * y +
                         two / 3) * y - x);
        } else {
            const double tol_logcf = 1e-14;
            return r * (2 * y * logcf(y, 3, 2, tol_logcf) - x);
        }
    }
}

static double lgamma1p(double a)
{
    if (fabs(a) >= 0.5) return lgammafn(a + 1);
    const double eulers_const = 0.5772156649015328606065120900824024;
    const int N = 40;
    const double coeffs[40] = {
        0.3224670334241132182362075833230126e-0, 0.6735230105319809513324605383715000e-1,
        0.2058080842778454787900092413529198e-1, 0.7385551028673985266273097291406834e-2,
        0.2890510330741523285752988298486755e-2, 0.1192753911703260977113935692828109e-2,
        0.5096695247430424223356548135815582e-3, 0.2231547584535793797614188036013401e-3,
        0.9945751278180853371459589003190170e-4, 0.4492623673813314170020750240635786e-4,
        0.2050721277567069155316650397830591e-4, 0.9439488275268395903987425104415055e-5,
        0.4374866789907487804181793223952411e-5, 0.2039215753801366236781900709670839e-5,
        0.9551412130407419832857179772951265e-6, 0.4492469198764566043294290331193655e-6,
        0.2120718480555466586923135901077628e-6, 0.1004322482396809960872083050053344e-6,
        0.4769810169363980565760193417246730e-7, 0.2271109460894316491031998116062124e-7,
        0.1083865921489695409107491757968159e-7, 0.5183475041970046655121248647057669e-8,
        0.2483674543802478317185008663991718e-8, 0.1192140140586091207442548202774640e-8,
        0.5731367241678862013330194857961011e-9, 0.2759522885124233145178149692816341e-9,
        0.1330476437424448948149715720858008e-9, 0.6422964563838100022082448087644648e-10,
        0.3104424774732227276239215783404066e-10, 0.1502138408075414217093301048780668e-10,
        0.7275974480239079662504549924814047e-11, 0.3527742476575915083615072228655483e-11,
        0.1711991790559617908601084114443031e-11, 0.8315385841420284819798357793954418e-12,
        0.4042200525289440065536008957032895e-12, 0.1966475631096616490411045679010286e-12,
        0.9573630387838555763782200936508615e-13, 0.4664076026428374224576492565974577e-13,
        0.2273736960065972320633279596737272e-13, 0.1109139947083452201658320007192334e-13
    };
    const double c = 0.2273736845824652515226821577978691e-12;
    const double tol_logcf = 1e-14;
    double lgam = c * logcf(-a / 2, N + 2, 1, tol_logcf);
    int i;
    for (i = N - 1; i >= 0; i--) lgam = coeffs[i] - a * lgam;
    return (a * lgam - eulers_const) * a - log1pmx(a);
}

/* --- stirlerr.c --- */
static double stirlerr(double n)
{
#define S0 0.083333333333333333333
#define S1 0.00277777777777777777778
#define S2 0.00079365079365079365079365
#define S3 0.000595238095238095238095238
#define S4 0.0008417508417508417508417508
#define S5 0.0019175269175269175269175262
#define S6 0.0064102564102564102564102561
#define S7 0.029550653594771241830065352
#define S8 0.17964437236883057316493850
#define S9 1.3924322169059011164274315
#define S10 13.402864044168391994478957
#define S11 156.84828462600201730636509
#define S12 2193.1033333333333333333333
#define S13 36108.771253724989357173269
#define S14 691472.26885131306710839498
#define S15 15238221.539407416192283370
#define S16 382900751.39141414141414141
    const double sferr_halves[31] = {
        0.0,
        0.1534264097200273452913848, 0.0810614667953272582196702,
        0.0548141210519176538961390, 0.0413406959554092940938221,
        0.03316287351993628748511048, 0.02767792568499833914878929,
        0.02374616365629749597132920, 0.02079067210376509311152277,
        0.01848845053267318523077934, 0.01664469118982119216319487,
        0.01513497322191737887351255, 0.01387612882307074799874573,
        0.01281046524292022692424986, 0.01189670994589177009505572,
        0.01110455975820691732662991, 0.010411265261972096497478567,
        0.009799416126158803298389475, 0.009255462182712732917728637,
        0.008768700134139385462952823, 0.008330563433362871256469318,
        0.007934114564314020547248100, 0.007573675487951840794972024,
        0.007244554301320383179543912, 0.006942840107209529865664152,
        0.006665247032707682442354394, 0.006408994188004207068439631,
        0.006171712263039457647532867, 0.005951370112758847735624416,
        0.005746216513010115682023589, 0.005554733551962801371038690
    };
    double nn;
    if (n <= 23.5) {
        nn = n + n;
        if (n <= 15. && (nn == (int) nn)) return sferr_halves[(int) nn];
        if (n <= 5.25) {
            if (n >= 1.) {
                double l_n = log(n);
                return lgamma(n) + n * (1 - l_n) + ldexp(l_n - M_LN_2PI, -1);
            } else
                return lgamma1p(n) - (n + 0.5) * log(n) + n - M_LN_SQRT_2PI;
        }
        nn = n * n;
        if (n > 12.8) return (S0-(S1-(S2-(S3-(S4-(S5 -S6/nn)/nn)/nn)/nn)/nn)/nn)/n;
        if (n > 12.3) return (S0-(S1-(S2-(S3-(S4-(S5-(S6 -S7/nn)/nn)/nn)/nn)/nn)/nn)/nn)/n;
        if (n >  8.9) return (S0-(S1-(S2-(S3-(S4-(S5-(S6-(S7 -S8/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/n;
        if (n >  7.3) return (S0-(S1-(S2-(S3-(S4-(S5-(S6-(S7-(S8-(S9-S10/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/n;
        if (n >  6.6) return (S0-(S1-(S2-(S3-(S4-(S5-(S6-(S7-(S8-(S9-(S10-(S11-S12/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/n;
        if (n >  6.1) return (S0-(S1-(S2-(S3-(S4-(S5-(S6-(S7-(S8-(S9-(S10-(S11-(S12-(S13-S14/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/n;
        return (S0-(S1-(S2-(S3-(S4-(S5-(S6-(S7-(S8-(S9-(S10-(S11-(S12-(S13-(S14-(S15-S16/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/n;
    } else {
        nn = n * n;
        if (n > 15.7e6) return S0/n;
        if (n > 6180) return (S0 -S1/nn)/n;
        if (n > 205)  return (S0-(S1 -S2/nn)/nn)/n;
        if (n > 86)   return (S0-(S1-(S2 -S3/nn)/nn)/nn)/n;
        if (n > 27)   return (S0-(S1-(S2-(S3 -S4/nn)/nn)/nn)/nn)/n;
        return (S0-(S1-(S2-(S3-(S4 -S5/nn)/nn)/nn)/nn)/nn)/n;
    }
#undef S0
#undef S1
#undef S2
#undef S3
#undef S4
#undef S5
#undef S6
#undef S7
#undef S8
#undef S9
#undef S10
#undef S11
#undef S12
#undef S13
#undef S14
#undef S15
#undef S16
}

/* --- bd0.c: ebd0 + Taylor bd0 ---
 * The bd0_scale table is R's, verbatim; extracted here from src/nmath/bd0.c. */
static const float bd0_scale[128 + 1][4] = {
	{ +0x1.62e430p-1, -0x1.05c610p-29, -0x1.950d88p-54, +0x1.d9cc02p-79 }, /* 128: log(2048/1024.) */
	{ +0x1.5ee02cp-1, -0x1.6dbe98p-25, -0x1.51e540p-50, +0x1.2bfa48p-74 }, /* 129: log(2032/1024.) */
	{ +0x1.5ad404p-1, +0x1.86b3e4p-26, +0x1.9f6534p-50, +0x1.54be04p-74 }, /* 130: log(2016/1024.) */
	{ +0x1.570124p-1, -0x1.9ed750p-25, -0x1.f37dd0p-51, +0x1.10b770p-77 }, /* 131: log(2001/1024.) */
	{ +0x1.5326e4p-1, -0x1.9b9874p-25, -0x1.378194p-49, +0x1.56feb2p-74 }, /* 132: log(1986/1024.) */
	{ +0x1.4f4528p-1, +0x1.aca70cp-28, +0x1.103e74p-53, +0x1.9c410ap-81 }, /* 133: log(1971/1024.) */
	{ +0x1.4b5bd8p-1, -0x1.6a91d8p-25, -0x1.8e43d0p-50, -0x1.afba9ep-77 }, /* 134: log(1956/1024.) */
	{ +0x1.47ae54p-1, -0x1.abb51cp-25, +0x1.19b798p-51, +0x1.45e09cp-76 }, /* 135: log(1942/1024.) */
	{ +0x1.43fa00p-1, -0x1.d06318p-25, -0x1.8858d8p-49, -0x1.1927c4p-75 }, /* 136: log(1928/1024.) */
	{ +0x1.3ffa40p-1, +0x1.1a427cp-25, +0x1.151640p-53, -0x1.4f5606p-77 }, /* 137: log(1913/1024.) */
	{ +0x1.3c7c80p-1, -0x1.19bf48p-34, +0x1.05fc94p-58, -0x1.c096fcp-82 }, /* 138: log(1900/1024.) */
	{ +0x1.38b320p-1, +0x1.6b5778p-25, +0x1.be38d0p-50, -0x1.075e96p-74 }, /* 139: log(1886/1024.) */
	{ +0x1.34e288p-1, +0x1.d9ce1cp-25, +0x1.316eb8p-49, +0x1.2d885cp-73 }, /* 140: log(1872/1024.) */
	{ +0x1.315124p-1, +0x1.c2fc60p-29, -0x1.4396fcp-53, +0x1.acf376p-78 }, /* 141: log(1859/1024.) */
	{ +0x1.2db954p-1, +0x1.720de4p-25, -0x1.d39b04p-49, -0x1.f11176p-76 }, /* 142: log(1846/1024.) */
	{ +0x1.2a1b08p-1, -0x1.562494p-25, +0x1.a7863cp-49, +0x1.85dd64p-73 }, /* 143: log(1833/1024.) */
	{ +0x1.267620p-1, +0x1.3430e0p-29, -0x1.96a958p-56, +0x1.f8e636p-82 }, /* 144: log(1820/1024.) */
	{ +0x1.23130cp-1, +0x1.7bebf4p-25, +0x1.416f1cp-52, -0x1.78dd36p-77 }, /* 145: log(1808/1024.) */
	{ +0x1.1faa34p-1, +0x1.70e128p-26, +0x1.81817cp-50, -0x1.c2179cp-76 }, /* 146: log(1796/1024.) */
	{ +0x1.1bf204p-1, +0x1.3a9620p-28, +0x1.2f94c0p-52, +0x1.9096c0p-76 }, /* 147: log(1783/1024.) */
	{ +0x1.187ce4p-1, -0x1.077870p-27, +0x1.655a80p-51, +0x1.eaafd6p-78 }, /* 148: log(1771/1024.) */
	{ +0x1.1501c0p-1, -0x1.406cacp-25, -0x1.e72290p-49, +0x1.5dd800p-73 }, /* 149: log(1759/1024.) */
	{ +0x1.11cb80p-1, +0x1.787cd0p-25, -0x1.efdc78p-51, -0x1.5380cep-77 }, /* 150: log(1748/1024.) */
	{ +0x1.0e4498p-1, +0x1.747324p-27, -0x1.024548p-51, +0x1.77a5a6p-75 }, /* 151: log(1736/1024.) */
	{ +0x1.0b036cp-1, +0x1.690c74p-25, +0x1.5d0cc4p-50, -0x1.c0e23cp-76 }, /* 152: log(1725/1024.) */
	{ +0x1.077070p-1, -0x1.a769bcp-27, +0x1.452234p-52, +0x1.6ba668p-76 }, /* 153: log(1713/1024.) */
	{ +0x1.04240cp-1, -0x1.a686acp-27, -0x1.ef46b0p-52, -0x1.5ce10cp-76 }, /* 154: log(1702/1024.) */
	{ +0x1.00d22cp-1, +0x1.fc0e10p-25, +0x1.6ee034p-50, -0x1.19a2ccp-74 }, /* 155: log(1691/1024.) */
	{ +0x1.faf588p-2, +0x1.ef1e64p-27, -0x1.26504cp-54, -0x1.b15792p-82 }, /* 156: log(1680/1024.) */
	{ +0x1.f4d87cp-2, +0x1.d7b980p-26, -0x1.a114d8p-50, +0x1.9758c6p-75 }, /* 157: log(1670/1024.) */
	{ +0x1.ee1414p-2, +0x1.2ec060p-26, +0x1.dc00fcp-52, +0x1.f8833cp-76 }, /* 158: log(1659/1024.) */
	{ +0x1.e7e32cp-2, -0x1.ac796cp-27, -0x1.a68818p-54, +0x1.235d02p-78 }, /* 159: log(1649/1024.) */
	{ +0x1.e108a0p-2, -0x1.768ba4p-28, -0x1.f050a8p-52, +0x1.00d632p-82 }, /* 160: log(1638/1024.) */
	{ +0x1.dac354p-2, -0x1.d3a6acp-30, +0x1.18734cp-57, -0x1.f97902p-83 }, /* 161: log(1628/1024.) */
	{ +0x1.d47424p-2, +0x1.7dbbacp-31, -0x1.d5ada4p-56, +0x1.56fcaap-81 }, /* 162: log(1618/1024.) */
	{ +0x1.ce1af0p-2, +0x1.70be7cp-27, +0x1.6f6fa4p-51, +0x1.7955a2p-75 }, /* 163: log(1608/1024.) */
	{ +0x1.c7b798p-2, +0x1.ec36ecp-26, -0x1.07e294p-50, -0x1.ca183cp-75 }, /* 164: log(1598/1024.) */
	{ +0x1.c1ef04p-2, +0x1.c1dfd4p-26, +0x1.888eecp-50, -0x1.fd6b86p-75 }, /* 165: log(1589/1024.) */
	{ +0x1.bb7810p-2, +0x1.478bfcp-26, +0x1.245b8cp-50, +0x1.ea9d52p-74 }, /* 166: log(1579/1024.) */
	{ +0x1.b59da0p-2, -0x1.882b08p-27, +0x1.31573cp-53, -0x1.8c249ap-77 }, /* 167: log(1570/1024.) */
	{ +0x1.af1294p-2, -0x1.b710f4p-27, +0x1.622670p-51, +0x1.128578p-76 }, /* 168: log(1560/1024.) */
	{ +0x1.a925d4p-2, -0x1.0ae750p-27, +0x1.574ed4p-51, +0x1.084996p-75 }, /* 169: log(1551/1024.) */
	{ +0x1.a33040p-2, +0x1.027d30p-29, +0x1.b9a550p-53, -0x1.b2e38ap-78 }, /* 170: log(1542/1024.) */
	{ +0x1.9d31c0p-2, -0x1.5ec12cp-26, -0x1.5245e0p-52, +0x1.2522d0p-79 }, /* 171: log(1533/1024.) */
	{ +0x1.972a34p-2, +0x1.135158p-30, +0x1.a5c09cp-56, +0x1.24b70ep-80 }, /* 172: log(1524/1024.) */
	{ +0x1.911984p-2, +0x1.0995d4p-26, +0x1.3bfb5cp-50, +0x1.2c9dd6p-75 }, /* 173: log(1515/1024.) */
	{ +0x1.8bad98p-2, -0x1.1d6144p-29, +0x1.5b9208p-53, +0x1.1ec158p-77 }, /* 174: log(1507/1024.) */
	{ +0x1.858b58p-2, -0x1.1b4678p-27, +0x1.56cab4p-53, -0x1.2fdc0cp-78 }, /* 175: log(1498/1024.) */
	{ +0x1.7f5fa0p-2, +0x1.3aaf48p-27, +0x1.461964p-51, +0x1.4ae476p-75 }, /* 176: log(1489/1024.) */
	{ +0x1.79db68p-2, -0x1.7e5054p-26, +0x1.673750p-51, -0x1.a11f7ap-76 }, /* 177: log(1481/1024.) */
	{ +0x1.744f88p-2, -0x1.cc0e18p-26, -0x1.1e9d18p-50, -0x1.6c06bcp-78 }, /* 178: log(1473/1024.) */
	{ +0x1.6e08ecp-2, -0x1.5d45e0p-26, -0x1.c73ec8p-50, +0x1.318d72p-74 }, /* 179: log(1464/1024.) */
	{ +0x1.686c80p-2, +0x1.e9b14cp-26, -0x1.13bbd4p-50, -0x1.efeb1cp-78 }, /* 180: log(1456/1024.) */
	{ +0x1.62c830p-2, -0x1.a8c70cp-27, -0x1.5a1214p-51, -0x1.bab3fcp-79 }, /* 181: log(1448/1024.) */
	{ +0x1.5d1bdcp-2, -0x1.4fec6cp-31, +0x1.423638p-56, +0x1.ee3feep-83 }, /* 182: log(1440/1024.) */
	{ +0x1.576770p-2, +0x1.7455a8p-26, -0x1.3ab654p-50, -0x1.26be4cp-75 }, /* 183: log(1432/1024.) */
	{ +0x1.5262e0p-2, -0x1.146778p-26, -0x1.b9f708p-52, -0x1.294018p-77 }, /* 184: log(1425/1024.) */
	{ +0x1.4c9f08p-2, +0x1.e152c4p-26, -0x1.dde710p-53, +0x1.fd2208p-77 }, /* 185: log(1417/1024.) */
	{ +0x1.46d2d8p-2, +0x1.c28058p-26, -0x1.936284p-50, +0x1.9fdd68p-74 }, /* 186: log(1409/1024.) */
	{ +0x1.41b940p-2, +0x1.cce0c0p-26, -0x1.1a4050p-50, +0x1.bc0376p-76 }, /* 187: log(1402/1024.) */
	{ +0x1.3bdd24p-2, +0x1.d6296cp-27, +0x1.425b48p-51, -0x1.cddb2cp-77 }, /* 188: log(1394/1024.) */
	{ +0x1.36b578p-2, -0x1.287ddcp-27, -0x1.2d0f4cp-51, +0x1.38447ep-75 }, /* 189: log(1387/1024.) */
	{ +0x1.31871cp-2, +0x1.2a8830p-27, +0x1.3eae54p-52, -0x1.898136p-77 }, /* 190: log(1380/1024.) */
	{ +0x1.2b9304p-2, -0x1.51d8b8p-28, +0x1.27694cp-52, -0x1.fd852ap-76 }, /* 191: log(1372/1024.) */
	{ +0x1.265620p-2, -0x1.d98f3cp-27, +0x1.a44338p-51, -0x1.56e85ep-78 }, /* 192: log(1365/1024.) */
	{ +0x1.211254p-2, +0x1.986160p-26, +0x1.73c5d0p-51, +0x1.4a861ep-75 }, /* 193: log(1358/1024.) */
	{ +0x1.1bc794p-2, +0x1.fa3918p-27, +0x1.879c5cp-51, +0x1.16107cp-78 }, /* 194: log(1351/1024.) */
	{ +0x1.1675ccp-2, -0x1.4545a0p-26, +0x1.c07398p-51, +0x1.f55c42p-76 }, /* 195: log(1344/1024.) */
	{ +0x1.111ce4p-2, +0x1.f72670p-37, -0x1.b84b5cp-61, +0x1.a4a4dcp-85 }, /* 196: log(1337/1024.) */
	{ +0x1.0c81d4p-2, +0x1.0c150cp-27, +0x1.218600p-51, -0x1.d17312p-76 }, /* 197: log(1331/1024.) */
	{ +0x1.071b84p-2, +0x1.fcd590p-26, +0x1.a3a2e0p-51, +0x1.fe5ef8p-76 }, /* 198: log(1324/1024.) */
	{ +0x1.01ade4p-2, -0x1.bb1844p-28, +0x1.db3cccp-52, +0x1.1f56fcp-77 }, /* 199: log(1317/1024.) */
	{ +0x1.fa01c4p-3, -0x1.12a0d0p-29, -0x1.f71fb0p-54, +0x1.e287a4p-78 }, /* 200: log(1311/1024.) */
	{ +0x1.ef0adcp-3, +0x1.7b8b28p-28, -0x1.35bce4p-52, -0x1.abc8f8p-79 }, /* 201: log(1304/1024.) */
	{ +0x1.e598ecp-3, +0x1.5a87e4p-27, -0x1.134bd0p-51, +0x1.c2cebep-76 }, /* 202: log(1298/1024.) */
	{ +0x1.da85d8p-3, -0x1.df31b0p-27, +0x1.94c16cp-57, +0x1.8fd7eap-82 }, /* 203: log(1291/1024.) */
	{ +0x1.d0fb80p-3, -0x1.bb5434p-28, -0x1.ea5640p-52, -0x1.8ceca4p-77 }, /* 204: log(1285/1024.) */
	{ +0x1.c765b8p-3, +0x1.e4d68cp-27, +0x1.5b59b4p-51, +0x1.76f6c4p-76 }, /* 205: log(1279/1024.) */
	{ +0x1.bdc46cp-3, -0x1.1cbb50p-27, +0x1.2da010p-51, +0x1.eb282cp-75 }, /* 206: log(1273/1024.) */
	{ +0x1.b27980p-3, -0x1.1b9ce0p-27, +0x1.7756f8p-52, +0x1.2ff572p-76 }, /* 207: log(1266/1024.) */
	{ +0x1.a8bed0p-3, -0x1.bbe874p-30, +0x1.85cf20p-56, +0x1.b9cf18p-80 }, /* 208: log(1260/1024.) */
	{ +0x1.9ef83cp-3, +0x1.2769a4p-27, -0x1.85bda0p-52, +0x1.8c8018p-79 }, /* 209: log(1254/1024.) */
	{ +0x1.9525a8p-3, +0x1.cf456cp-27, -0x1.7137d8p-52, -0x1.f158e8p-76 }, /* 210: log(1248/1024.) */
	{ +0x1.8b46f8p-3, +0x1.11b12cp-30, +0x1.9f2104p-54, -0x1.22836ep-78 }, /* 211: log(1242/1024.) */
	{ +0x1.83040cp-3, +0x1.2379e4p-28, +0x1.b71c70p-52, -0x1.990cdep-76 }, /* 212: log(1237/1024.) */
	{ +0x1.790ed4p-3, +0x1.dc4c68p-28, -0x1.910ac8p-52, +0x1.dd1bd6p-76 }, /* 213: log(1231/1024.) */
	{ +0x1.6f0d28p-3, +0x1.5cad68p-28, +0x1.737c94p-52, -0x1.9184bap-77 }, /* 214: log(1225/1024.) */
	{ +0x1.64fee8p-3, +0x1.04bf88p-28, +0x1.6fca28p-52, +0x1.8884a8p-76 }, /* 215: log(1219/1024.) */
	{ +0x1.5c9400p-3, +0x1.d65cb0p-29, -0x1.b2919cp-53, +0x1.b99bcep-77 }, /* 216: log(1214/1024.) */
	{ +0x1.526e60p-3, -0x1.c5e4bcp-27, -0x1.0ba380p-52, +0x1.d6e3ccp-79 }, /* 217: log(1208/1024.) */
	{ +0x1.483bccp-3, +0x1.9cdc7cp-28, -0x1.5ad8dcp-54, -0x1.392d3cp-83 }, /* 218: log(1202/1024.) */
	{ +0x1.3fb25cp-3, -0x1.a6ad74p-27, +0x1.5be6b4p-52, -0x1.4e0114p-77 }, /* 219: log(1197/1024.) */
	{ +0x1.371fc4p-3, -0x1.fe1708p-27, -0x1.78864cp-52, -0x1.27543ap-76 }, /* 220: log(1192/1024.) */
	{ +0x1.2cca10p-3, -0x1.4141b4p-28, -0x1.ef191cp-52, +0x1.00ee08p-76 }, /* 221: log(1186/1024.) */
	{ +0x1.242310p-3, +0x1.3ba510p-27, -0x1.d003c8p-51, +0x1.162640p-76 }, /* 222: log(1181/1024.) */
	{ +0x1.1b72acp-3, +0x1.52f67cp-27, -0x1.fd6fa0p-51, +0x1.1a3966p-77 }, /* 223: log(1176/1024.) */
	{ +0x1.10f8e4p-3, +0x1.129cd8p-30, +0x1.31ef30p-55, +0x1.a73e38p-79 }, /* 224: log(1170/1024.) */
	{ +0x1.08338cp-3, -0x1.005d7cp-27, -0x1.661a9cp-51, +0x1.1f138ap-79 }, /* 225: log(1165/1024.) */
	{ +0x1.fec914p-4, -0x1.c482a8p-29, -0x1.55746cp-54, +0x1.99f932p-80 }, /* 226: log(1160/1024.) */
	{ +0x1.ed1794p-4, +0x1.d06f00p-29, +0x1.75e45cp-53, -0x1.d0483ep-78 }, /* 227: log(1155/1024.) */
	{ +0x1.db5270p-4, +0x1.87d928p-32, -0x1.0f52a4p-57, +0x1.81f4a6p-84 }, /* 228: log(1150/1024.) */
	{ +0x1.c97978p-4, +0x1.af1d24p-29, -0x1.0977d0p-60, -0x1.8839d0p-84 }, /* 229: log(1145/1024.) */
	{ +0x1.b78c84p-4, -0x1.44f124p-28, -0x1.ef7bc4p-52, +0x1.9e0650p-78 }, /* 230: log(1140/1024.) */
	{ +0x1.a58b60p-4, +0x1.856464p-29, +0x1.c651d0p-55, +0x1.b06b0cp-79 }, /* 231: log(1135/1024.) */
	{ +0x1.9375e4p-4, +0x1.5595ecp-28, +0x1.dc3738p-52, +0x1.86c89ap-81 }, /* 232: log(1130/1024.) */
	{ +0x1.814be4p-4, -0x1.c073fcp-28, -0x1.371f88p-53, -0x1.5f4080p-77 }, /* 233: log(1125/1024.) */
	{ +0x1.6f0d28p-4, +0x1.5cad68p-29, +0x1.737c94p-53, -0x1.9184bap-78 }, /* 234: log(1120/1024.) */
	{ +0x1.60658cp-4, -0x1.6c8af4p-28, +0x1.d8ef74p-55, +0x1.c4f792p-80 }, /* 235: log(1116/1024.) */
	{ +0x1.4e0110p-4, +0x1.146b5cp-29, +0x1.73f7ccp-54, -0x1.d28db8p-79 }, /* 236: log(1111/1024.) */
	{ +0x1.3b8758p-4, +0x1.8b1b70p-28, -0x1.20aca4p-52, -0x1.651894p-76 }, /* 237: log(1106/1024.) */
	{ +0x1.28f834p-4, +0x1.43b6a4p-30, -0x1.452af8p-55, +0x1.976892p-80 }, /* 238: log(1101/1024.) */
	{ +0x1.1a0fbcp-4, -0x1.e4075cp-28, +0x1.1fe618p-52, +0x1.9d6dc2p-77 }, /* 239: log(1097/1024.) */
	{ +0x1.075984p-4, -0x1.4ce370p-29, -0x1.d9fc98p-53, +0x1.4ccf12p-77 }, /* 240: log(1092/1024.) */
	{ +0x1.f0a30cp-5, +0x1.162a68p-37, -0x1.e83368p-61, -0x1.d222a6p-86 }, /* 241: log(1088/1024.) */
	{ +0x1.cae730p-5, -0x1.1a8f7cp-31, -0x1.5f9014p-55, +0x1.2720c0p-79 }, /* 242: log(1083/1024.) */
	{ +0x1.ac9724p-5, -0x1.e8ee08p-29, +0x1.a7de04p-54, -0x1.9bba74p-78 }, /* 243: log(1079/1024.) */
	{ +0x1.868a84p-5, -0x1.ef8128p-30, +0x1.dc5eccp-54, -0x1.58d250p-79 }, /* 244: log(1074/1024.) */
	{ +0x1.67f950p-5, -0x1.ed684cp-30, -0x1.f060c0p-55, -0x1.b1294cp-80 }, /* 245: log(1070/1024.) */
	{ +0x1.494accp-5, +0x1.a6c890p-32, -0x1.c3ad48p-56, -0x1.6dc66cp-84 }, /* 246: log(1066/1024.) */
	{ +0x1.22c71cp-5, -0x1.8abe2cp-32, -0x1.7e7078p-56, -0x1.ddc3dcp-86 }, /* 247: log(1061/1024.) */
	{ +0x1.03d5d8p-5, +0x1.79cfbcp-31, -0x1.da7c4cp-58, +0x1.4e7582p-83 }, /* 248: log(1057/1024.) */
	{ +0x1.c98d18p-6, +0x1.a01904p-31, -0x1.854164p-55, +0x1.883c36p-79 }, /* 249: log(1053/1024.) */
	{ +0x1.8b31fcp-6, -0x1.356500p-30, +0x1.c3ab48p-55, +0x1.b69bdap-80 }, /* 250: log(1049/1024.) */
	{ +0x1.3cea44p-6, +0x1.a352bcp-33, -0x1.8865acp-57, -0x1.48159cp-81 }, /* 251: log(1044/1024.) */
	{ +0x1.fc0a8cp-7, -0x1.e07f84p-32, +0x1.e7cf6cp-58, +0x1.3a69c0p-82 }, /* 252: log(1040/1024.) */
	{ +0x1.7dc474p-7, +0x1.f810a8p-31, -0x1.245b5cp-56, -0x1.a1f4f8p-80 }, /* 253: log(1036/1024.) */
	{ +0x1.fe02a8p-8, -0x1.4ef988p-32, +0x1.1f86ecp-57, +0x1.20723cp-81 }, /* 254: log(1032/1024.) */
	{ +0x1.ff00acp-9, -0x1.d4ef44p-33, +0x1.2821acp-63, +0x1.5a6d32p-87 }, /* 255: log(1028/1024.) */
	{ 0, 0, 0, 0 } /* log(1024/1024) = log(1) = 0 */
};

static void ebd0(double x, double M, double *yh, double *yl)
{
    const int Sb = 10;
    const double S = 1u << Sb;
    const int N = 128;
    double r, f, fg;
    int e, i, j;
    *yl = *yh = 0;
    if (x == M) return;
    if (x == 0) { *yh = M; return; }
    if (M == 0) { *yh = LME4_INF; return; }
    if (M / x == LME4_INF) { *yh = M; return; }
    r = frexp(M / x, &e);
    if (M_LN2 * ((double) -e) > 1. + DBL_MAX / x) { *yh = LME4_INF; return; }
    i = (int) floor((r - 0.5) * (2 * N) + 0.5);
    f = floor(S / (0.5 + i / (2.0 * N)) + 0.5);
    fg = ldexp(f, -(e + Sb));
    if (fg == LME4_INF) { *yh = fg; return; }
#define ADD1(d_) do {                        \
        volatile double d = (d_);            \
        double d1 = floor(d + 0.5);          \
        double d2 = d - d1;                  \
        *yh += d1; *yl += d2;                \
    } while (0)
    ADD1(-x * log1pmx((M * fg - x) / x));
    if (fg != 1) {
        for (j = 0; j < 4; j++) {
            ADD1(x * bd0_scale[i][j]);
            ADD1(-x * bd0_scale[0][j] * e);
            if (!R_FINITE(*yh)) { *yh = LME4_INF; *yl = 0; return; }
        }
    }
    ADD1(M);
    ADD1(-M * fg);
#undef ADD1
}

static double bd0(double x, double np)
{
    if (!R_FINITE(x) || !R_FINITE(np) || np == 0.0) return LME4_NAN;
    if (fabs(x - np) < 0.1 * (x + np)) {
        double d = x - np, v = d / (x + np);
        double s, ej;
        int j;
        if ((d != 0.0) && (v == 0.0)) {
            double x_ = ldexp(x, -2), n_ = ldexp(np, -2);
            v = (x_ - n_) / (x_ + n_);
        }
        s = ldexp(d, -1) * v;
        if (fabs(ldexp(s, 1)) < DBL_MIN) return ldexp(s, 1);
        ej = x * v;
        v *= v;
        for (j = 1; j < 1000; j++) {
            double s_;
            ej *= v;
            s_ = s;
            s += ej / ((j << 1) + 1);
            if (s == s_) return ldexp(s, 1);
        }
    }
    {
        double lg_x_n = R_FINITE(x / np) ? log(x / np) : (log(x) - log(np));
        return (x > np) ? x * (lg_x_n - 1.) + np : x * lg_x_n + np - x;
    }
}

/* --- dbinom.c --- */
static double pow1p(double x, double y)
{
    if (isnan(y)) return (x == 0) ? 1. : y;
    if (0 <= y && y == trunc(y) && y <= 4.) {
        switch ((int) y) {
        case 0: return 1;
        case 1: return x + 1.;
        case 2: return x * (x + 2.) + 1.;
        case 3: return x * (x * (x + 3.) + 3.) + 1.;
        case 4: return x * (x * (x * (x + 4.) + 6.) + 4.) + 1.;
        }
    }
    {
        volatile double xp1 = x + 1., x_ = xp1 - 1.;
        if (x_ == x || fabs(x) > 0.5 || isnan(x)) return pow(xp1, y);
        else return exp(y * log1p(x));
    }
}
static double dbinom_raw(double x, double n, double p, double q, int give_log)
{
    double lc, lf;
    if (p == 0) return (x == 0) ? R_D__1 : R_D__0;
    if (q == 0) return (x == n) ? R_D__1 : R_D__0;
    if (x == 0) {
        if (n == 0) return R_D__1;
        if (p > q) return give_log ? n * log(q) : pow(q, n);
        else return give_log ? n * log1p(-p) : pow1p(-p, n);
    }
    if (x == n) {
        if (p > q) return give_log ? n * log1p(-q) : pow1p(-q, n);
        else return give_log ? n * log(p) : pow(p, n);
    }
    if (x < 0 || x > n) return R_D__0;
    if (!R_FINITE(n)) {
        if (R_FINITE(x)) return R_D__0;
        else n = DBL_MAX;
    }
    lc = stirlerr(n) - stirlerr(x) - stirlerr(n - x) - bd0(x, n * p) - bd0(n - x, n * q);
    lf = M_LN_2PI + log(x) + log1p(-x / n);
    return R_D_exp(lc - 0.5 * lf);
}
double Rf_dbinom(double x, double n, double p, int give_log)
{
    if (ISNAN(x) || ISNAN(n) || ISNAN(p)) return x + n + p;
    if (p < 0 || p > 1 || (n < 0. || R_nonint(n))) return LME4_NAN;
    if (R_nonint(x)) return R_D__0;
    if (x < 0 || !R_FINITE(x)) return R_D__0;
    n = R_forceint(n);
    x = R_forceint(x);
    return dbinom_raw(x, n, p, 1 - p, give_log);
}

/* --- dpois.c --- */
static double dpois_raw(double x, double lambda, int give_log)
{
    double yh, yl, r;
    int Lrg_x;
    if (lambda == 0) return (x == 0) ? R_D__1 : R_D__0;
    if (!R_FINITE(lambda)) return R_D__0;
    if (x < 0) return R_D__0;
    if (x <= lambda * DBL_MIN) return R_D_exp(-lambda);
    if (lambda < x * DBL_MIN) {
        if (!R_FINITE(x)) return R_D__0;
        return R_D_exp(-lambda + x * log(lambda) - lgammafn(x + 1));
    }
    ebd0(x, lambda, &yh, &yl);
    yl += stirlerr(x);
    Lrg_x = (x >= 2.86111748575702815380240589208115399625e+307);
    r = Lrg_x ? M_SQRT_2PI * sqrt(x) : M_2PI * x;
    return give_log ? -yl - yh - (Lrg_x ? log(r) : 0.5 * log(r))
                    : exp(-yl) * exp(-yh) / (Lrg_x ? r : sqrt(r));
}
double Rf_dpois(double x, double lambda, int give_log)
{
    if (ISNAN(x) || ISNAN(lambda)) return x + lambda;
    if (lambda < 0) return LME4_NAN;
    if (R_nonint(x)) return R_D__0;
    if (x < 0 || !R_FINITE(x)) return R_D__0;
    x = R_forceint(x);
    return dpois_raw(x, lambda, give_log);
}

/* --- dgamma.c --- */
double Rf_dgamma(double x, double shape, double scale, int give_log)
{
    double pr;
    if (ISNAN(x) || ISNAN(shape) || ISNAN(scale)) return x + shape + scale;
    if (shape < 0 || scale <= 0) return LME4_NAN;
    if (x < 0) return R_D__0;
    if (shape == 0) return (x == 0) ? LME4_INF : R_D__0;
    if (x == 0) {
        if (shape < 1) return LME4_INF;
        if (shape > 1) return R_D__0;
        return log_p ? -log(scale) : 1 / scale;
    }
    if (shape < 1) {
        pr = dpois_raw(shape, x / scale, log_p);
        return log_p
            ? pr + (R_FINITE(shape / x) ? log(shape / x) : log(shape) - log(x))
            : pr * shape / x;
    }
    pr = dpois_raw(shape - 1, x / scale, log_p);
    return log_p ? pr - log(scale) : pr / scale;
}

/* --- link functions --- */
double Rf_plogis(double x, double location, double scale, int lower_tail, int log_p)
{
    if (ISNAN(x) || ISNAN(location) || ISNAN(scale)) return x + location + scale;
    if (scale <= 0.0) return LME4_NAN;
    x = (x - location) / scale;
    if (ISNAN(x)) return x;
    if (x >= 0) {
        if (log_p) {
            if (lower_tail) return -log1p(exp(-x));
            else return -x - log1p(exp(-x));
        } else {
            if (lower_tail) return 1 / (1 + exp(-x));
            else return exp(-x) / (1 + exp(-x));
        }
    } else {
        if (log_p) {
            if (lower_tail) return -x - log1p(exp(x));
            else return -log1p(exp(x));
        } else {
            if (lower_tail) return exp(x) / (1 + exp(x));
            else return 1 / (1 + exp(x));
        }
    }
}
double Rf_qlogis(double p, double location, double scale, int lower_tail, int log_p)
{
    if (ISNAN(p) || ISNAN(location) || ISNAN(scale)) return p + location + scale;
    if (log_p) {
        if (p > 0) return LME4_NAN;
    } else {
        if (p < 0 || p > 1) return LME4_NAN;
    }
    if (scale < 0.) return LME4_NAN;
    if (scale == 0.) return location;
    if (log_p) {
        if (lower_tail) p = -expm1(p);
        else p = exp(p);
    } else {
        if (!lower_tail) p = 1 - p;
    }
    if (p == 0) return scale == 0 ? location : -LME4_INF;
    if (p == 1) return scale == 0 ? location : LME4_INF;
    return location + scale * log(p / (1 - p));
}
double Rf_dlogis(double x, double location, double scale, int give_log)
{
    double e;
    if (ISNAN(x) || ISNAN(location) || ISNAN(scale)) return x + location + scale;
    if (scale <= 0.0) return LME4_NAN;
    x = (x - location) / scale;
    if (ISNAN(x)) return x;
    e = exp(-fabs(x));
    if (give_log) return -log1p(e) - fabs(x) - log(scale);
    return e / (scale * (1 + e) * (1 + e));
}

/* --- cauchy --- */
double Rf_pcauchy(double x, double location, double scale, int lower_tail, int log_p)
{
    double y;
    if (ISNAN(x) || ISNAN(location) || ISNAN(scale)) return x + location + scale;
    if (scale <= 0) return LME4_NAN;
    x = (x - location) / scale;
    if (ISNAN(x)) return x;
    if (!R_FINITE(x)) return (x < 0) ? R_DT_0(lower_tail, log_p) : R_DT_1(lower_tail, log_p);
    if (!lower_tail) x = -x;
    if (fabs(x) > 1) {
        y = atan(1 / x) / LME4_PI;
        return (x > 0) ? R_D_Clog(y, log_p) : R_D_val(-y, log_p);
    }
    return R_D_val(0.5 + atan(x) / LME4_PI, log_p);
}
double Rf_qcauchy(double p, double location, double scale, int lower_tail, int log_p)
{
    if (ISNAN(p) || ISNAN(location) || ISNAN(scale)) return p + location + scale;
    if (log_p) {
        if (p > 0) return LME4_NAN;
    } else {
        if (p < 0 || p > 1) return LME4_NAN;
    }
    if (scale <= 0 || !R_FINITE(scale)) {
        if (scale == 0) return location;
        return LME4_NAN;
    }
    if (log_p) {
        if (p > -1) {
            if (p == 0.)
                return location + (lower_tail ? scale : -scale) * LME4_INF;
            lower_tail = !lower_tail;
            p = -expm1(p);
        } else
            p = exp(p);
    } else {
        if (p > 0.5) {
            if (p == 1.)
                return location + (lower_tail ? scale : -scale) * LME4_INF;
            p = 1 - p;
            lower_tail = !lower_tail;
        }
    }
    if (p == 0.5) return location;
    if (p == 0.) return location + (lower_tail ? scale : -scale) * -LME4_INF;
    return location + (lower_tail ? -scale : scale) / lme4_tanpi(p);
}
double Rf_dcauchy(double x, double location, double scale, int give_log)
{
    double y;
    if (ISNAN(x) || ISNAN(location) || ISNAN(scale)) return x + location + scale;
    if (scale <= 0) return LME4_NAN;
    y = (x - location) / scale;
    if (ISNAN(y)) return y;
    if (!R_FINITE(y)) return R_D__0;
    if (give_log) return -(M_LN2 + log(LME4_PI) + log(scale) + log1p(y * y));
    return 1. / (LME4_PI * scale * (1. + y * y));
}

/* --- pnorm.c --- */
static void pnorm_both(double x, double *cum, double *ccum, int i_tail, int log_p)
{
    const double a[5] = { 2.2352520354606839287, 161.02823106855587881,
        1067.6894854603709582, 18154.981253343561249, 0.065682337918207449113 };
    const double b[4] = { 47.20258190468824187, 976.09855173777669322,
        10260.932208618978205, 45507.789335026729956 };
    const double c[9] = { 0.39894151208813466764, 8.8831497943883759412,
        93.506656132177855979, 597.27027639480026226, 2494.5375852903726711,
        6848.1904505362823326, 11602.651437647350124, 9842.7148383839780218,
        1.0765576773720192317e-8 };
    const double d[8] = { 22.266688044328115691, 235.38790178262499861,
        1519.377599407554805, 6485.558298266760755, 18615.571640885098091,
        34900.952721145977266, 38912.003286093271411, 19685.429676859990727 };
    const double p[6] = { 0.21589853405795699, 0.1274011611602473639,
        0.022235277870649807, 0.001421619193227893466, 2.9112874951168792e-5,
        0.02307344176494017303 };
    const double q[5] = { 1.28426009614491121, 0.468238212480865118,
        0.0659881378689285515, 0.00378239633202758244, 7.29751555083966205e-5 };
    double xden, xnum, temp, del, eps, xsq, y;
    int i, lower, upper;
    if (ISNAN(x)) { *cum = *ccum = x; return; }
    eps = DBL_EPSILON * 0.5;
    lower = i_tail != 1;
    upper = i_tail != 0;
    y = fabs(x);
    if (y <= 0.67448975) {
        if (y > eps) {
            xsq = x * x;
            xnum = a[4] * xsq;
            xden = xsq;
            for (i = 0; i < 3; ++i) {
                xnum = (xnum + a[i]) * xsq;
                xden = (xden + b[i]) * xsq;
            }
        } else xnum = xden = 0.0;
        temp = x * (xnum + a[3]) / (xden + b[3]);
        if (lower) *cum = 0.5 + temp;
        if (upper) *ccum = 0.5 - temp;
        if (log_p) {
            if (lower) *cum = log(*cum);
            if (upper) *ccum = log(*ccum);
        }
    } else if (y <= M_SQRT_32) {
        xnum = c[8] * y;
        xden = y;
        for (i = 0; i < 7; ++i) {
            xnum = (xnum + c[i]) * y;
            xden = (xden + d[i]) * y;
        }
        temp = (xnum + c[7]) / (xden + d[7]);
#define d_2(_x_) ldexp(_x_, -1)
#define do_del(X) do {                                          \
        xsq = ldexp(trunc(ldexp(X, 4)), -4);                    \
        del = (X - xsq) * (X + xsq);                            \
        if (log_p) {                                            \
            *cum = (-xsq * d_2(xsq)) - d_2(del) + log(temp);    \
            if ((lower && x > 0.) || (upper && x <= 0.))        \
                *ccum = log1p(-exp(-xsq * d_2(xsq)) *           \
                              exp(-d_2(del)) * temp);           \
        } else {                                                \
            *cum = exp(-xsq * d_2(xsq)) * exp(-d_2(del)) * temp; \
            *ccum = 1.0 - *cum;                                 \
        }                                                       \
    } while (0)
        do_del(y);
        if (x > 0.) { temp = *cum; if (lower) *cum = *ccum; *ccum = temp; }
    } else if ((log_p && y < 1e170)
               || (lower && -38.4674 < x && x < 8.2924)
               || (upper && -8.2924 < x && x < 38.4674)) {
        xsq = 1.0 / (x * x);
        xnum = p[5] * xsq;
        xden = xsq;
        for (i = 0; i < 4; ++i) {
            xnum = (xnum + p[i]) * xsq;
            xden = (xden + q[i]) * xsq;
        }
        temp = xsq * (xnum + p[4]) / (xden + q[4]);
        temp = (M_1_SQRT_2PI - temp) / y;
        do_del(x);
        if (x > 0.) { temp = *cum; if (lower) *cum = *ccum; *ccum = temp; }
    } else {
        if (x > 0) { *cum = R_D__1; *ccum = R_D__0; }
        else { *cum = R_D__0; *ccum = R_D__1; }
    }
#undef do_del
#undef d_2
}
double Rf_pnorm5(double x, double mu, double sigma, int lower_tail, int log_p)
{
    double p, cp;
    if (ISNAN(x) || ISNAN(mu) || ISNAN(sigma)) return x + mu + sigma;
    if (!R_FINITE(x) && mu == x) return LME4_NAN;
    if (sigma <= 0) {
        if (sigma < 0) return LME4_NAN;
        return (x < mu) ? R_DT_0(lower_tail, log_p) : R_DT_1(lower_tail, log_p);
    }
    p = (x - mu) / sigma;
    if (!R_FINITE(p)) return (x < mu) ? R_DT_0(lower_tail, log_p) : R_DT_1(lower_tail, log_p);
    x = p;
    pnorm_both(x, &p, &cp, (lower_tail ? 0 : 1), log_p);
    return lower_tail ? p : cp;
}

/* --- qnorm.c (AS 241) --- */
#define M_SQRT2 1.414213562373095048801688724209698079
double Rf_qnorm5(double p, double mu, double sigma, int lower_tail, int log_p)
{
    double p_, q, r, val;
    if (ISNAN(p) || ISNAN(mu) || ISNAN(sigma)) return p + mu + sigma;
    if (log_p) {
        if (p > 0) return LME4_NAN;
        if (p == 0) return lower_tail ? -LME4_INF : LME4_INF;
        if (p == -LME4_INF) return lower_tail ? LME4_INF : -LME4_INF;
    } else {
        if (p < 0 || p > 1) return LME4_NAN;
        if (p == 0) return lower_tail ? -LME4_INF : LME4_INF;
        if (p == 1) return lower_tail ? LME4_INF : -LME4_INF;
    }
    if (sigma < 0) return LME4_NAN;
    if (sigma == 0) return mu;
    p_ = R_DT_qIv(p, lower_tail, log_p);
    q = p_ - 0.5;
    if (fabs(q) <= .425) {
        r = .180625 - q * q;
        val = q * (((((((r * 2509.0809287301226727 + 33430.575583588128105) * r +
                        67265.770927008700853) * r + 45921.953931549871457) * r +
                      13731.693765509461125) * r + 1971.5909503065514427) * r +
                    133.14166789178437745) * r + 3.387132872796366608)
            / (((((((r * 5226.495278852854561 + 28729.085735721942674) * r +
                    39307.89580009271061) * r + 21213.794301586595867) * r +
                  5394.1960214247511077) * r + 687.1870074920579083) * r +
                42.313330701600911252) * r + 1.);
    } else {
        double lp;
        if (log_p && ((lower_tail && q <= 0) || (!lower_tail && q > 0))) {
            lp = p;
        } else {
            lp = log((q > 0) ? R_DT_CIv(p, lower_tail, log_p) : p_);
        }
        r = sqrt(-lp);
        if (r <= 5.) {
            r += -1.6;
            val = (((((((r * 7.7454501427834140764e-4 + .0227238449892691845833) * r +
                        .24178072517745061177) * r + 1.27045825245236838258) * r +
                     3.64784832476320460504) * r + 5.7694972214606914055) * r +
                   4.6303378461565452959) * r + 1.42343711074968357734)
                / (((((((r * 1.05075007164441684324e-9 + 5.475938084995344946e-4) * r +
                        .0151986665636164571966) * r + .14810397642748007459) * r +
                      .68976733498510000455) * r + 1.6763848301838038494) * r +
                    2.05319162663775882187) * r + 1.);
        } else if (r <= 27) {
            r += -5.;
            val = (((((((r * 2.01033439929228813265e-7 + 2.71155556874348757815e-5) * r +
                        .0012426609473880784386) * r + .026532189526576123093) * r +
                      .29656057182850489123) * r + 1.7848265399172913358) * r +
                    5.4637849111641143699) * r + 6.6579046435011037772)
                / (((((((r * 2.04426310338993978564e-15 + 1.4215117583164458887e-7) * r +
                        1.8463183175100546818e-5) * r + 7.868691311456132591e-4) * r +
                      .0148753612908506148525) * r + .13692988092273580531) * r +
                    .59983220655588793769) * r + 1.);
        } else {
            if (r >= 6.4e8) {
                val = r * M_SQRT2;
            } else {
                double s2 = -ldexp(lp, 1), x2 = s2 - log(M_2PI * s2);
                if (r < 36000.) {
                    x2 = s2 - log(M_2PI * x2) - 2. / (2. + x2);
                    if (r < 840.) {
                        x2 = s2 - log(M_2PI * x2) +
                             2 * log1p(-(1 - 1 / (4 + x2)) / (2. + x2));
                        if (r < 109.) {
                            x2 = s2 - log(M_2PI * x2) +
                                 2 * log1p(-(1 - (1 - 5 / (6 + x2)) / (4. + x2)) / (2. + x2));
                            if (r < 55.) {
                                x2 = s2 - log(M_2PI * x2) +
                                     2 * log1p(-(1 - (1 - (5 - 9 / (8. + x2)) / (6. + x2)) /
                                                 (4. + x2)) / (2. + x2));
                            }
                        }
                    }
                }
                val = sqrt(x2);
            }
        }
        if (q < 0.0) val = -val;
    }
    return mu + sigma * val;
}

/* --- dnorm.c --- */
double Rf_dnorm4(double x, double mu, double sigma, int give_log)
{
    double x1, x2;
    if (ISNAN(x) || ISNAN(mu) || ISNAN(sigma)) return x + mu + sigma;
    if (sigma < 0) return LME4_NAN;
    if (!R_FINITE(sigma)) return R_D__0;
    if (!R_FINITE(x) && mu == x) return LME4_NAN;
    if (sigma == 0) return (x == mu) ? LME4_INF : R_D__0;
    x = (x - mu) / sigma;
    if (!R_FINITE(x)) return R_D__0;
    x = fabs(x);
    if (x >= 2 * sqrt(DBL_MAX)) return R_D__0;
    if (give_log) return -(M_LN_SQRT_2PI + 0.5 * x * x + log(sigma));
    if (x < 5) return M_1_SQRT_2PI * exp(-0.5 * x * x) / sigma;
    if (x > sqrt(-2 * M_LN2 * (DBL_MIN_EXP + 1 - DBL_MANT_DIG))) return 0.;
    x1 = ldexp(R_forceint(ldexp(x, 16)), -16);
    x2 = x - x1;
    return M_1_SQRT_2PI / sigma *
        (exp(-0.5 * x1 * x1) * exp((-0.5 * x2 - x1) * x2));
}
