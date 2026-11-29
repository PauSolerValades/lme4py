/*
 * Rmath.h — the subset of R 4.5.3's <Rmath.h> API used by the ported
 * glmFamily.cpp. Implementations in lme4_nmath.c (ported from R src/nmath,
 * GPL >= 2). See docs/DESIGN.md D6/D27. No R runtime needed.
 */
#ifndef LME4_RMATH_H
#define LME4_RMATH_H

#ifdef __cplusplus
extern "C" {
#endif

double Rf_plogis (double x, double location, double scale, int lower_tail, int log_p);
double Rf_qlogis (double p, double location, double scale, int lower_tail, int log_p);
double Rf_dlogis (double x, double location, double scale, int give_log);
double Rf_pnorm5 (double x, double mu, double sigma, int lower_tail, int log_p);
double Rf_qnorm5 (double p, double mu, double sigma, int lower_tail, int log_p);
double Rf_dnorm4 (double x, double mu, double sigma, int give_log);
double Rf_pcauchy(double x, double location, double scale, int lower_tail, int log_p);
double Rf_qcauchy(double p, double location, double scale, int lower_tail, int log_p);
double Rf_dcauchy(double x, double location, double scale, int give_log);
double Rf_dbinom (double x, double n, double p, int give_log);
double Rf_dpois  (double x, double lambda, int give_log);
double Rf_dgamma (double x, double shape, double scale, int give_log);

#ifdef __cplusplus
}
#endif
#endif
