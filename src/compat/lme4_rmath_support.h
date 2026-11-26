/*
 * lme4_rmath_support.h — declarations for the standalone R-Matrix helper
 * reimplementations (see lme4_rmath_support.c).
 */
#ifndef LME4_RMATH_SUPPORT_H
#define LME4_RMATH_SUPPORT_H

#include "cholmod.h"

#ifdef __cplusplus
extern "C" {
#endif

/* log(det(A)) where L is a CHOLMOD factor of A = L L'. NaN if singular. */
double M_cholmod_factor_ldetA(cholmod_factor *L);

/* lme4's name for the above (R's Matrix remap.h alias). */
double M_cholmod_factor_ldetL2(cholmod_factor *L);

#ifdef __cplusplus
}
#endif

#endif /* LME4_RMATH_SUPPORT_H */