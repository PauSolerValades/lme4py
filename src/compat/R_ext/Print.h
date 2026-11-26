/*
 * R_ext/Print.h — minimal standalone shim.
 *
 * Vendored CHOLMOD's METIS glue (SuiteSparse_metis/GKlib/GKlib.h) redirects
 * printf -> Rprintf and vprintf -> Rvprintf. We do not use R at runtime, so we
 * map these to the C standard streams. Only the symbols GKlib actually uses
 * (Rprintf, Rvprintf) are provided.
 */
#ifndef LME4_R_EXT_PRINT_SHIM_H
#define LME4_R_EXT_PRINT_SHIM_H

#include <stdio.h>
#include <stdarg.h>

static inline void Rprintf(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
}

static inline void Rvprintf(const char *fmt, va_list ap) {
    vprintf(fmt, ap);
}

#endif /* LME4_R_EXT_PRINT_SHIM_H */