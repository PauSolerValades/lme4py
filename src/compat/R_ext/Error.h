/*
 * R_ext/Error.h — minimal standalone shim.
 *
 * Vendored CHOLMOD's METIS glue redirects errexit/gk_errexit -> Rf_error. We do
 * not use R at runtime, so Rf_error prints the message to stderr and aborts.
 * The signature matches R's (noreturn, printf-style) so callers compile
 * unchanged.
 */
#ifndef LME4_R_EXT_ERROR_SHIM_H
#define LME4_R_EXT_ERROR_SHIM_H

#include <stdio.h>
#include <stdarg.h>
#include <stdlib.h>

static inline void Rf_error(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fputs("error: ", stderr);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    abort();
}

#endif /* LME4_R_EXT_ERROR_SHIM_H */