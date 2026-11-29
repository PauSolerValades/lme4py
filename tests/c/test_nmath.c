// R 4.5.3 nmath subset in src/compat/lme4_nmath.c vs R itself (fixture
// tests/fixtures/nmath/nmath.txt, generator tools/gen_fixture_nmath.R):
// every value must match R bitwise. Covers the functions the glmer families call
// (Rf_plogis in particular, the cause of Track Y1's PIRLS drift) on a dense grid
// plus the tail/log variants. A wrong branch or a libm order difference shows here.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

double Rf_plogis(double x, double location, double scale, int lower_tail, int log_p);
double Rf_pnorm5(double x, double mu, double sigma, int lower_tail, int log_p);
double Rf_dnorm4(double x, double mu, double sigma, int give_log);
double Rf_dbinom(double x, double n, double p, int give_log);
double Rf_dpois(double x, double lambda, int give_log);
double Rf_dgamma(double x, double shape, double scale, int give_log);

static int failures = 0, checked = 0;
static unsigned long long bits(double d) { unsigned long long u; memcpy(&u, &d, 8); return u; }

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : "tests/fixtures/nmath";
    char path[512];
    snprintf(path, sizeof path, "%s/nmath.txt", dir);
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return 2; }
    char fn[32], line[512]; double a, b, c; int i1, i2, skipped = 0; double want;
    while (fgets(line, sizeof line, f)) {   /* NA/Inf lines do not parse as numbers */
        if (sscanf(line, "%31s %lf %lf %lf %d %d %lf", fn, &a, &b, &c, &i1, &i2, &want) != 7) {
            skipped++;
            continue;
        }
        double got;
        if      (!strcmp(fn, "plogis")) got = Rf_plogis(a, b, c, i1, i2);
        else if (!strcmp(fn, "pnorm"))  got = Rf_pnorm5(a, b, c, i1, i2);
        else if (!strcmp(fn, "dnorm"))  got = Rf_dnorm4(a, b, c, i1);
        else if (!strcmp(fn, "dbinom")) got = Rf_dbinom(a, b, c, i1);
        else if (!strcmp(fn, "dpois"))  got = Rf_dpois(a, b, i1);
        else if (!strcmp(fn, "dgamma")) got = Rf_dgamma(a, b, c, i1);
        else continue;
        checked++;
        if (bits(got) != bits(want)) {
            if (failures++ < 10)
                printf("  %s(%g, %g, %g, %d, %d): ours %.17g R %.17g\n", fn, a, b, c, i1, i2, got, want);
        }
    }
    fclose(f);
    printf("%d values checked, %d differing bits (%d non-numeric lines skipped from R: NA/Inf)\n",
           checked, failures, skipped);
    printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
