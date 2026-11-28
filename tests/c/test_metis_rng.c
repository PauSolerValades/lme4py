/*
 * Track R: CHOLMOD's METIS does not read R's RNG (DESIGN D4 said it might).
 *
 * The only RNG shim user is GKlib's gk_RandomPermute (src/compat/R_ext/Random.h:
 * unif_rand). METIS itself draws from GKlib's own MT19937-64 (USE_GKRAND, set by
 * cholmod_metis_wrapper.h), reseeded by every METIS_NodeND call (options NULL ->
 * seed -1 -> InitRandom(4321)). So:
 *  1. cholmod_metis on a graph, then gk_RandomPermute (advances the shim's
 *     unif_rand state; checked: it permutes), then cholmod_metis again: the two
 *     orderings are identical.
 *  2. control (the ordering does depend on a random stream, so 1 can fail):
 *     METIS_NodeND with options seed 4321 equals the NULL-options result, seed 7
 *     differs.
 * With R this matches: lmer() leaves .Random.seed unchanged and R's METIS fits
 * (crossed_metis, insteval_slope) equal ours bitwise (tools/gen_fixture_large.R,
 * tests/test_large.py).
 */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include "cholmod.h"
#include "metis.h"

/* CHOLMOD's renamed METIS/GKlib symbols (cholmod_metis_wrapper.h) */
void SuiteSparse_metis_gk_RandomPermute(size_t n, int *p, int flag);
int SuiteSparse_metis_METIS_NodeND(idx_t *nvtxs, idx_t *xadj, idx_t *adjncy, idx_t *vwgt,
                                   idx_t *options, idx_t *perm, idx_t *iperm);
int SuiteSparse_metis_METIS_SetDefaultOptions(idx_t *options);

#define N 3000
#define DEG 4

static uint32_t lcg = 12345u;
static int rnd(int n) { lcg = lcg * 1664525u + 1013904223u; return (int) ((lcg >> 8) % (uint32_t) n); }

static uint32_t adj[N][N / 32 + 1];             /* bitset adjacency, symmetric, no diagonal */
static int has(int i, int j) { return (adj[i][j / 32] >> (j % 32)) & 1; }
static void set(int i, int j) { adj[i][j / 32] |= 1u << (j % 32); }

int main(void) {
    memset(adj, 0, sizeof adj);
    for (int i = 0; i < N; i++)
        for (int k = 0; k < DEG; k++) {
            int j = rnd(N);
            if (j != i) { set(i, j); set(j, i); }
        }
    int nnz = 0;
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) nnz += has(i, j);

    cholmod_common c;
    cholmod_start(&c);
    /* symmetric (stype = 1, upper part used) CSC with diagonal */
    cholmod_sparse *A = cholmod_allocate_sparse(N, N, nnz / 2 + N, 1, 1, 1, CHOLMOD_REAL, &c);
    int *Ap = A->p, *Ai = A->i; double *Ax = A->x; int q = 0;
    for (int j = 0; j < N; j++) {
        Ap[j] = q;
        for (int i = 0; i < j; i++) if (has(i, j)) { Ai[q] = i; Ax[q++] = 1; }
        Ai[q] = j; Ax[q++] = N;
    }
    Ap[N] = q;

    static int p1[N], p2[N], tmp[1000];
    int ok = cholmod_metis(A, NULL, 0, 0, p1, &c);
    /* E4 tripwire: the only R-RNG user must abort loudly if ever called (child process) */
    fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) {
        if (!freopen("/dev/null", "w", stderr)) _exit(2);
        SuiteSparse_metis_gk_RandomPermute(1000, tmp, 1);
        _exit(0);                                       /* not reached if the tripwire works */
    }
    int st = 0;
    waitpid(pid, &st, 0);
    int tripped = WIFSIGNALED(st) && WTERMSIG(st) == SIGABRT;
    printf("gk_RandomPermute (R RNG user) in a child: %s\n",
           tripped ? "aborted by the tripwire" : "DID NOT ABORT");
    ok &= tripped;
    ok &= cholmod_metis(A, NULL, 0, 0, p2, &c);
    int same = memcmp(p1, p2, sizeof p1) == 0;
    printf("cholmod_metis twice: %s\n", same ? "same ordering" : "DIFFERENT ordering");

    /* control: METIS_NodeND on the same graph (CSR, no diagonal) with explicit seeds */
    static idx_t xadj[N + 1], adjncy[2 * N * DEG], perm[N], iperm[N];
    idx_t n = N, e = 0;
    for (int i = 0; i < N; i++) {
        xadj[i] = e;
        for (int j = 0; j < N; j++) if (has(i, j)) adjncy[e++] = j;
    }
    xadj[N] = e;
    idx_t opt[METIS_NOPTIONS];
    int seeds[2] = {4321, 7}, eq[2];
    for (int s = 0; s < 2; s++) {
        SuiteSparse_metis_METIS_SetDefaultOptions(opt);
        opt[METIS_OPTION_SEED] = seeds[s];
        ok &= SuiteSparse_metis_METIS_NodeND(&n, xadj, adjncy, NULL, opt, perm, iperm) == METIS_OK;
        eq[s] = 1;
        for (int k = 0; k < N; k++) eq[s] &= perm[k] == p1[k];
        printf("control: METIS_NodeND seed %d %s cholmod_metis's ordering\n",
               seeds[s], eq[s] ? "equals" : "differs from");
    }
    cholmod_free_sparse(&A, &c);
    cholmod_finish(&c);
    int pass = ok && tripped && same && eq[0] && !eq[1];
    printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
