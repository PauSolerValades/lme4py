# Usage: python tools/blas_kernel_sweep.py <libopenblas.so> <symbol prefix: "" or scipy_> <out.npz>
"""BLAS/LAPACK kernels the package reaches (CHOLMOD + Python ctypes), on fixed random
inputs, 1 thread; raw outputs saved for a bitwise comparison across libraries."""
import ctypes as C, sys, numpy as np
lib = C.CDLL(sys.argv[1]); pre = sys.argv[2]; out = sys.argv[3]
f = lambda n: getattr(lib, pre + n)
P = C.POINTER(C.c_double); I = C.POINTER(C.c_int)
i = lambda v: C.byref(C.c_int(v)); d = lambda v: C.byref(C.c_double(v)); ptr = lambda a: a.ctypes.data_as(P)
L = C.c_size_t(1)
f("openblas_set_num_threads")(1)
rng = np.random.default_rng(3); res = {k: [] for k in ("dnrm2", "ddot", "daxpy", "dscal", "dcopy", "dgemv", "dtrsv", "dgemm", "dsyrk", "dtrsm", "dpotrf", "dgesv", "dsyevr", "dgesdd", "dlange")}
f("dnrm2_").restype = C.c_double; f("ddot_").restype = C.c_double; f("dlange_").restype = C.c_double
for n in range(1, 130):
    x = rng.standard_normal(n); y = rng.standard_normal(n)
    res["dnrm2"].append([f("dnrm2_")(i(n), ptr(x), i(1))])
    res["ddot"].append([f("ddot_")(i(n), ptr(x), i(1), ptr(y), i(1))])
    z = y.copy(); f("daxpy_")(i(n), d(0.3), ptr(x), i(1), ptr(z), i(1)); res["daxpy"].append(z)
    z = x.copy(); f("dscal_")(i(n), d(1/3), ptr(z), i(1)); res["dscal"].append(z)
for n in list(range(1, 40)) + [50, 64, 100, 128, 200, 257]:
    A = np.asfortranarray(rng.standard_normal((n, n))); Bm = np.asfortranarray(rng.standard_normal((n, n)))
    y = rng.standard_normal(n)
    z = np.zeros(n); f("dgemv_")(b"T", i(n), i(n), d(1.0), ptr(A), i(n), ptr(y), i(1), d(0.0), ptr(z), i(1), L); res["dgemv"].append(z)
    S = np.asfortranarray(A @ A.T + n * np.eye(n))
    Cm = np.asfortranarray(S.copy()); f("dgemm_")(b"N", b"T", i(n), i(n), i(n), d(-1.0), ptr(A), i(n), ptr(Bm), i(n), d(1.0), ptr(Cm), i(n), L, L); res["dgemm"].append(Cm.ravel("F"))
    Cm = np.asfortranarray(S.copy()); f("dsyrk_")(b"L", b"N", i(n), i(n), d(-1.0), ptr(A), i(n), d(1.0), ptr(Cm), i(n), L, L); res["dsyrk"].append(Cm.ravel("F"))
    T = np.asfortranarray(np.tril(A) + n * np.eye(n))
    Cm = np.asfortranarray(Bm.copy()); f("dtrsm_")(b"R", b"L", b"C", b"N", i(n), i(n), d(1.0), ptr(T), i(n), ptr(Cm), i(n), L, L, L, L); res["dtrsm"].append(Cm.ravel("F"))
    z = y.copy(); f("dtrsv_")(b"L", b"N", b"N", i(n), ptr(T), i(n), ptr(z), i(1), L, L, L); res["dtrsv"].append(z)
    Sp = np.asfortranarray(S.copy()); info = C.c_int(); f("dpotrf_")(b"L", i(n), ptr(Sp), i(n), C.byref(info), L); res["dpotrf"].append(Sp.ravel("F"))
    Ag = np.asfortranarray(A.copy()); Bg = np.asfortranarray(Bm[:, :2].copy()); piv = np.zeros(n, np.int32)
    f("dgesv_")(i(n), i(2), ptr(Ag), i(n), piv.ctypes.data_as(I), ptr(Bg), i(n), C.byref(info)); res["dgesv"].append(np.r_[Ag.ravel("F"), Bg.ravel("F")])
    res["dlange"].append([f("dlange_")(b"1", i(n), i(n), ptr(A), i(n), None, L)])
    if n <= 64:
        Ss = np.asfortranarray(S.copy()); w = np.zeros(n); Zm = np.zeros((n, n), order="F"); isup = np.zeros(2 * n, np.int32); m = C.c_int()
        lw, liw = 26 * n, 10 * n; work = np.zeros(lw); iwork = np.zeros(liw, np.int32)
        f("dsyevr_")(b"V", b"A", b"L", i(n), ptr(Ss), i(n), d(0), d(0), i(0), i(0), d(0), C.byref(m), ptr(w), ptr(Zm), i(n), isup.ctypes.data_as(I), ptr(work), i(lw), iwork.ctypes.data_as(I), i(liw), C.byref(info), L, L, L)
        res["dsyevr"].append(np.r_[w, Zm.ravel("F")])
        Ad = np.asfortranarray(A.copy()); s = np.zeros(n); U = np.zeros((n, n), order="F"); Vt = np.zeros((n, n), order="F")
        lw = 4 * n * n + 8 * n + 64; work = np.zeros(lw); iwork = np.zeros(8 * n, np.int32)
        f("dgesdd_")(b"A", i(n), i(n), ptr(Ad), i(n), ptr(s), ptr(U), i(n), ptr(Vt), i(n), ptr(work), i(lw), iwork.ctypes.data_as(I), C.byref(info), L)
        res["dgesdd"].append(np.r_[s, U.ravel("F"), Vt.ravel("F")])
np.savez(out, **{k: np.concatenate([np.atleast_1d(np.asarray(v, float)) for v in vs]) for k, vs in res.items() if vs})
