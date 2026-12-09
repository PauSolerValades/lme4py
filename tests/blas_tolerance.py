"""Tolerances for installed wheels, whose BLAS is scipy-openblas32 — DESIGN E6
option A (owner, 2026-11-28).

The dev build (conda OpenBLAS, ``blas_kind() == "system"``) is the bitwise reference:
every test keeps exact bit equality there. scipy-openblas32's ``ddot`` differs in the
last bits (its compiled SkylakeX scalar tail is sequential FMA; conda-forge's is not),
so the ``poly()``/``contr.poly()`` columns and the fits built on them, and the PORT
``nlminb`` paths (a 1-ulp objective moves the step, the final point and the evaluation
count), cannot be bitwise. For those measured cases only, and only when
``blas_kind() == "scipy-openblas"``, the checks below use ``assert_allclose``.

Measured maxima on the installed wheel (scipy-openblas32 0.3.33.0.0) over the failing
cases, and the chosen tolerance (each at least 10x the measured max):

  quantity         measured max rel   measured max abs   rtol      atol
  X (poly)         1.1e-13            2.6e-14            1e-11     1e-12
  fixef            5.5e-14            4.2e-13            1e-11     1e-11
  theta            4.5e-7             8.1e-9             1e-5      1e-7
  sigma            8.5e-10            2.2e-8             1e-7      1e-6
  logLik/deviance  1.0e-14            9.1e-12            1e-12     1e-10
  optinfo val      4.5e-7             8.1e-9             1e-5      1e-7
  derivs gradient  1.4 (near zero)    1.9e-7             1e-6      1e-5
  derivs Hessian   2.8e-6             9.2e-5             1e-4      1e-2
  nlminb par       2.6e-7             1.2e-7             1e-5      1e-5
  nlminb objective 2.3e-13            5.4e-14            1e-10     1e-11
  splom coord      1.4e-10            5.7e-14            2e-9      1e-12

The splom row (Track P1's `splom_profile_data`, owner 2026-12-02) is plot
coordinates: on the wheel the profile z-values are still bitwise, but the contour
spline's inverse map moves the drawn cells by <= 5.7e-14 absolute / 1.4e-10
relative (near-zero coordinates inflate the relative figure).

The nlminb tolerances come from PORT's own stopping constants (nlminb.py
``_dv7dfl``): ``XCTOL = sqrt(eps) = 1.5e-8``, ``XFTOL = 1e2*eps = 2.2e-14``,
``RFCTOL = max(1e-10, eps^(2/3)) = 1e-10``; the measured final-par move (1.2e-7) is
~8x XCTOL because one 1-ulp objective change flips the last step, so the tolerance is
set from the measured value, not from XCTOL alone.
"""
from __future__ import annotations

import numpy as np

from lme4python._capi import blas_kind

IS_SCIPY = blas_kind() == "scipy-openblas"

# key -> (rtol, atol); only used when IS_SCIPY (the dev build compares bits)
TOL = {
    "X":         (1e-11, 1e-12),
    "fixef":     (1e-11, 1e-11),
    "theta":     (1e-5, 1e-7),
    "sigma":     (1e-7, 1e-6),
    "logLik":    (1e-12, 1e-10),
    "val":       (1e-5, 1e-7),
    "gradient":  (1e-6, 1e-5),
    "Hessian":   (1e-4, 1e-2),
    "par":       (1e-5, 1e-5),
    "objective": (1e-10, 1e-11),
    "coord":     (2e-9, 1e-12),
    "trace_dev": (1e-14, 1e-12),   # nlmer devfun trace deviance on a wheel: <= 2.84e-14
}


def _bits(v) -> bytes:
    return np.asarray(v, dtype="<f8").tobytes()


def eq(got, exp, key: str, tol: bool = False) -> bool:
    """Bit equality, or ``assert_allclose`` with ``TOL[key]`` when ``tol`` and the
    loaded BLAS is scipy-openblas32. ``tol=False`` (and the dev build) is the old
    bitwise check, so cases that match R exactly stay exact even on a wheel."""
    if tol and IS_SCIPY:
        return bool(np.allclose(got, exp, rtol=TOL[key][0], atol=TOL[key][1], equal_nan=True))
    return _bits(got) == _bits(exp)