"""pytest plugin (diagnostic, Track X): for each failing `assert left == right`
between float data (bytes from `bits()`, arrays, lists, dicts), print the max
ulps and max relative difference. Used for the scipy-openblas32 table in
docs/tracks/TRACK_X_NOTES.md. Usage: PYTHONPATH=tools pytest -p pytest_ulps_report
"""
import numpy as np


def _floats(v):
    if isinstance(v, (bytes, bytearray)) and len(v) % 8 == 0:
        return np.frombuffer(v, "<f8")
    if isinstance(v, dict):
        v = list(v.values())
    try:
        a = np.asarray(v, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return None
    return a


def pytest_assertrepr_compare(config, op, left, right):
    if op != "==":
        return None
    a, b = _floats(left), _floats(right)
    if a is None or b is None or a.shape != b.shape or a.size == 0:
        print(f"\nULPS-REPORT non-numeric: {str(left)[:150]!r} vs {str(right)[:150]!r}")
        return None
    ia, ib = a.view(np.int64), b.view(np.int64)
    ok = np.isfinite(a) & np.isfinite(b) & (np.sign(a) == np.sign(b))
    ulps = int(np.max(np.abs(ia[ok] - ib[ok]))) if ok.any() else -1
    with np.errstate(all="ignore"):
        rel = float(np.nanmax(np.abs(a - b) / np.maximum(np.abs(b), np.finfo(float).tiny)))
    n = int(np.sum(ia != ib))
    ab = float(np.nanmax(np.abs(a - b)))
    print(f"\nULPS-REPORT {n}/{a.size} differ, max ulps {ulps}, max rel {rel:.3g}, max abs {ab:.3g}")
    return None
