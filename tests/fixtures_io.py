"""Read binary array fixtures (format: tests/fixtures/README.md)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

_DTYPE = {"f8": "<f8", "i4": "<i4"}


def read_fixture(directory: str | Path) -> dict:
    """Return {name: ndarray} (dense: column-major order, as R) and, for each
    sparse matrix, {name: {"x", "i", "p", "shape"}} (0-based CSC, R's dgCMatrix)."""
    d = Path(directory)
    out: dict = {}
    for line in (d / "manifest.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        name, dtype, *dims = line.split()
        shape = tuple(int(x) for x in dims)
        if dtype == "csc":
            out[name] = {"x": out.pop(name + ".x"), "i": out.pop(name + ".i"),
                         "p": out.pop(name + ".p"), "shape": shape}
            continue
        a = np.fromfile(d / f"{name}.{dtype}", dtype=_DTYPE[dtype])
        if a.size != int(np.prod(shape)):
            raise ValueError(f"{name}: {a.size} values, manifest says {shape}")
        out[name] = a.reshape(shape, order="F")
    return out
