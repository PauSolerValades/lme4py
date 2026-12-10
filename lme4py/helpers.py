"""Small user-facing helpers of lme4 2.0-6 (Track Z2): ``getData``
(R/plot.R getData.merMod), ``fortify_merMod`` (R/plot.R fortify.merMod),
``rstandard`` (R/methods.R rstandard.glmerMod), ``mkVarCorr`` (R/VarCorr.R),
``getL`` (R/lmer.R, deprecated in R), ``getReCovs``/``anyStructured``
(R/covariance.R), ``glFormula`` (R/modular.R).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from .modular import LFormula


def getData(m) -> Mapping[str, Any]:
    """R ``getData(m)``: the data object the model was fitted to (``m@call$data``),
    the same Python object that was passed (DESIGN Z2-3)."""
    data = getattr(m, "call", {}).get("data")
    if data is None:
        raise ValueError("original data object 'NULL' not found; make sure it exists in "
                         "environment(formula()) of the model or re-load it into the "
                         "current environment")
    return data


def fortify_merMod(model, data: Mapping[str, Any] | None = None) -> dict:
    """R ``fortify.merMod(model, data = getData(model))``: the data's columns plus
    ``.fitted`` (``predict(model)``), ``.resid`` (``resid(model)``) and ``.scresid``
    (scaled Pearson residuals). A dict column -> values (R: data.frame; DESIGN Z2-3)."""
    from .accessors import residuals
    from .prediction import predict
    from .rformula import _nrow, data_column
    if data is None:
        data = getData(model)
    out = {k: data[k] for k in data}
    nrow = _nrow(data_column(out, next(iter(out)))) if out else 0
    for k, v in ((".fitted", predict(model)), (".resid", residuals(model)),
                 (".scresid", residuals(model, type="pearson", scaled=True))):
        if out and len(v) != nrow:                    # `$<-.data.frame`
            raise ValueError(f"replacement has {len(v)} rows, data has {nrow}")
        out[k] = v
    return out


def _r_sqrt(x: np.ndarray) -> np.ndarray:
    """R's vector sqrt(): NaN for negatives with R's warning "NaNs produced"."""
    with np.errstate(invalid="ignore"):
        r = np.sqrt(x)
    if np.any(np.isnan(r) & ~np.isnan(x)):
        warnings.warn("NaNs produced")
    return r


def rstandard(model, type: str = "pearson") -> np.ndarray:
    """R ``rstandard(model, type = c("pearson", "deviance"))``: lme4 has a method for
    glmer fits only (rstandard.glmerMod): residuals / (sigma * sqrt(1 - hatvalues));
    Inf -> NaN. For an lmer fit R has no method and stops."""
    from .accessors import _match_arg, residuals
    from .diagnostics import hatvalues
    from .inference import _obj_class
    if not getattr(model, "GLMM", False):
        raise TypeError("no applicable method for 'rstandard' applied to an object of "
                        f"class \"c('{_obj_class(model)}', 'merMod')\"")
    type = _match_arg(type, ("pearson", "deviance"))
    res = residuals(model, type=type)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = res / (model.sigma * _r_sqrt(1 - hatvalues(model)))
    res[np.isinf(res)] = np.nan
    return res


def mkVarCorr(sc: float, cnms, nc=None, theta=None, nms=None, reCovs=None,
              relReCovs: bool = True):
    """R ``mkVarCorr(sc, cnms, nc, theta, nms, reCovs, relReCovs)``: the VarCorr list
    from the pieces of a fit. ``cnms``: list of (name, columns) pairs or a dict; ``nms``
    defaults to its names. Returns ``VarCorrMerMod`` (R: a plain named list with attr
    ``sc``; ``useSc`` is set to ``relReCovs``, DESIGN Z2-4)."""
    from .accessors import VarCorrMerMod, VcMat, _tcrossprod, make_names
    from .modular import Covariance
    pairs = list(cnms.items()) if isinstance(cnms, Mapping) else [tuple(p) for p in cnms]
    lens = [len(c) for _, c in pairs]
    if nc is not None:
        nc = [int(k) for k in np.atleast_1d(nc)]
        if nc != lens:
            raise ValueError("'nc' and lengths(cnms) are inconsistent")
    else:
        nc = lens
    names = [g for g, _ in pairs]
    if nms is not None and list(nms) != names:
        raise ValueError("'nms' and names(cnms) are inconsistent")
    nms = names
    if reCovs is None:
        theta = np.asarray(theta, dtype=np.float64)
        sizes = [k * (k + 1) // 2 for k in nc]
        if len(theta) != sum(sizes):
            raise ValueError("length(theta) does not match lengths(cnms)")
        off = np.cumsum([0] + sizes)
        reCovs = [Covariance("us", k, par=theta[off[i]:off[i + 1]].copy())
                  for i, k in enumerate(nc)]
    if len(set(nms)) < len(nms):
        nms = make_names(nms, unique=True)
    groups = {}
    for nm, k, (_, cn), rc in zip(nms, nc, pairs, reCovs):
        Li = rc.getLambda()
        Si = (sc * sc) * _tcrossprod(Li) if relReCovs else _tcrossprod(Li)
        sd = np.sqrt(np.diag(Si))
        with np.errstate(invalid="ignore", divide="ignore"):
            cor = Si / sd[:, None] / sd[None, :]
        np.fill_diagonal(cor, 1.0)
        groups[nm] = VcMat(Si, dict(zip(cn, sd.tolist())), cor, list(cn), rc.vcmat_type)
    return VarCorrMerMod(groups, sc, relReCovs)


def getL(m):
    """R ``getL(m)`` (deprecated in lme4 2.0-6): ``getME(m, "L")`` with R's warning."""
    from .inference import getME
    warnings.warn("'getL' is deprecated.\nUse 'getME(., \"L\")' instead.\n"
                  "See help(\"Deprecated\")")
    return getME(m, "L")


def getReCovs(m) -> list:
    """R ``getReCovs(m)``: the fit's per-term ``Covariance`` objects (attr "reCovs")."""
    return m.reCovs


def anyStructured(m) -> bool:
    """R ``anyStructured(m)``: is any random-effects term not ``Covariance.us``?"""
    rc = getattr(m, "reCovs", None)
    return rc is not None and any(c.kind != "us" for c in rc)


@dataclass
class GlFormula(LFormula):
    """R ``glFormula()`` result: lFormula's pieces plus ``family`` (R has no REML
    element; ``REML`` is False here)."""
    family: Any = None


def glFormula(formula: str, data: Mapping[str, Any], family="gaussian", subset=None,
              weights=None, na_action: str = "na.omit", offset=None, contrasts=None,
              control=None):
    """R ``glFormula(formula, data, family, subset, weights, na.action, offset,
    contrasts, control)``: glmer's model construction without fitting. A gaussian
    identity family gives ``lFormula(...)`` (as R)."""
    from dataclasses import fields

    from .driver import glmerControl
    from .glmer import as_family
    from .modular import lFormula
    fam = as_family(family)
    kw = dict(contrasts=contrasts, subset=subset, weights=weights, na_action=na_action,
              offset=offset)
    if fam.family == "gaussian" and fam.link == "identity":
        return lFormula(formula, data, control=control, **kw)
    lf = lFormula(formula, data, REML=False, control=control or glmerControl(),
                  allow_matrix=True, **kw)
    return GlFormula(**{f.name: getattr(lf, f.name) for f in fields(LFormula)}, family=fam)


# ---- GQdk (lme4 R/sparsegrid.R) -----------------------------------------------------------

_GQN_LENGTHS = (25, 25, 25, 20, 14, 12, 10, 9, 8, 7, 6, 6, 6, 5, 5, 5, 5, 5, 5, 5)


_GQN_TABLE: dict | None = None


def _gqn_table() -> dict:
    """lme4's internal ``GQN`` (R/sysdata.rda) from the package data written by
    tools/gen_gqn_table.R (owner decision E8): (d, k) -> R's entry (2-D array, or 1-D
    where R stores a vector). It cannot be regenerated bitwise (DESIGN D37)."""
    global _GQN_TABLE
    if _GQN_TABLE is None:
        import zlib
        from pathlib import Path
        here = Path(__file__).parent / "data"
        vals = np.frombuffer(zlib.decompress((here / "GQN.f8.z").read_bytes()), dtype="<f8")
        table = {}
        for line in (here / "GQN.index").read_text().splitlines():
            if line.startswith("#"):
                continue
            d, k, nr, nc, off = (int(v) for v in line.split())
            n = nc if nr == 0 else nr * nc
            v = vals[off:off + n].astype(np.float64)
            table[(d, k)] = v if nr == 0 else v.reshape((nr, nc), order="F")
        _GQN_TABLE = table
    return _GQN_TABLE


def GQN(d: int, k: int) -> np.ndarray:
    """lme4's ``GQN[[d]][[k]]``: the non-redundant sparse-grid nodes (column 1:
    weight) of dimension ``d`` and order ``k`` (a copy)."""
    return _gqn_table()[(int(d), int(k))].copy()


def _gqn_default(d: int, k: int):
    return GQN(d, k)


def _as_char15(v: float) -> str:
    """as.character(<double>) as duplicated.matrix pastes it: 15 significant digits."""
    if v == 0:
        return "0"
    return "%.15g" % v


def GQdk(d: int = 1, k: int = 1, GQN=None) -> np.ndarray:
    """lme4 ``GQdk(d, k)``: the sparse-grid Gaussian quadrature nodes and weights in
    ``d`` dimensions at level ``k`` (rows: weight, then d coordinates). ``GQN``:
    a callable ``GQN(d, k)`` returning lme4's ``GQN[[d]][[k]]`` (a matrix, or a 1-D
    array where R stores a vector); default: lme4's table shipped with the package."""
    import itertools
    d, k = int(d), int(k)
    if not 0 < d:
        raise ValueError("0L < (d <- as.integer(d)[1]) is not TRUE")
    if not d <= 20:
        raise ValueError("d <= 20L is not TRUE")
    if not 0 < k:
        raise ValueError("0L < (k <- as.integer(k)[1]) is not TRUE")
    if not k <= _GQN_LENGTHS[d - 1]:
        raise ValueError("k <= length(GQNd <- GQN[[d]]) is not TRUE")
    G = np.asarray((GQN or _gqn_default)(d, k), dtype=np.float64)
    tmat = G.T if G.ndim == 2 else G[None, :]              # t(<vector>) is one row
    perms = [(0,) + p for p in itertools.permutations(range(1, d + 1))]   # c(1L, v), sorted
    if max(max(p) for p in perms) >= tmat.shape[0]:
        raise ValueError("subscript out of bounds")
    e2 = np.column_stack([tmat[list(p), :] for p in perms])
    signs = np.array(list(itertools.product((-1., 1.), repeat=d)))[:, ::-1]   # expand.grid
    ddf = np.column_stack([np.ones(len(signs)), signs]).T                    # t(cbind(1, dd))
    rows, seen = [], set()
    for i in range(ddf.shape[1]):
        block = (ddf[:, i][:, None] * e2).T
        for r in block:                                    # unique(rbind(res, ...))
            key = "\r".join(_as_char15(v) for v in r)
            if key not in seen:
                seen.add(key)
                rows.append(r)
    return np.array(rows)
