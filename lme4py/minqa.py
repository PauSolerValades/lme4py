"""minqa 1.2.8 ``bobyqa`` (M. J. D. Powell's BOBYQA, Fortran) ported to Python
for lme4's ``refitML()`` (Track M). Sources: minqa_1.2.8 tarball, R/minqa.R
(commonArgs, bobyqa), src/minqa.cpp (calfun, rval, bobyqa_cpp),
src/bobyqa.f, bobyqb.f, prelim.f, trsbox.f, altmov.f, updatebobyqa.f.

Bitwise intent: every Fortran statement keeps its operation order (gfortran
-O2 -march=nocona: no FMA, no reassociation), ``x**2`` is ``x*x``. Arrays keep
Fortran's 1-based indices (element 0 unused); the work array ``W`` of BOBYQB is
one flat list because TRSBOX / ALTMOV / UPDATEBOBYQA receive slices of it and
BOBYQB reads what they leave there.

RESCUE is not ported: minqa's rescue.f calls ``CALFUN(N, X, IPRINT)`` with an
undeclared (uninitialised) ``X`` (Powell's original passes ``W``), so R's
behaviour there is undefined; reaching it raises NotImplementedError.
"""
from __future__ import annotations

import math
import sys
from typing import Callable

import numpy as np

_DBL_MAX = 1.7976931348623157e308


def _z(n: int) -> list[float]:
    return [0.0] * (n + 1)


def _m(r: int, c: int) -> list[list[float]]:
    return [[0.0] * (c + 1) for _ in range(r + 1)]


def _max(*a: float) -> float:
    m = a[0]
    for v in a[1:]:
        if v > m:
            m = v
    return m


def _min(*a: float) -> float:
    m = a[0]
    for v in a[1:]:
        if v < m:
            m = v
    return m


class BobyqaError(Exception):
    pass


def _prelim(n, npt, x, xl, xu, rhobeg, calfun, maxfun, xbase, xpt, fval, gopt, hq, pq,
            bmat, zmat, ndim, sl, su):
    half, one, two, zero = 0.5, 1.0, 2.0, 0.0
    rhosq = rhobeg * rhobeg
    recip = one / rhosq
    np_ = n + 1
    for j in range(1, n + 1):
        xbase[j] = x[j]
        for k in range(1, npt + 1):
            xpt[k][j] = zero
        for i in range(1, ndim + 1):
            bmat[i][j] = zero
    for ih in range(1, (n * np_) // 2 + 1):
        hq[ih] = zero
    for k in range(1, npt + 1):
        pq[k] = zero
        for j in range(1, npt - np_ + 1):
            zmat[k][j] = zero
    nf = 0
    kopt = 0
    stepa = stepb = fbeg = 0.0
    ipt = jpt = 0
    while True:                                   # label 50
        nfm = nf
        nfx = nf - n
        nf = nf + 1
        if nfm <= 2 * n:
            if 1 <= nfm <= n:
                stepa = rhobeg
                if su[nfm] == zero:
                    stepa = -stepa
                xpt[nf][nfm] = stepa
            elif nfm > n:
                stepa = xpt[nf - n][nfx]
                stepb = -rhobeg
                if sl[nfx] == zero:
                    stepb = _min(two * rhobeg, su[nfx])
                if su[nfx] == zero:
                    stepb = _max(-two * rhobeg, sl[nfx])
                xpt[nf][nfx] = stepb
        else:
            itemp = (nfm - np_) // n
            jpt = nfm - itemp * n - n
            ipt = jpt + itemp
            if ipt > n:
                itemp = jpt
                jpt = ipt - n
                ipt = itemp
            xpt[nf][ipt] = xpt[ipt + 1][ipt]
            xpt[nf][jpt] = xpt[jpt + 1][jpt]
        for j in range(1, n + 1):
            x[j] = _min(_max(xl[j], xbase[j] + xpt[nf][j]), xu[j])
            if xpt[nf][j] == sl[j]:
                x[j] = xl[j]
            if xpt[nf][j] == su[j]:
                x[j] = xu[j]
        f = calfun(x)
        fval[nf] = f
        if nf == 1:
            fbeg = f
            kopt = 1
        elif f < fval[kopt]:
            kopt = nf
        if nf <= 2 * n + 1:
            if 2 <= nf <= n + 1:
                gopt[nfm] = (f - fbeg) / stepa
                if npt < nf + n:
                    bmat[1][nfm] = -one / stepa
                    bmat[nf][nfm] = one / stepa
                    bmat[npt + nfm][nfm] = -half * rhosq
            elif nf >= n + 2:
                ih = (nfx * (nfx + 1)) // 2
                temp = (f - fbeg) / stepb
                diff = stepb - stepa
                hq[ih] = two * (temp - gopt[nfx]) / diff
                gopt[nfx] = (gopt[nfx] * stepb - temp * stepa) / diff
                if stepa * stepb < zero:
                    if f < fval[nf - n]:
                        fval[nf] = fval[nf - n]
                        fval[nf - n] = f
                        if kopt == nf:
                            kopt = nf - n
                        xpt[nf - n][nfx] = stepb
                        xpt[nf][nfx] = stepa
                bmat[1][nfx] = -(stepa + stepb) / (stepa * stepb)
                bmat[nf][nfx] = -half / xpt[nf - n][nfx]
                bmat[nf - n][nfx] = -bmat[1][nfx] - bmat[nf][nfx]
                zmat[1][nfx] = math.sqrt(two) / (stepa * stepb)
                zmat[nf][nfx] = math.sqrt(half) / rhosq
                zmat[nf - n][nfx] = -zmat[1][nfx] - zmat[nf][nfx]
        else:
            ih = (ipt * (ipt - 1)) // 2 + jpt
            zmat[1][nfx] = recip
            zmat[nf][nfx] = recip
            zmat[ipt + 1][nfx] = -recip
            zmat[jpt + 1][nfx] = -recip
            temp = xpt[nf][ipt] * xpt[nf][jpt]
            hq[ih] = (fbeg - fval[ipt + 1] - fval[jpt + 1] + f) / temp
        if not (nf < npt and nf < maxfun):
            return nf, kopt


def _trsbox(n, npt, xpt, xopt, gopt, hq, pq, sl, su, delta, xnew, d, w, ig, ixb, is_, ihs, ihr):
    """TRSBOX; GNEW, XBDI, S, HS, HRED are w[base + i]. Returns (dsq, crvmin)."""
    half, one, onemin, zero = 0.5, 1.0, -1.0, 0.0
    iterc = 0
    nact = 0
    for i in range(1, n + 1):
        w[ixb + i] = zero
        if xopt[i] <= sl[i]:
            if gopt[i] >= zero:
                w[ixb + i] = onemin
        elif xopt[i] >= su[i]:
            if gopt[i] <= zero:
                w[ixb + i] = one
        if w[ixb + i] != zero:
            nact = nact + 1
        d[i] = zero
        w[ig + i] = gopt[i]
    delsq = delta * delta
    qred = zero
    crvmin = onemin
    beta = gredsq = stepsq = zero
    itermax = itcsav = 0
    resid = ds = shs = blen = stplen = sdec = ggsav = zero
    iact = 0
    dredsq = dredg = sredg = angbd = xsav = zero
    rdprev = rdnext = zero
    label = 20
    while True:
        if label == 20:
            beta = zero
            label = 30
        if label == 30:
            stepsq = zero
            for i in range(1, n + 1):
                if w[ixb + i] != zero:
                    w[is_ + i] = zero
                elif beta == zero:
                    w[is_ + i] = -w[ig + i]
                else:
                    w[is_ + i] = beta * w[is_ + i] - w[ig + i]
                stepsq = stepsq + w[is_ + i] * w[is_ + i]
            if stepsq == zero:
                label = 190
                continue
            if beta == zero:
                gredsq = stepsq
                itermax = iterc + n - nact
            if gredsq * delsq <= 1.0e-4 * qred * qred:
                label = 190
                continue
            label = 210
            continue
        if label == 50:
            resid = delsq
            ds = zero
            shs = zero
            for i in range(1, n + 1):
                if w[ixb + i] == zero:
                    resid = resid - d[i] * d[i]
                    ds = ds + w[is_ + i] * d[i]
                    shs = shs + w[is_ + i] * w[ihs + i]
            if resid <= zero:
                label = 90
                continue
            temp = math.sqrt(stepsq * resid + ds * ds)
            if ds < zero:
                blen = (temp - ds) / stepsq
            else:
                blen = resid / (temp + ds)
            stplen = blen
            if shs > zero:
                stplen = _min(blen, gredsq / shs)
            iact = 0
            for i in range(1, n + 1):
                if w[is_ + i] != zero:
                    xsum = xopt[i] + d[i]
                    if w[is_ + i] > zero:
                        temp = (su[i] - xsum) / w[is_ + i]
                    else:
                        temp = (sl[i] - xsum) / w[is_ + i]
                    if temp < stplen:
                        stplen = temp
                        iact = i
            sdec = zero
            if stplen > zero:
                iterc = iterc + 1
                temp = shs / stepsq
                if iact == 0 and temp > zero:
                    crvmin = _min(crvmin, temp)
                    if crvmin == onemin:
                        crvmin = temp
                ggsav = gredsq
                gredsq = zero
                for i in range(1, n + 1):
                    w[ig + i] = w[ig + i] + stplen * w[ihs + i]
                    if w[ixb + i] == zero:
                        gredsq = gredsq + w[ig + i] * w[ig + i]
                    d[i] = d[i] + stplen * w[is_ + i]
                sdec = _max(stplen * (ggsav - half * stplen * shs), zero)
                qred = qred + sdec
            if iact > 0:
                nact = nact + 1
                w[ixb + iact] = one
                if w[is_ + iact] < zero:
                    w[ixb + iact] = onemin
                delsq = delsq - d[iact] * d[iact]
                if delsq <= zero:
                    label = 90
                    continue
                label = 20
                continue
            if stplen < blen:
                if iterc == itermax:
                    label = 190
                    continue
                if sdec <= 0.01 * qred:
                    label = 190
                    continue
                beta = gredsq / ggsav
                label = 30
                continue
            label = 90
        if label == 90:
            crvmin = zero
            label = 100
        if label == 100:
            if nact >= n - 1:
                label = 190
                continue
            dredsq = zero
            dredg = zero
            gredsq = zero
            for i in range(1, n + 1):
                if w[ixb + i] == zero:
                    dredsq = dredsq + d[i] * d[i]
                    dredg = dredg + d[i] * w[ig + i]
                    gredsq = gredsq + w[ig + i] * w[ig + i]
                    w[is_ + i] = d[i]
                else:
                    w[is_ + i] = zero
            itcsav = iterc
            label = 210
            continue
        if label == 120:
            iterc = iterc + 1
            temp = gredsq * dredsq - dredg * dredg
            if temp <= 1.0e-4 * qred * qred:
                label = 190
                continue
            temp = math.sqrt(temp)
            for i in range(1, n + 1):
                if w[ixb + i] == zero:
                    w[is_ + i] = (dredg * d[i] - dredsq * w[ig + i]) / temp
                else:
                    w[is_ + i] = zero
            sredg = -temp
            angbd = one
            iact = 0
            jump = False
            for i in range(1, n + 1):
                if w[ixb + i] == zero:
                    tempa = xopt[i] + d[i] - sl[i]
                    tempb = su[i] - xopt[i] - d[i]
                    if tempa <= zero:
                        nact = nact + 1
                        w[ixb + i] = onemin
                        jump = True
                        break
                    elif tempb <= zero:
                        nact = nact + 1
                        w[ixb + i] = one
                        jump = True
                        break
                    ssq = d[i] * d[i] + w[is_ + i] * w[is_ + i]
                    t = xopt[i] - sl[i]
                    temp = ssq - t * t
                    if temp > zero:
                        temp = math.sqrt(temp) - w[is_ + i]
                        if angbd * temp > tempa:
                            angbd = tempa / temp
                            iact = i
                            xsav = onemin
                    t = su[i] - xopt[i]
                    temp = ssq - t * t
                    if temp > zero:
                        temp = math.sqrt(temp) + w[is_ + i]
                        if angbd * temp > tempb:
                            angbd = tempb / temp
                            iact = i
                            xsav = one
            label = 100 if jump else 210
            continue
        if label == 150:
            shs = zero
            dhs = zero
            dhd = zero
            for i in range(1, n + 1):
                if w[ixb + i] == zero:
                    shs = shs + w[is_ + i] * w[ihs + i]
                    dhs = dhs + d[i] * w[ihs + i]
                    dhd = dhd + d[i] * w[ihr + i]
            redmax = zero
            isav = 0
            redsav = zero
            iu = int(17.0 * angbd + 3.1)
            angt = zero
            for i in range(1, iu + 1):
                angt = angbd * float(i) / float(iu)
                sth = (angt + angt) / (one + angt * angt)
                temp = shs + angt * (angt * dhd - dhs - dhs)
                rednew = sth * (angt * dredg - sredg - half * sth * temp)
                if rednew > redmax:
                    redmax = rednew
                    isav = i
                    rdprev = redsav
                elif i == isav + 1:
                    rdnext = rednew
                redsav = rednew
            if isav == 0:
                label = 190
                continue
            if isav < iu:
                temp = (rdnext - rdprev) / (redmax + redmax - rdprev - rdnext)
                angt = angbd * (float(isav) + half * temp) / float(iu)
            cth = (one - angt * angt) / (one + angt * angt)
            sth = (angt + angt) / (one + angt * angt)
            temp = shs + angt * (angt * dhd - dhs - dhs)
            sdec = sth * (angt * dredg - sredg - half * sth * temp)
            if sdec <= zero:
                label = 190
                continue
            dredg = zero
            gredsq = zero
            for i in range(1, n + 1):
                w[ig + i] = w[ig + i] + (cth - one) * w[ihr + i] + sth * w[ihs + i]
                if w[ixb + i] == zero:
                    d[i] = cth * d[i] + sth * w[is_ + i]
                    dredg = dredg + d[i] * w[ig + i]
                    gredsq = gredsq + w[ig + i] * w[ig + i]
                w[ihr + i] = cth * w[ihr + i] + sth * w[ihs + i]
            qred = qred + sdec
            if iact > 0 and isav == iu:
                nact = nact + 1
                w[ixb + iact] = xsav
                label = 100
                continue
            if sdec > 0.01 * qred:
                label = 120
                continue
            label = 190
        if label == 190:
            dsq = zero
            for i in range(1, n + 1):
                xnew[i] = _max(_min(xopt[i] + d[i], su[i]), sl[i])
                if w[ixb + i] == onemin:
                    xnew[i] = sl[i]
                if w[ixb + i] == one:
                    xnew[i] = su[i]
                d[i] = xnew[i] - xopt[i]
                dsq = dsq + d[i] * d[i]
            return dsq, crvmin
        if label == 210:
            ih = 0
            for j in range(1, n + 1):
                w[ihs + j] = zero
                for i in range(1, j + 1):
                    ih = ih + 1
                    if i < j:
                        w[ihs + j] = w[ihs + j] + hq[ih] * w[is_ + i]
                    w[ihs + i] = w[ihs + i] + hq[ih] * w[is_ + j]
            for k in range(1, npt + 1):
                if pq[k] != zero:
                    temp = zero
                    for j in range(1, n + 1):
                        temp = temp + xpt[k][j] * w[is_ + j]
                    temp = temp * pq[k]
                    for i in range(1, n + 1):
                        w[ihs + i] = w[ihs + i] + temp * xpt[k][i]
            if crvmin != zero:
                label = 50
                continue
            if iterc > itcsav:
                label = 150
                continue
            for i in range(1, n + 1):
                w[ihr + i] = w[ihs + i]
            label = 120
            continue


def _altmov(n, npt, xpt, xopt, bmat, zmat, sl, su, kopt, knew, adelt, xnew, xalt,
            w, igl, ihc, iw):
    """ALTMOV; GLAG, HCOL, W are w[base + i]. Returns (alpha, cauchy)."""
    half, one, zero = 0.5, 1.0, 0.0
    const = one + math.sqrt(2.0)
    for k in range(1, npt + 1):
        w[ihc + k] = zero
    for j in range(1, npt - n - 1 + 1):
        temp = zmat[knew][j]
        for k in range(1, npt + 1):
            w[ihc + k] = w[ihc + k] + temp * zmat[k][j]
    alpha = w[ihc + knew]
    ha = half * alpha
    for i in range(1, n + 1):
        w[igl + i] = bmat[knew][i]
    for k in range(1, npt + 1):
        temp = zero
        for j in range(1, n + 1):
            temp = temp + xpt[k][j] * xopt[j]
        temp = w[ihc + k] * temp
        for i in range(1, n + 1):
            w[igl + i] = w[igl + i] + temp * xpt[k][i]
    presav = zero
    ksav = 0
    stpsav = zero
    for k in range(1, npt + 1):
        if k == kopt:
            continue
        dderiv = zero
        distsq = zero
        for i in range(1, n + 1):
            temp = xpt[k][i] - xopt[i]
            dderiv = dderiv + w[igl + i] * temp
            distsq = distsq + temp * temp
        subd = adelt / math.sqrt(distsq)
        slbd = -subd
        sumin = _min(one, subd)
        for i in range(1, n + 1):
            temp = xpt[k][i] - xopt[i]
            if temp > zero:
                if slbd * temp < sl[i] - xopt[i]:
                    slbd = (sl[i] - xopt[i]) / temp
                if subd * temp > su[i] - xopt[i]:
                    subd = _max(sumin, (su[i] - xopt[i]) / temp)
            elif temp < zero:
                if slbd * temp > su[i] - xopt[i]:
                    slbd = (su[i] - xopt[i]) / temp
                if subd * temp < sl[i] - xopt[i]:
                    subd = _max(sumin, (sl[i] - xopt[i]) / temp)
        # (ISBD/IBDSAV: tracked in the Fortran, then discarded by minqa's IBDSAV=0)
        if k == knew:
            diff = dderiv - one
            step = slbd
            vlag = slbd * (dderiv - slbd * diff)
            temp = subd * (dderiv - subd * diff)
            if abs(temp) > abs(vlag):
                step = subd
                vlag = temp
            tempd = half * dderiv
            tempa = tempd - diff * slbd
            tempb = tempd - diff * subd
            if tempa * tempb < zero:
                temp = tempd * tempd / diff
                if abs(temp) > abs(vlag):
                    step = tempd / diff
                    vlag = temp
        else:
            step = slbd
            vlag = slbd * (one - slbd)
            temp = subd * (one - subd)
            if abs(temp) > abs(vlag):
                step = subd
                vlag = temp
            if subd > half:
                if abs(vlag) < 0.25:
                    step = half
                    vlag = 0.25
            vlag = vlag * dderiv
        temp = step * (one - step) * distsq
        predsq = vlag * vlag * (vlag * vlag + ha * temp * temp)
        if predsq > presav:
            presav = predsq
            ksav = k
            stpsav = step
    ibdsav = 0                                  # minqa's altmov.f resets it here
    for i in range(1, n + 1):
        temp = xopt[i] + stpsav * (xpt[ksav][i] - xopt[i])
        xnew[i] = _max(sl[i], _min(su[i], temp))
    if ibdsav < 0:
        xnew[-ibdsav] = sl[-ibdsav]
    if ibdsav > 0:
        xnew[ibdsav] = su[ibdsav]
    bigstp = adelt + adelt
    iflag = 0
    csave = zero
    while True:                                 # label 100
        wfixsq = zero
        ggfree = zero
        for i in range(1, n + 1):
            w[iw + i] = zero
            tempa = _min(xopt[i] - sl[i], w[igl + i])
            tempb = _max(xopt[i] - su[i], w[igl + i])
            if tempa > zero or tempb < zero:
                w[iw + i] = bigstp
                ggfree = ggfree + w[igl + i] * w[igl + i]
        if ggfree == zero:
            return alpha, zero
        step = zero
        while True:                             # label 120
            temp = adelt * adelt - wfixsq
            if temp > zero:
                wsqsav = wfixsq
                step = math.sqrt(temp / ggfree)
                ggfree = zero
                for i in range(1, n + 1):
                    if w[iw + i] == bigstp:
                        temp = xopt[i] - step * w[igl + i]
                        if temp <= sl[i]:
                            w[iw + i] = sl[i] - xopt[i]
                            wfixsq = wfixsq + w[iw + i] * w[iw + i]
                        elif temp >= su[i]:
                            w[iw + i] = su[i] - xopt[i]
                            wfixsq = wfixsq + w[iw + i] * w[iw + i]
                        else:
                            ggfree = ggfree + w[igl + i] * w[igl + i]
                if wfixsq > wsqsav and ggfree > zero:
                    continue
            break
        gw = zero
        for i in range(1, n + 1):
            if w[iw + i] == bigstp:
                w[iw + i] = -step * w[igl + i]
                xalt[i] = _max(sl[i], _min(su[i], xopt[i] + w[iw + i]))
            elif w[iw + i] == zero:
                xalt[i] = xopt[i]
            elif w[igl + i] > zero:
                xalt[i] = sl[i]
            else:
                xalt[i] = su[i]
            gw = gw + w[igl + i] * w[iw + i]
        curv = zero
        for k in range(1, npt + 1):
            temp = zero
            for j in range(1, n + 1):
                temp = temp + xpt[k][j] * w[iw + j]
            curv = curv + w[ihc + k] * temp * temp
        if iflag == 1:
            curv = -curv
        if curv > -gw and curv < -const * gw:
            scale = -gw / curv
            for i in range(1, n + 1):
                temp = xopt[i] + scale * w[iw + i]
                xalt[i] = _max(sl[i], _min(su[i], temp))
            t = half * gw * scale
            cauchy = t * t
        else:
            t = gw + half * curv
            cauchy = t * t
        if iflag == 0:
            for i in range(1, n + 1):
                w[igl + i] = -w[igl + i]
                w[iw + n + i] = xalt[i]
            csave = cauchy
            iflag = 1
            continue
        if csave > cauchy:
            for i in range(1, n + 1):
                xalt[i] = w[iw + n + i]
            cauchy = csave
        return alpha, cauchy


def _update(n, npt, bmat, zmat, vlag, beta, denom, knew, w):
    one, zero = 1.0, 0.0
    nptm = npt - n - 1
    ztest = zero
    for k in range(1, npt + 1):
        for j in range(1, nptm + 1):
            ztest = _max(ztest, abs(zmat[k][j]))
    ztest = 1.0e-20 * ztest
    for j in range(2, nptm + 1):
        if abs(zmat[knew][j]) > ztest:
            a, b = zmat[knew][1], zmat[knew][j]
            temp = math.sqrt(a * a + b * b)
            tempa = zmat[knew][1] / temp
            tempb = zmat[knew][j] / temp
            for i in range(1, npt + 1):
                temp = tempa * zmat[i][1] + tempb * zmat[i][j]
                zmat[i][j] = tempa * zmat[i][j] - tempb * zmat[i][1]
                zmat[i][1] = temp
        zmat[knew][j] = zero
    for i in range(1, npt + 1):
        w[i] = zmat[knew][1] * zmat[i][1]
    alpha = w[knew]
    tau = vlag[knew]
    vlag[knew] = vlag[knew] - one
    temp = math.sqrt(denom)
    tempb = zmat[knew][1] / temp
    tempa = tau / temp
    for i in range(1, npt + 1):
        zmat[i][1] = tempa * zmat[i][1] - tempb * vlag[i]
    for j in range(1, n + 1):
        jp = npt + j
        w[jp] = bmat[knew][j]
        tempa = (alpha * vlag[jp] - tau * w[jp]) / denom
        tempb = (-beta * w[jp] - tau * vlag[jp]) / denom
        for i in range(1, jp + 1):
            bmat[i][j] = bmat[i][j] + tempa * vlag[i] + tempb * w[i]
            if i > npt:
                bmat[jp][i - npt] = bmat[i][j]


def _minqit(iprint, rho, nf, fopt, n, xbase, xopt) -> None:
    """minqa.cpp minqit: iteration output when rho changes and iprint >= 2 (Rprintf)."""
    if iprint >= 2:
        sys.stdout.write("rho: %#8.2g eval: %3d fn: %#12g par:" % (rho, nf, fopt)
                         + "".join("%#8g " % (xbase[i] + xopt[i]) for i in range(1, n + 1))
                         + "\n")


def _minqir(iprint, f, nf, n, x) -> None:
    """minqa.cpp minqir: output at return when iprint > 0 (Rprintf)."""
    if iprint > 0:
        sys.stdout.write("At return\neval: %3d fn: %#14.8g par:" % (nf, f)
                         + "".join(" %#8g" % x[i] for i in range(1, n + 1)) + "\n")


def _bobyqb(n, npt, x, xl, xu, rhobeg, rhoend, maxfun, calfun, sl, su, iprint=0):
    """BOBYQB. Returns ierr (0, 320, 390, 430); x holds the result."""
    half, one, ten, tenth, two, zero = 0.5, 1.0, 10.0, 0.1, 2.0, 0.0
    np_ = n + 1
    nptm = npt - np_
    nh = (n * np_) // 2
    ndim = npt + n
    xbase, xopt, gopt, hq, pq = _z(n), _z(n), _z(n), _z(nh), _z(npt)
    fval = _z(npt)
    xpt, bmat, zmat = _m(npt, n), _m(ndim, n), _m(npt, max(nptm, 1))
    xnew, xalt, d, vlag = _z(n), _z(n), _z(n), _z(ndim)
    w = _z(3 * ndim + 6 * n + npt)
    ierr = 0
    nf, kopt = _prelim(n, npt, x, xl, xu, rhobeg, calfun, maxfun, xbase, xpt, fval, gopt,
                       hq, pq, bmat, zmat, ndim, sl, su)
    xoptsq = zero
    for i in range(1, n + 1):
        xopt[i] = xpt[kopt][i]
        xoptsq = xoptsq + xopt[i] * xopt[i]
    fsave = fval[1]
    f = zero
    label = 20
    if nf < npt:
        ierr = 390
        label = 720
    kbase = 1
    rho = rhobeg
    delta = rho
    nresc = nf
    ntrits = 0
    diffa = diffb = diffc = zero
    itest = 0
    nfsav = nf
    dsq = crvmin = dnorm = distsq = ratio = zero
    knew = 0
    adelt = alpha = cauchy = beta = denom = vquad = diff = fopt = zero
    while True:
        if label == 20:
            if kopt != kbase:
                ih = 0
                for j in range(1, n + 1):
                    for i in range(1, j + 1):
                        ih = ih + 1
                        if i < j:
                            gopt[j] = gopt[j] + hq[ih] * xopt[i]
                        gopt[i] = gopt[i] + hq[ih] * xopt[j]
                if nf > npt:
                    for k in range(1, npt + 1):
                        temp = zero
                        for j in range(1, n + 1):
                            temp = temp + xpt[k][j] * xopt[j]
                        temp = pq[k] * temp
                        for i in range(1, n + 1):
                            gopt[i] = gopt[i] + temp * xpt[k][i]
            label = 60
        if label == 60:
            dsq, crvmin = _trsbox(n, npt, xpt, xopt, gopt, hq, pq, sl, su, delta, xnew, d,
                                  w, 0, np_ - 1, np_ + n - 1, np_ + 2 * n - 1, np_ + 3 * n - 1)
            dnorm = _min(delta, math.sqrt(dsq))
            if dnorm < half * rho:
                ntrits = -1
                t = ten * rho
                distsq = t * t
                if nf <= nfsav + 2:
                    label = 650
                    continue
                errbig = _max(diffa, diffb, diffc)
                frhosq = 0.125 * rho * rho
                if crvmin > zero and errbig > frhosq * crvmin:
                    label = 650
                    continue
                bdtol = errbig / rho
                go650 = False
                for j in range(1, n + 1):
                    bdtest = bdtol
                    if xnew[j] == sl[j]:
                        bdtest = w[j]
                    if xnew[j] == su[j]:
                        bdtest = -w[j]
                    if bdtest < bdtol:
                        curv = hq[(j + j * j) // 2]
                        for k in range(1, npt + 1):
                            curv = curv + pq[k] * (xpt[k][j] * xpt[k][j])
                        bdtest = bdtest + half * curv * rho
                        if bdtest < bdtol:
                            go650 = True
                            break
                label = 650 if go650 else 680
                continue
            ntrits = ntrits + 1
            label = 90
        if label == 90:
            if dsq <= 1.0e-3 * xoptsq:
                fracsq = 0.25 * xoptsq
                sumpq = zero
                for k in range(1, npt + 1):
                    sumpq = sumpq + pq[k]
                    sum_ = -half * xoptsq
                    for i in range(1, n + 1):
                        sum_ = sum_ + xpt[k][i] * xopt[i]
                    w[npt + k] = sum_
                    temp = fracsq - half * sum_
                    for i in range(1, n + 1):
                        w[i] = bmat[k][i]
                        vlag[i] = sum_ * xpt[k][i] + temp * xopt[i]
                        ip = npt + i
                        for j in range(1, i + 1):
                            bmat[ip][j] = bmat[ip][j] + w[i] * vlag[j] + vlag[i] * w[j]
                for jj in range(1, nptm + 1):
                    sumz = zero
                    sumw = zero
                    for k in range(1, npt + 1):
                        sumz = sumz + zmat[k][jj]
                        vlag[k] = w[npt + k] * zmat[k][jj]
                        sumw = sumw + vlag[k]
                    for j in range(1, n + 1):
                        sum_ = (fracsq * sumz - half * sumw) * xopt[j]
                        for k in range(1, npt + 1):
                            sum_ = sum_ + vlag[k] * xpt[k][j]
                        w[j] = sum_
                        for k in range(1, npt + 1):
                            bmat[k][j] = bmat[k][j] + sum_ * zmat[k][jj]
                    for i in range(1, n + 1):
                        ip = i + npt
                        temp = w[i]
                        for j in range(1, i + 1):
                            bmat[ip][j] = bmat[ip][j] + temp * w[j]
                ih = 0
                for j in range(1, n + 1):
                    w[j] = -half * sumpq * xopt[j]
                    for k in range(1, npt + 1):
                        w[j] = w[j] + pq[k] * xpt[k][j]
                        xpt[k][j] = xpt[k][j] - xopt[j]
                    for i in range(1, j + 1):
                        ih = ih + 1
                        hq[ih] = hq[ih] + w[i] * xopt[j] + xopt[i] * w[j]
                        bmat[npt + i][j] = bmat[npt + j][i]
                for i in range(1, n + 1):
                    xbase[i] = xbase[i] + xopt[i]
                    xnew[i] = xnew[i] - xopt[i]
                    sl[i] = sl[i] - xopt[i]
                    su[i] = su[i] - xopt[i]
                    xopt[i] = zero
                xoptsq = zero
            label = 210 if ntrits == 0 else 230
            continue
        if label == 190:
            raise NotImplementedError(
                "minqa bobyqa reached RESCUE (denominator cancellation); minqa's rescue.f "
                "evaluates an uninitialised X there, so R's result is undefined")
        if label == 210:
            alpha, cauchy = _altmov(n, npt, xpt, xopt, bmat, zmat, sl, su, kopt, knew, adelt,
                                    xnew, xalt, w, 0, np_ - 1, ndim)
            for i in range(1, n + 1):
                d[i] = xnew[i] - xopt[i]
            label = 230
        if label == 230:
            for k in range(1, npt + 1):
                suma = zero
                sumb = zero
                sum_ = zero
                for j in range(1, n + 1):
                    suma = suma + xpt[k][j] * d[j]
                    sumb = sumb + xpt[k][j] * xopt[j]
                    sum_ = sum_ + bmat[k][j] * d[j]
                w[k] = suma * (half * suma + sumb)
                vlag[k] = sum_
                w[npt + k] = suma
            beta = zero
            for jj in range(1, nptm + 1):
                sum_ = zero
                for k in range(1, npt + 1):
                    sum_ = sum_ + zmat[k][jj] * w[k]
                beta = beta - sum_ * sum_
                for k in range(1, npt + 1):
                    vlag[k] = vlag[k] + sum_ * zmat[k][jj]
            dsq = zero
            bsum = zero
            dx = zero
            for j in range(1, n + 1):
                dsq = dsq + d[j] * d[j]
                sum_ = zero
                for k in range(1, npt + 1):
                    sum_ = sum_ + w[k] * bmat[k][j]
                bsum = bsum + sum_ * d[j]
                jp = npt + j
                for i in range(1, n + 1):
                    sum_ = sum_ + bmat[jp][i] * d[i]
                vlag[jp] = sum_
                bsum = bsum + sum_ * d[j]
                dx = dx + d[j] * xopt[j]
            beta = dx * dx + dsq * (xoptsq + dx + dx + half * dsq) + beta - bsum
            vlag[kopt] = vlag[kopt] + one
            if ntrits == 0:
                denom = vlag[knew] * vlag[knew] + alpha * beta
                if denom < cauchy and cauchy > zero:
                    for i in range(1, n + 1):
                        xnew[i] = xalt[i]
                        d[i] = xnew[i] - xopt[i]
                    cauchy = zero
                    label = 230
                    continue
                if denom <= half * (vlag[knew] * vlag[knew]):
                    if nf > nresc:
                        label = 190
                        continue
                    ierr = 320
                    label = 720
                    continue
            else:
                delsq = delta * delta
                scaden = zero
                biglsq = zero
                knew = 0
                for k in range(1, npt + 1):
                    if k == kopt:
                        continue
                    hdiag = zero
                    for jj in range(1, nptm + 1):
                        hdiag = hdiag + zmat[k][jj] * zmat[k][jj]
                    den = beta * hdiag + vlag[k] * vlag[k]
                    distsq = zero
                    for j in range(1, n + 1):
                        t = xpt[k][j] - xopt[j]
                        distsq = distsq + t * t
                    t = distsq / delsq
                    temp = _max(one, t * t)
                    if temp * den > scaden:
                        scaden = temp * den
                        knew = k
                        denom = den
                    biglsq = _max(biglsq, temp * (vlag[k] * vlag[k]))
                if scaden <= half * biglsq:
                    if nf > nresc:
                        label = 190
                        continue
                    ierr = 320
                    label = 720
                    continue
            label = 360
        if label == 360:
            for i in range(1, n + 1):
                x[i] = _min(_max(xl[i], xbase[i] + xnew[i]), xu[i])
                if xnew[i] == sl[i]:
                    x[i] = xl[i]
                if xnew[i] == su[i]:
                    x[i] = xu[i]
            if nf >= maxfun:
                ierr = 390
                label = 720
                continue
            nf = nf + 1
            f = calfun(x)
            if ntrits == -1:
                fsave = f
                label = 720
                continue
            fopt = fval[kopt]
            vquad = zero
            ih = 0
            for j in range(1, n + 1):
                vquad = vquad + d[j] * gopt[j]
                for i in range(1, j + 1):
                    ih = ih + 1
                    temp = d[i] * d[j]
                    if i == j:
                        temp = half * temp
                    vquad = vquad + hq[ih] * temp
            for k in range(1, npt + 1):
                vquad = vquad + half * pq[k] * (w[npt + k] * w[npt + k])
            diff = f - fopt - vquad
            diffc = diffb
            diffb = diffa
            diffa = abs(diff)
            if dnorm > rho:
                nfsav = nf
            if ntrits > 0:
                if vquad >= zero:
                    ierr = 430
                    label = 720
                    continue
                ratio = (f - fopt) / vquad
                if ratio <= tenth:
                    delta = _min(half * delta, dnorm)
                elif ratio <= 0.7:
                    delta = _max(half * delta, dnorm)
                else:
                    delta = _max(half * delta, dnorm + dnorm)
                if delta <= 1.5 * rho:
                    delta = rho
                if f < fopt:
                    ksav = knew
                    densav = denom
                    delsq = delta * delta
                    scaden = zero
                    biglsq = zero
                    knew = 0
                    for k in range(1, npt + 1):
                        hdiag = zero
                        for jj in range(1, nptm + 1):
                            hdiag = hdiag + zmat[k][jj] * zmat[k][jj]
                        den = beta * hdiag + vlag[k] * vlag[k]
                        distsq = zero
                        for j in range(1, n + 1):
                            t = xpt[k][j] - xnew[j]
                            distsq = distsq + t * t
                        t = distsq / delsq
                        temp = _max(one, t * t)
                        if temp * den > scaden:
                            scaden = temp * den
                            knew = k
                            denom = den
                        biglsq = _max(biglsq, temp * (vlag[k] * vlag[k]))
                    if scaden <= half * biglsq:
                        knew = ksav
                        denom = densav
            _update(n, npt, bmat, zmat, vlag, beta, denom, knew, w)
            ih = 0
            pqold = pq[knew]
            pq[knew] = zero
            for i in range(1, n + 1):
                temp = pqold * xpt[knew][i]
                for j in range(1, i + 1):
                    ih = ih + 1
                    hq[ih] = hq[ih] + temp * xpt[knew][j]
            for jj in range(1, nptm + 1):
                temp = diff * zmat[knew][jj]
                for k in range(1, npt + 1):
                    pq[k] = pq[k] + temp * zmat[k][jj]
            fval[knew] = f
            for i in range(1, n + 1):
                xpt[knew][i] = xnew[i]
                w[i] = bmat[knew][i]
            for k in range(1, npt + 1):
                suma = zero
                for jj in range(1, nptm + 1):
                    suma = suma + zmat[knew][jj] * zmat[k][jj]
                sumb = zero
                for j in range(1, n + 1):
                    sumb = sumb + xpt[k][j] * xopt[j]
                temp = suma * sumb
                for i in range(1, n + 1):
                    w[i] = w[i] + temp * xpt[k][i]
            for i in range(1, n + 1):
                gopt[i] = gopt[i] + diff * w[i]
            if f < fopt:
                kopt = knew
                xoptsq = zero
                ih = 0
                for j in range(1, n + 1):
                    xopt[j] = xnew[j]
                    xoptsq = xoptsq + xopt[j] * xopt[j]
                    for i in range(1, j + 1):
                        ih = ih + 1
                        if i < j:
                            gopt[j] = gopt[j] + hq[ih] * d[i]
                        gopt[i] = gopt[i] + hq[ih] * d[j]
                for k in range(1, npt + 1):
                    temp = zero
                    for j in range(1, n + 1):
                        temp = temp + xpt[k][j] * d[j]
                    temp = pq[k] * temp
                    for i in range(1, n + 1):
                        gopt[i] = gopt[i] + temp * xpt[k][i]
            if ntrits > 0:
                for k in range(1, npt + 1):
                    vlag[k] = fval[k] - fval[kopt]
                    w[k] = zero
                for j in range(1, nptm + 1):
                    sum_ = zero
                    for k in range(1, npt + 1):
                        sum_ = sum_ + zmat[k][j] * vlag[k]
                    for k in range(1, npt + 1):
                        w[k] = w[k] + sum_ * zmat[k][j]
                for k in range(1, npt + 1):
                    sum_ = zero
                    for j in range(1, n + 1):
                        sum_ = sum_ + xpt[k][j] * xopt[j]
                    w[k + npt] = w[k]
                    w[k] = sum_ * w[k]
                gqsq = zero
                gisq = zero
                for i in range(1, n + 1):
                    sum_ = zero
                    for k in range(1, npt + 1):
                        sum_ = sum_ + bmat[k][i] * vlag[k] + xpt[k][i] * w[k]
                    if xopt[i] == sl[i]:
                        t, u = _min(zero, gopt[i]), _min(zero, sum_)
                        gqsq = gqsq + t * t
                        gisq = gisq + u * u
                    elif xopt[i] == su[i]:
                        t, u = _max(zero, gopt[i]), _max(zero, sum_)
                        gqsq = gqsq + t * t
                        gisq = gisq + u * u
                    else:
                        gqsq = gqsq + gopt[i] * gopt[i]
                        gisq = gisq + sum_ * sum_
                    vlag[npt + i] = sum_
                itest = itest + 1
                if gqsq < ten * gisq:
                    itest = 0
                if itest >= 3:
                    for i in range(1, max(npt, nh) + 1):
                        if i <= n:
                            gopt[i] = vlag[npt + i]
                        if i <= npt:
                            pq[i] = w[npt + i]
                        if i <= nh:
                            hq[i] = zero
                        itest = 0
            if ntrits == 0:
                label = 60
                continue
            if f <= fopt + tenth * vquad:
                label = 60
                continue
            a, b = two * delta, ten * rho
            distsq = _max(a * a, b * b)
            label = 650
        if label == 650:
            knew = 0
            for k in range(1, npt + 1):
                sum_ = zero
                for j in range(1, n + 1):
                    t = xpt[k][j] - xopt[j]
                    sum_ = sum_ + t * t
                if sum_ > distsq:
                    knew = k
                    distsq = sum_
            if knew > 0:
                dist = math.sqrt(distsq)
                if ntrits == -1:
                    delta = _min(tenth * delta, half * dist)
                    if delta <= 1.5 * rho:
                        delta = rho
                ntrits = 0
                adelt = _max(_min(tenth * dist, delta), rho)
                dsq = adelt * adelt
                label = 90
                continue
            if ntrits == -1:
                label = 680
            elif ratio > zero:
                label = 60
                continue
            elif _max(delta, dnorm) > rho:
                label = 60
                continue
            else:
                label = 680
        if label == 680:
            if rho > rhoend:
                delta = half * rho
                ratio = rho / rhoend
                if ratio <= 16.0:
                    rho = rhoend
                elif ratio <= 250.0:
                    rho = math.sqrt(ratio) * rhoend
                else:
                    rho = tenth * rho
                delta = _max(delta, rho)
                _minqit(iprint, rho, nf, fval[kopt], n, xbase, xopt)
                ntrits = 0
                nfsav = nf
                label = 60
                continue
            if ntrits == -1:
                label = 360
                continue
            label = 720
        if label == 720:
            if fval[kopt] <= fsave:
                for i in range(1, n + 1):
                    x[i] = _min(_max(xl[i], xbase[i] + xopt[i]), xu[i])
                    if xopt[i] == sl[i]:
                        x[i] = xl[i]
                    if xopt[i] == su[i]:
                        x[i] = xu[i]
                f = fval[kopt]
            _minqir(iprint, f, nf, n, x)
            return ierr


def _bobyqa_f(n, npt, x, xl, xu, rhobeg, rhoend, maxfun, calfun, iprint=0) -> int:
    """bobyqa.f BOBYQA: bound handling of the start point, then BOBYQB."""
    np_ = n + 1
    if npt < n + 2 or npt > ((n + 2) * np_) // 2:
        return 10
    zero = 0.0
    sl, su = _z(n), _z(n)
    for j in range(1, n + 1):
        temp = xu[j] - xl[j]
        if temp < rhobeg + rhobeg:
            return 20
        sl[j] = xl[j] - x[j]
        su[j] = xu[j] - x[j]
        if sl[j] >= -rhobeg:
            if sl[j] >= zero:
                x[j] = xl[j]
                sl[j] = zero
                su[j] = temp
            else:
                x[j] = xl[j] + rhobeg
                sl[j] = -rhobeg
                su[j] = _max(xu[j] - x[j], rhobeg)
        elif su[j] <= rhobeg:
            if su[j] <= zero:
                x[j] = xu[j]
                sl[j] = -temp
                su[j] = zero
            else:
                x[j] = xu[j] - rhobeg
                sl[j] = _min(xl[j] - x[j], -rhobeg)
                su[j] = rhobeg
    return _bobyqb(n, npt, x, xl, xu, rhobeg, rhoend, maxfun, calfun, sl, su, iprint)


_IERR = {10: (2, "bobyqa -- NPT is not in the required interval"),
         320: (5, "bobyqa detected too much cancellation in denominator"),
         390: (1, "bobyqa -- maximum number of function evaluations exceeded"),
         430: (3, "bobyqa -- a trust region step failed to reduce q"),
         20: (4, "bobyqa -- one of the box constraint ranges is too small (< 2*RHOBEG)")}


def bobyqa(par, fn: Callable, lower=-math.inf, upper=math.inf, control: dict | None = None) -> dict:
    """minqa ``bobyqa(par, fn, lower, upper, control)``: R's wrapper (commonArgs,
    the ``fn1(par)`` check call, bounds) + bobyqa_cpp (calfun counts calls and
    maps a non-finite value to DBL_MAX; rval evaluates ``fn(par)`` once more for
    ``fval``). Returns R's list: par, fval, feval, ierr, msg."""
    import warnings
    ctrl = dict(control or {})
    par = [float(v) for v in par]
    n = len(par)
    if not all(math.isfinite(v) for v in par):
        raise ValueError("all(is.finite(par)) is not TRUE")
    known = ("npt", "rhobeg", "rhoend", "iprint", "maxfun", "obstop", "force.start")
    if any(k not in known for k in ctrl):
        warnings.warn("unused control arguments ignored")
    npt = ctrl.get("npt", min(n + 2, 2 * n))
    rhobeg = ctrl.get("rhobeg", math.nan)
    rhoend = ctrl.get("rhoend", math.nan)
    iprint = int(ctrl.get("iprint", 0))
    maxfun = ctrl.get("maxfun", 10000)
    obstop = ctrl.get("obstop", True)
    force_start = ctrl.get("force.start", False)
    npt = int(max(n + 2, min(npt, ((n + 1) * (n + 2)) // 2)))
    if npt > 2 * n + 1:
        warnings.warn("Setting npt > 2 * length(par) + 1 is not recommended.")
    if math.isnan(rhobeg):
        rhobeg = min(0.95, 0.2 * max(abs(v) for v in par))
    if math.isnan(rhoend):
        rhoend = 1.0e-6 * rhobeg
    if not (0 < rhoend <= rhobeg):
        raise ValueError("0 < ctrl$rhoend, ctrl$rhoend <= ctrl$rhobeg are not all TRUE")
    if maxfun < 10 * n ** 2:
        warnings.warn("maxfun < 10 * length(par)^2 is not recommended.")
    feval = [0]
    from .rformat import cat_num            # R cat() of a double (Track P: iprint)

    def cat(*items) -> None:
        sys.stdout.write(" ".join(cat_num(v) if isinstance(v, float) else
                                  str(v).upper() if isinstance(v, bool) else str(v)
                                  for v in items))

    def fn1(x):
        return float(fn(list(x)))

    check = fn1(par)                       # checkObj <- fn1(par)
    if not isinstance(check, float):
        raise ValueError("Objective function must return a single numeric value.")
    lo = [float(v) for v in np.broadcast_to(lower, (n,))] if np.ndim(lower) else [float(lower)] * n
    up = [float(v) for v in np.broadcast_to(upper, (n,))] if np.ndim(upper) else [float(upper)] * n
    if not all(a < b for a, b in zip(lo, up)):
        raise ValueError("all(lower < upper) is not TRUE")
    if any(p < a or p > b for p, a, b in zip(par, lo, up)):
        if obstop:
            raise ValueError("Starting values violate bounds")
        raise NotImplementedError("obstop = FALSE")
    rng = [b - a for a, b in zip(lo, up)]
    if any(r < 2 * rhobeg for r in rng):
        warnings.warn("All upper - lower must be >= 2*rhobeg. Changing rhobeg")
        rhobeg = 0.2 * min(rng)
    verb = 1 < iprint                       # ctrl$iprint <- as.integer(ctrl$iprint)
    if (all(math.isfinite(v) for v in up + lo)
            and all(a <= p <= b for p, a, b in zip(par, lo, up))):
        if verb:
            cat("ctrl$force.start = ", bool(force_start), "\n")
        if not force_start and any(r < rhobeg for r in rng):
            raise NotImplementedError("bobyqa start adjustment (rng < rhobeg)")
    if verb:
        cat("npt =", npt, ", n = ", n, "\n")
        cat("rhobeg = ", float(rhobeg), ", rhoend = ", float(rhoend), "\n")
    if iprint > 0:
        cat("start par. = ", *[float(v) for v in par], "fn = ", check, "\n")

    def calfun(x1) -> float:               # minqa.cpp calfun (x1: 1-based list)
        feval[0] += 1
        xs = x1[1:]
        if not all(math.isfinite(v) for v in xs):
            raise ValueError("non-finite x values not allowed in calfun")
        f = fn1(xs)
        if not math.isfinite(f):
            f = _DBL_MAX
        if iprint == 3 or (iprint > 3 and feval[0] % iprint == 0):   # verbose eval info
            sys.stdout.write("%3d:%#14.8g:" % (feval[0], f) + "".join(" %#8g" % v for v in xs) + "\n")
        return f

    x = [0.0] + par
    ierr = _bobyqa_f(n, npt, x, [0.0] + lo, [0.0] + up, rhobeg, rhoend, int(maxfun), calfun,
                     iprint)
    xs = x[1:]
    fval = fn1(xs)                         # rval(): one more fn(par) for fval
    res = {"par": np.array(xs), "fval": fval, "feval": feval[0], "ierr": ierr}
    if ierr > 0:
        res["ierr"], res["msg"] = _IERR[ierr]
    else:
        res["msg"] = "Normal exit from bobyqa"
    return res

