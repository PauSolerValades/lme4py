"""Track Y2: the ``glmer()`` R-glue (lme4 2.0-6 R/lmer.R, R/modular.R).

``glmer(formula, data, family=..., ...)`` fits a GLMM by Laplace (``nAGQ=1``) or
adaptive Gauss-Hermite quadrature (``nAGQ>1``), over the Track Y1 C core
(``glmFamily``, ``glmResp``, PIRLS, ``glmerLaplace``/``glmerAGQ``).

Scope (one step): binomial/poisson/Gamma/gaussian/inverse.gaussian with the
links the C core implements (logit, probit, cauchit, cloglog, identity, log,
inverse) and, through R's ported closures (Track Q1), sqrt and 1/mu^2; response forms: 0/1 and counts (vector), ``cbind(successes,
failures)`` (matrix), per-observation weights and offsets. ``family`` is a
name or a small spec (DESIGN D30), not an R family object.

Reference: R/lmer.R ``glmer`` (86), ``mkdevfun`` (308), ``glmerPwrssUpdate``
(433); R/modular.R ``glFormula`` (794), ``mkGlmerDevfun`` (841),
``optimizeGlmer`` (891), ``updateGlmerDevfun`` (961), ``getStart`` (551),
``checkResponse`` (296); R/utilities.R ``mkRespMod`` (160), ``mkMerMod`` (479);
R/lmerControl.R ``glmerControl`` (~175); R/GHrule.R ``GHrule``.
"""
from __future__ import annotations

import itertools
import math
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np

from . import driver
from ._capi import glmFamilyPtr, glmRespPtr, glmerAGQ, glmerLaplace, merPredDPtr
from .driver import (LmerControl, LmerMod, Devcomp, OptConv, OptInfo, Rho,
                     _TRACE, checkConv, devCrit, getConv, getMsg,
                     getStart, optwrap)
from .modular import LFormula, lFormula, merPredD, mkMkPar, mkMkTheta, upReCovs

# family -> R's default link and the links its family() accepts (R's okLinks +
# the default). The C core implements some links; the others (cloglog's linkfun,
# sqrt, 1/mu^2) run through R's closures ported below (Track Q1, DESIGN D42).
# shortcut: R's family() also takes any other make.link name (poisson("logit")); those
# stay refused here (D31) until a case needs them.
FAMILY_DEFAULT_LINK = {"binomial": "logit", "poisson": "log",
                       "gaussian": "identity", "Gamma": "inverse",
                       "inverse.gaussian": "1/mu^2"}
FAMILY_OK_LINKS = {
    "binomial": ("logit", "probit", "cloglog", "cauchit", "log"),
    "poisson": ("log", "identity", "sqrt"),
    "gaussian": ("identity", "log", "inverse"),
    "Gamma": ("inverse", "identity", "log"),
    "inverse.gaussian": ("1/mu^2", "inverse", "identity", "log"),
}
MAKE_LINKS = ("logit", "probit", "cauchit", "cloglog", "identity", "log", "sqrt",
              "1/mu^2", "inverse")                  # stats::make.link's switch (R 4.5.3)
CORE_LINKS = ("cauchit", "cloglog", "identity", "inverse", "log", "logit", "probit")
# R: hasNoScale(resp$family): no estimated dispersion parameter
NO_SCALE = ("poisson", "binomial", "negative.binomial", "Negative Binomial")
NB_LINKS = ("log", "identity", "sqrt")        # MASS::negative.binomial's links


def hasNoScale(family: str) -> bool:
    """lme4 ``hasNoScale``: ``substr(family, 1, 12)`` against R's four names."""
    return family[:12] in ("poisson", "binomial", "negative.bin", "Negative Bin")


def isNBfamily(family: str) -> bool:
    """lme4 ``isNBfamily``: ``grepl("^Negative ?Binomial", ignore.case = TRUE)``."""
    import re
    return re.match(r"negative ?binomial", family, re.IGNORECASE) is not None

# GHrule(ord): R's fgq_rules rescaled by sqrt(2), repositioned per lme4 #968,
# with ldnorm. Dumped from lme4 2.0-6 (tools/gen_fixture_ghrule.R); values are
# the exact doubles R uses, so nAGQ>1 matches bit for bit.
GH_RULES = {
    1: ((0.0),
        (1.0),
        (-0.9189385332046728)),
    2: ((-1.0000000000000002, 1.0000000000000002),
        (0.5, 0.5),
        (-1.4189385332046731, -1.4189385332046731)),
    3: ((-1.7320508075688774, 0.0, 1.7320508075688774),
        (0.1666666666666667, 0.6666666666666665, 0.1666666666666667),
        (-2.418938533204673, -0.9189385332046728, -2.418938533204673)),
    4: ((-2.3344142183389778, -0.7419637843027261, 0.7419637843027261, 2.3344142183389778),
        (0.045875854768068505, 0.45412414523193156, 0.45412414523193156, 0.045875854768068505),
        (-3.643683404596263, -1.194193661813084, -1.194193661813084, -3.643683404596263)),
    5: ((-2.8569700138728056, -1.3556261799742662, 0.0, 1.3556261799742662, 2.8569700138728056),
        (0.011257411327720696, 0.2220759220056126, 0.5333333333333333, 0.2220759220056126, 0.011257411327720696),
        (-5.000077363288862, -1.8377997031204836, -0.9189385332046728, -1.8377997031204836, -5.000077363288862)),
    6: ((-3.3242574335521202, -1.8891758777537109, -0.6167065901925943, 0.6167065901925943, 1.8891758777537109, 3.3242574335521202),
        (0.002555784402056247, 0.08861574604191451, 0.40882846955602925, 0.40882846955602925, 0.08861574604191451, 0.002555784402056247),
        (-6.444282275467938, -2.7034312817479247, -1.109102042398161, -1.109102042398161, -2.7034312817479247, -6.444282275467938)),
    7: ((-3.750439717725744, -2.3667594107345415, -1.154405394739968, 0.0, 1.154405394739968, 2.3667594107345415, 3.750439717725744),
        (0.0005482688559722176, 0.030757123967586494, 0.24012317860501273, 0.45714285714285713, 0.24012317860501273, 0.030757123967586494, 0.0005482688559722176),
        (-7.951837571352051, -3.7197135873549296, -1.5852644409070433, -0.9189385332046728, -1.5852644409070433, -3.7197135873549296, -7.951837571352051)),
    8: ((-4.1445471861258945, -2.802485861287542, -1.6365190424351084, -0.5390798113513753, 0.5390798113513753, 1.6365190424351084, 2.802485861287542, 4.1445471861258945),
        (0.00011261453837536792, 0.009635220120788275, 0.11723990766175905, 0.3730122576790773, 0.3730122576790773, 0.11723990766175905, 0.009635220120788275, 0.00011261453837536792),
        (-9.507574222216707, -4.845902034562961, -2.2580358213310348, -1.06424205470799, -1.06424205470799, -2.2580358213310348, -4.845902034562961, -9.507574222216707)),
    9: ((-4.512745863399783, -3.2054290028564694, -2.07684797867783, -1.0232556637891328, 0.0, 1.0232556637891328, 2.07684797867783, 3.2054290028564694, 4.512745863399783),
        (2.2345844007746576e-05, 0.0027891413212317723, 0.0499164067652179, 0.2440975028949395, 0.4063492063492062, 0.2440975028949395, 0.0499164067652179, 0.0027891413212317723, 2.2345844007746576e-05),
        (-11.101376147020597, -6.056326079381383, -3.0755872964737674, -1.4424646099429421, -0.9189385332046728, -1.4424646099429421, -3.0755872964737674, -6.056326079381383, -11.101376147020597)),
    10: ((-4.859462828332313, -3.581823483551928, -2.4843258416389555, -1.4659890943911584, -0.48493570751549786, 0.48493570751549786, 1.4659890943911584, 2.4843258416389555, 3.581823483551928, 4.859462828332313),
        (4.310652630718286e-06, 0.0007580709343122195, 0.019111580500770307, 0.13548370298026774, 0.34464233493201896, 0.34464233493201896, 0.13548370298026774, 0.019111580500770307, 0.0007580709343122195, 4.310652630718286e-06),
        (-12.726128023176413, -7.333668266866707, -4.004875976922225, -1.9935005456415773, -1.036519853416451, -1.036519853416451, -1.9935005456415773, -4.004875976922225, -7.333668266866707, -12.726128023176413)),
    11: ((-5.1880012243748705, -3.936166607129977, -2.8651231606436456, -1.8760350201548461, -0.9288689973810642, 0.0, 0.9288689973810642, 1.8760350201548461, 2.8651231606436456, 3.936166607129977, 5.1880012243748705),
        (8.121849790214912e-07, 0.0001956719302712234, 0.0067202852355372775, 0.06613874607105784, 0.2422402998739699, 0.3694083694083694, 0.2422402998739699, 0.06613874607105784, 0.0067202852355372775, 0.0001956719302712234, 8.121849790214912e-07),
        (-14.37661688526225, -8.66564231274723, -5.02340389603299, -2.6786922316283697, -1.3503373403525245, -0.9189385332046728, -1.3503373403525245, -2.6786922316283697, -5.02340389603299, -8.66564231274723, -14.37661688526225)),
    12: ((-5.500901704467749, -4.271825847932282, -3.2237098287700974, -2.259464451000799, -1.340375197151617, -0.44440300194413884, 0.44440300194413884, 1.340375197151617, 2.259464451000799, 3.2237098287700974, 4.271825847932282, 5.500901704467749),
        (1.4999271676371655e-07, 4.8371849225906286e-05, 0.0022033806875331992, 0.029116687912364173, 0.14696704804532995, 0.32166436151283, 0.32166436151283, 0.14696704804532995, 0.029116687912364173, 0.0022033806875331992, 4.8371849225906286e-05, 1.4999271676371655e-07),
        (-16.048898314312765, -10.043186570735854, -6.115091063259138, -3.4715283358728435, -1.8172413677742907, -1.0176855472731539, -1.0176855472731539, -1.8172413677742907, -3.4715283358728435, -6.115091063259138, -10.043186570735854, -16.048898314312765)),
    13: ((-5.800167252386501, -4.591398448936523, -3.5634443802816334, -2.6206899734322153, -1.725418379588239, -0.85667949351945, 0.0, 0.85667949351945, 1.725418379588239, 2.6206899734322153, 3.5634443802816334, 4.591398448936523, 5.800167252386501),
        (2.722627642805902e-08, 1.1526596527333868e-05, 0.0006812363504429279, 0.011770560505996546, 0.07916895586045004, 0.23787152296413622, 0.340992340992341, 0.23787152296413622, 0.07916895586045004, 0.011770560505996546, 0.0006812363504429279, 1.1526596527333868e-05, 2.722627642805902e-08),
        (-17.739908611033062, -11.459408391653028, -7.26800645888505, -4.352946501628746, -2.407472825515125, -1.2858884105130435, -0.9189385332046728, -1.2858884105130435, -2.407472825515125, -4.352946501628746, -7.26800645888505, -11.459408391653028, -17.739908611033062)),
    14: ((-6.087409546901292, -4.8969363973455655, -3.8869245750597696, -2.9630365798386675, -2.088344745701944, -1.2426889554854639, -0.4125904579546019, 0.4125904579546019, 1.2426889554854639, 2.088344745701944, 2.9630365798386675, 3.8869245750597696, 4.8969363973455655, 6.087409546901292),
        (4.868161257748375e-09, 2.6609913440676275e-06, 0.00020033955376074405, 0.004428919106947404, 0.03865010882425343, 0.15408333984251366, 0.30263462681301945, 0.30263462681301945, 0.15408333984251366, 0.03865010882425343, 0.004428919106947404, 0.00020033955376074405, 2.6609913440676275e-06, 4.868161257748375e-09),
        (-19.447216029057174, -12.908931573028555, -8.473029859306457, -5.308731419935687, -3.099530421655131, -1.6910764532474494, -1.0040539762022669, -1.0040539762022669, -1.6910764532474494, -3.099530421655131, -5.308731419935687, -8.473029859306457, -12.908931573028555, -19.447216029057174)),
    15: ((-6.3639478888298395, -5.190093591304784, -4.196207711269018, -3.2890824243987664, -2.432436827009758, -1.6067100690287301, -0.7991290683245482, 0.0, 0.7991290683245482, 1.6067100690287301, 2.432436827009758, 3.2890824243987664, 4.196207711269018, 5.190093591304784, 6.3639478888298395),
        (8.589649899633313e-10, 5.9754195979206e-07, 5.642146405188983e-05, 0.0015673575035499527, 0.017365774492137574, 0.08941779539984446, 0.23246229360973225, 0.3182595182595182, 0.23246229360973225, 0.08941779539984446, 0.017365774492137574, 0.0015673575035499527, 5.642146405188983e-05, 5.9754195979206e-07, 8.589649899633313e-10),
        (-21.16885489907556, -14.387474276456167, -9.723018111261458, -6.327970130449106, -3.8773129919013223, -2.209697156163826, -1.238242167125303, -0.9189385332046728, -1.238242167125303, -2.209697156163826, -3.8773129919013223, -6.327970130449106, -9.723018111261458, -14.387474276456167, -21.16885489907556)),
    16: ((-6.630878198393129, -5.4722257059493415, -4.492955302520011, -3.600873624171548, -2.7602450476307014, -1.9519803457163332, -1.1638291005549646, -0.3867606045005573, 0.3867606045005573, 1.1638291005549646, 1.9519803457163332, 2.7602450476307014, 3.600873624171548, 4.492955302520011, 5.4722257059493415, 6.630878198393129),
        (1.497814723161845e-10, 1.3094732162868235e-07, 1.530003216248729e-05, 0.0005259849265739092, 0.00726693760118473, 0.04728475235401404, 0.15833837275094964, 0.28656852123801213, 0.28656852123801213, 0.15833837275094964, 0.04728475235401404, 0.00726693760118473, 0.0005259849265739092, 1.530003216248729e-05, 1.3094732162868235e-07, 1.497814723161845e-10),
        (-22.903211374167327, -15.891565621631058, -11.012262208426014, -7.402083961831843, -4.728414894689579, -2.8240521682361006, -1.5961876208539616, -0.993730415801491, -0.993730415801491, -1.5961876208539616, -2.8240521682361006, -4.728414894689579, -7.402083961831843, -11.012262208426014, -15.891565621631058, -22.903211374167327)),
    17: ((-6.889122439895332, -5.744460078659405, -4.778531589629984, -3.900065717198011, -3.0737971753281936, -2.2810194402529893, -1.5098833077967413, -0.7518426007038961, 0.0, 0.7518426007038961, 1.5098833077967413, 2.2810194402529893, 3.0737971753281936, 3.900065717198011, 4.778531589629984, 5.744460078659405, 6.889122439895332),
        (2.5843149193749003e-11, 2.8080161179305796e-08, 4.012679447979862e-06, 0.00016849143155133858, 0.002858946062284621, 0.02308665702571098, 0.09740637116272109, 0.22670630846897694, 0.29953837012660545, 0.22670630846897694, 0.09740637116272109, 0.02308665702571098, 0.002858946062284621, 0.00016849143155133858, 4.012679447979862e-06, 2.8080161179305796e-08, 2.5843149193749003e-11),
        (-24.64894252913938, -17.418349330860483, -12.336120609750504, -8.52419483243629, -5.643053070732464, -3.520463376610703, -2.0588123347862872, -1.2015721813212719, -0.9189385332046728, -1.2015721813212719, -2.0588123347862872, -3.520463376610703, -5.643053070732464, -8.52419483243629, -12.336120609750504, -17.418349330860483, -24.64894252913938)),
    18: ((-7.13946484914648, -6.007745911359597, -5.054072685442739, -4.188020231629403, -3.374736535778091, -2.59583368891124, -1.8397799215086459, -1.0983955180915015, -0.36524575550769756, 0.36524575550769756, 1.0983955180915015, 1.8397799215086459, 2.59583368891124, 3.374736535778091, 4.188020231629403, 5.054072685442739, 6.007745911359597, 7.13946484914648),
        (4.416588769358701e-12, 5.905488478836588e-09, 1.0215523976369822e-06, 5.179896144116229e-05, 0.0010654847962916522, 0.010516517751941335, 0.054896632480222626, 0.16068530389351265, 0.2727832346542879, 0.2727832346542879, 0.16068530389351265, 0.054896632480222626, 0.010516517751941335, 0.0010654847962916522, 5.179896144116229e-05, 1.0215523976369822e-06, 5.905488478836588e-09, 4.416588769358701e-12),
        (-26.404917699303756, -18.965444000933648, -13.69076388807386, -9.688695263473269, -6.613361876162429, -4.28811480344794, -2.6113336129978526, -1.5221748902864216, -0.9856407641628672, -0.9856407641628672, -1.5221748902864216, -2.6113336129978526, -4.28811480344794, -6.613361876162429, -9.688695263473269, -13.69076388807386, -18.965444000933648, -26.404917699303756)),
    19: ((-7.382579024030436, -6.262891156513254, -5.3205363773360395, -4.465872626831031, -3.6644165474506374, -2.898051276515754, -2.155502761316935, -1.428876676078373, -0.7120850440423803, 0.0, 0.7120850440423803, 1.428876676078373, 2.155502761316935, 2.898051276515754, 3.6644165474506374, 4.465872626831031, 5.3205363773360395, 6.262891156513254, 7.382579024030436),
        (7.48283005405712e-13, 1.2203708484474596e-09, 2.5322200320928734e-07, 1.5351145954666697e-05, 0.0003785021094142705, 0.004507235420342048, 0.028666691030118492, 0.1036036572761442, 0.22094171219914355, 0.2837731927515209, 0.22094171219914355, 0.1036036572761442, 0.028666691030118492, 0.004507235420342048, 0.0003785021094142705, 1.5351145954666697e-05, 2.5322200320928734e-07, 1.2203708484474596e-09, 7.48283005405712e-13),
        (-28.170175056231766, -20.530841352370633, -15.072992204482725, -10.890947692744017, -7.632912849819697, -5.1182891338619685, -3.2420346102271385, -1.9397828109250628, -1.172471088179092, -0.9189385332046728, -1.172471088179092, -1.9397828109250628, -3.2420346102271385, -5.1182891338619685, -7.632912849819697, -10.890947692744017, -15.072992204482725, -20.530841352370633, -28.170175056231766)),
    20: ((-7.61904854167976, -6.510590157013658, -5.578738805893201, -4.734581334046057, -3.9439673506573163, -3.1890148165533896, -2.458663611172368, -1.7452473208141273, -1.0429453488027511, -0.3469641570813559, 0.3469641570813559, 1.0429453488027511, 1.7452473208141273, 2.458663611172368, 3.1890148165533896, 3.9439673506573163, 4.734581334046057, 5.578738805893201, 6.510590157013658, 7.61904854167976),
        (1.2578006724379186e-13, 2.482062362315161e-10, 6.127490259982954e-08, 4.4021210902308485e-06, 0.0001288262799619294, 0.001830103131080488, 0.013997837447100994, 0.06150637206397695, 0.16173933398399987, 0.26079306344955494, 0.26079306344955494, 0.16173933398399987, 0.06150637206397695, 0.013997837447100994, 0.001830103131080488, 0.0001288262799619294, 4.4021210902308485e-06, 6.127490259982954e-08, 2.482062362315161e-10, 1.2578006724379186e-13),
        (-29.943888873440912, -22.112830629506234, -16.48010186539402, -12.127068737553342, -8.696377764730117, -6.003846283303198, -3.941451909656247, -2.4418826386091173, -1.462806033499319, -0.9791305963542607, -0.9791305963542607, -1.462806033499319, -2.4418826386091173, -3.941451909656247, -6.003846283303198, -8.696377764730117, -12.127068737553342, -16.48010186539402, -22.112830629506234, -29.943888873440912)),
}


@dataclass(frozen=True)
class GlmerFamily:
    """R ``family`` in the form the glmer glue needs (DESIGN D30): the family
    name (R's ``family$family``) and link name (R's ``family$link``)."""
    family: str
    link: str
    theta: float | None = None    # Track Y4: negative binomial theta (R: .Theta)


def negative_binomial(theta: float, link: str = "log") -> GlmerFamily:
    """``MASS::negative.binomial(theta, link)`` (MASS 7.3-65): family name
    ``paste0("Negative Binomial(", format(round(theta, 4)), ")")``."""
    from .rformat import format_num, fround
    if link not in NB_LINKS:
        raise ValueError(f'"{link}" link not available for negative binomial family; '
                         'available links are "identity", "log" and "sqrt"')
    name = f"Negative Binomial({format_num(fround(float(theta), 4))[()]})"
    return GlmerFamily(name, link, float(theta))


def as_family(family) -> GlmerFamily:
    """R's ``is.character``/``is.function`` resolution of the ``family`` argument
    (lmer.R:110-113), for our name/spec inputs: a name string, a ``GlmerFamily``,
    a mapping with ``family``/``link``, or an object with ``.family``/``.link``."""
    if isinstance(family, GlmerFamily):
        fam = family
    elif isinstance(family, str):
        fam = GlmerFamily(family, None)
    elif isinstance(family, (list, tuple)):
        # R family = c("binomial","probit") / list(family=, link=)
        fam = GlmerFamily(family[0] if len(family) else None,
                          family[1] if len(family) > 1 else None)
    elif isinstance(family, Mapping):
        fam = GlmerFamily(family.get("family"), family.get("link"))
    elif hasattr(family, "family"):
        fam = GlmerFamily(getattr(family, "family"), getattr(family, "link", None))
    else:
        raise TypeError("'family' must be a name (str) or a family spec")
    if fam.family is None:
        raise ValueError("'family' has no family name")
    if isNBfamily(fam.family):
        if fam.theta is None:
            raise ValueError("a negative binomial family needs theta "
                             "(use glmer.negative_binomial(theta))")
        if fam.link not in NB_LINKS:
            raise ValueError(f"invalid link '{fam.link}' for family '{fam.family}'")
        return fam
    if fam.family in ("quasibinomial", "quasipoisson", "quasi"):
        raise ValueError('"quasi" families cannot be used in glmer')
    if fam.family not in FAMILY_DEFAULT_LINK:
        raise NotImplementedError(f"family '{fam.family}' not supported (one of "
                                  f"{', '.join(FAMILY_DEFAULT_LINK)})")
    link = fam.link if fam.link is not None else FAMILY_DEFAULT_LINK[fam.family]
    if link not in MAKE_LINKS:                         # R: family() -> make.link(link)
        raise ValueError(f"\u2018{link}\u2019 link not recognised")
    if link not in FAMILY_OK_LINKS[fam.family]:
        raise ValueError(f"invalid link '{link}' for family '{fam.family}' "
                         f"(one of {', '.join(FAMILY_OK_LINKS[fam.family])})")
    return GlmerFamily(fam.family, link)


def linkinv(family: GlmerFamily, eta) -> np.ndarray:
    """R ``family$linkinv(eta)``. This is the R *stats* family linkinv that
    ``predict.merMod`` and ``.simulateFun`` call (``object@resp$family$linkinv``),
    which is not the same as lme4's C++ PIRLS link: R >= 4.x's compiled
    ``binomial()$linkinv`` is ``exp(x)/(1+exp(x))``, not ``plogis`` (1 ulp).
    R 4.5.3's ``make.link`` per link (Track P1: with its clamps, libm exp/atan/tan;
    before, numpy exp, no clamps, and the C++ link for probit/cauchit)."""
    x = np.asarray(eta, dtype=float)
    lnk = family.link
    each = lambda f: np.array([f(float(v)) for v in x.ravel()]).reshape(x.shape)  # noqa: E731
    if lnk == "logit":                                  # C logit_linkinv, x_d_opx
        def f(e):
            t = _DBL_EPS if e < -30. else (1 / _DBL_EPS if e > 30. else math.exp(e))
            return t / (1 + t)
        return each(f)
    if lnk == "probit":                                 # pnorm(pmin(pmax(eta, -th), th))
        from .pchisq import pnorm
        from .rrng import qnorm
        th = -qnorm(_DBL_EPS)
        return each(lambda e: pnorm(min(max(e, -th), th), True, False))
    if lnk == "cauchit":                                # pcauchy(pmin(pmax(eta, -th), th))
        th = -(-1.0 / math.tan(math.pi * _DBL_EPS))     # -qcauchy(eps): -(0 + -1/tanpi(eps))
        return each(lambda e: _pcauchy(min(max(e, -th), th)))
    if lnk == "cloglog":                                # pmax(pmin(-expm1(-exp(eta)), 1-eps), eps)
        return each(lambda e: max(min(-math.expm1(-_rexp(e)), 1 - _DBL_EPS), _DBL_EPS))
    if lnk == "log":                                    # pmax(exp(eta), .Machine$double.eps)
        return each(lambda e: max(_rexp(e), _DBL_EPS))
    if lnk == "identity":
        return x
    if lnk == "inverse":
        return 1.0 / x
    if lnk == "sqrt":
        return x * x                                    # eta^2
    if lnk == "1/mu^2":
        return 1.0 / np.sqrt(x)
    return glmFamilyPtr(family.family, lnk,
                        family.theta if family.theta is not None else 1.0).linkInv(x)


def _pcauchy(x: float) -> float:
    """nmath pcauchy(x, 0, 1, lower_tail = TRUE, log_p = FALSE)."""
    if math.isnan(x):
        return x
    if not math.isfinite(x):
        return 0.0 if x < 0 else 1.0
    if abs(x) > 1:
        y = math.atan(1 / x) / math.pi
        return (0.5 - y + 0.5) if x > 0 else -y
    return 0.5 + math.atan(x) / math.pi


_DBL_EPS = 2.220446049250313e-16


# ---- Track Q1 (DESIGN D42): R 4.5.3's family closures, the callbacks of the C core ----
# lme4's C++ calls the family list's R closures for every operation it has no C++ class
# for (sqrt, 1/mu^2, cloglog's linkfun). Ports of stats::make.link() and family(),
# operation for operation: libm per element where R calls log/exp/pow (pitfall 115),
# numpy where R does IEEE arithmetic (+ - * / sqrt, x^2 = x*x).

def _rexp(x: float) -> float:
    """R's exp(): libm exp, Inf on overflow (math.exp raises)."""
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def _rpow(x: float, y: float) -> float:
    """R_pow(x, y) (R 4.5.3 arithmetic.c; R's x^y for y != 2): libm pow for finite
    arguments (math.pow raises where pow returns +-Inf / NaN), R's own non-finite cases."""
    if x == 1. or y == 0.:
        return 1.
    if x == 0.:
        return 0. if y > 0 else (math.inf if y < 0 else y)
    if math.isfinite(x) and math.isfinite(y):
        try:
            return math.pow(x, y)
        except OverflowError:                           # pow: +-HUGE_VAL, odd y keeps the sign
            odd = y == math.floor(y) and math.fmod(y, 2.) != 0
            return math.copysign(math.inf, x) if odd else math.inf
        except ValueError:                              # x < 0, y not an integer
            return _NEG_NAN                             # pow: (x-x)/(x-x), the x86 -nan
    if math.isnan(x) or math.isnan(y):
        return x + y
    if not math.isfinite(x):
        if x > 0:
            return 0. if y < 0 else math.inf
        if math.isfinite(y) and y == math.floor(y):    # (-Inf)^n
            return 0. if y < 0 else (x if math.fmod(y, 2.) != 0 else -x)
    if not math.isfinite(y) and x >= 0:
        if y > 0:
            return math.inf if x >= 1 else 0.
        return 0. if x >= 1 else math.inf
    return math.nan                                     # R_NaN


def _rpow_vec(x: np.ndarray, y: float) -> np.ndarray:
    """R's x^y over a vector: libm pow per element (map(math.pow): the hot path of the
    dispersion loop), _rpow where math.pow raises or R has its own case."""
    if np.isfinite(x).all():                            # math.pow = libm pow here
        try:
            return np.fromiter(map(math.pow, x.tolist(), itertools.repeat(y)), np.float64,
                               x.size)
        except (OverflowError, ValueError):
            pass
    return _each(lambda v: _rpow(v, y), x)


def _rsqrt(x: np.ndarray) -> np.ndarray:
    """R's sqrt(x): IEEE sqrt (numpy's is exact; -nan below 0, as C), math1's warning."""
    out = np.sqrt(x)
    if np.isnan(out).sum() > np.isnan(x).sum():
        warnings.warn("NaNs produced", stacklevel=2)
    return out


def _math1(f, x: np.ndarray) -> np.ndarray:
    """R's math1(): f per element, NaN input kept, "NaNs produced" once if f made one."""
    out = np.array([v if v != v else f(v) for v in x.tolist()], dtype=np.float64)
    if np.isnan(out).sum() > np.isnan(x).sum():
        warnings.warn("NaNs produced", stacklevel=2)
    return out


def _rlog1(v: float) -> float:
    """R_log: log(x) for x > 0, -Inf at 0, R_NaN (0x7ff8...) below."""
    return math.log(v) if v > 0 else (-math.inf if v == 0 else math.nan)


_NEG_NAN = -math.nan          # x86's default NaN 0xfff8..., what C sqrt/pow give off-domain


def _cloglog_mu_eta(e: float) -> float:
    e = min(e, 700.)                                   # eta <- pmin(eta, 700)
    t = _rexp(e)
    return max(t * _rexp(-t), _DBL_EPS)                # pmax(exp(eta) * exp(-exp(eta)), eps)


def _each(f, x: np.ndarray) -> np.ndarray:
    return np.array([f(v) for v in x.tolist()], dtype=np.float64)


def _binomial_dev_resids(y, mu, wt):
    """stats C_binomial_dev_resids: 2 * wt * (y_log_y(y, mu) + y_log_y(1 - y, 1 - mu))."""
    def ylogy(a, m):
        return a * math.log(a / m) if a != 0. else 0.
    return np.array([2 * w * (ylogy(a, m) + ylogy(1 - a, 1 - m))
                     for a, m, w in zip(y.tolist(), mu.tolist(), wt.tolist())],
                    dtype=np.float64)


def _poisson_dev_resids(y, mu, wt):
    """r <- mu*wt; p <- which(y > 0); r[p] <- (wt * (y*log(y/mu) - (y - mu)))[p]; 2*r"""
    r = mu * wt
    p = y > 0
    r[p] = (wt * (y * _math1(_rlog1, y / mu) - (y - mu)))[p]   # R evaluates the whole vector
    return 2 * r


def _with_errstate(f):
    def g(*a):
        with np.errstate(all="ignore"):                # R's arithmetic: no warnings
            return f(*a)
    return g


# make.link(link): linkfun, linkinv, mu.eta (R 4.5.3, stats/R/family.R)
LINK_CLOSURES = {
    "cloglog": dict(
        linkfun=lambda mu: _math1(_rlog1, -_math1(_rlog1, 1 - mu)),   # log(-log(1 - mu))
        linkinv=lambda eta: linkinv(GlmerFamily("binomial", "cloglog"), eta),
        mu_eta=lambda eta: _each(_cloglog_mu_eta, eta)),
    "sqrt": dict(
        linkfun=lambda mu: _rsqrt(mu),                                # sqrt(mu)
        linkinv=lambda eta: eta * eta,                                # eta^2
        mu_eta=lambda eta: 2 * eta),
    "1/mu^2": dict(
        linkfun=lambda mu: 1 / (mu * mu),                             # 1/mu^2
        linkinv=lambda eta: 1 / _rsqrt(eta),                          # 1/sqrt(eta)
        mu_eta=lambda eta: -1 / (2 * _rpow_vec(eta, 1.5))),
}
# family(): variance, dev.resids (R 4.5.3, stats/R/family.R)
DIST_CLOSURES = {
    "binomial": dict(variance=lambda mu: mu * (1 - mu), dev_resids=_binomial_dev_resids),
    "poisson": dict(variance=lambda mu: mu.copy(), dev_resids=_poisson_dev_resids),
    "inverse.gaussian": dict(
        variance=lambda mu: _rpow_vec(mu, 3.0),                      # mu^3
        dev_resids=lambda y, mu, wt: wt * ((y - mu) * (y - mu)) / (y * (mu * mu))),
}
for _d in (*LINK_CLOSURES.values(), *DIST_CLOSURES.values()):
    _d.update({_k: _with_errstate(_f) for _k, _f in _d.items()})


def family_closures(family: str, link: str) -> dict:
    """R's family-list closures we have ports of, by C-callback name (Track Q1); the C
    core calls them only where lme4's C++ has no class (DESIGN D42)."""
    return {**DIST_CLOSURES.get(family, {}), **LINK_CLOSURES.get(link, {})}


def GHrule(ord: int) -> np.ndarray:
    """R ``GHrule(nAGQ)``: an ``ord x 3`` matrix (z, w, ldnorm); ``ord=0`` is
    ``matrix(numeric(0), 0, 3)`` (``nrow`` 0, the nAGQ=0 PIRLS path)."""
    if ord == 0:
        return np.zeros((0, 3))
    if ord not in GH_RULES:
        raise NotImplementedError(f"GHrule({ord}) not dumped "
                                  f"(orders 1..{max(GH_RULES)})")
    z, w, ldnorm = GH_RULES[ord]
    return np.column_stack([z, w, ldnorm])


@dataclass
class GlmResp:
    """R ``glmResp``: the fields ``mkMerMod`` and the accessors read, plus the
    C pointer. ``resp`` aliases self, so ``m.resp.resp.y`` (accessors) works."""
    y: np.ndarray
    weights: np.ndarray
    offset: np.ndarray
    mu: np.ndarray
    wtres: np.ndarray
    family: GlmerFamily
    n: np.ndarray
    ptr: glmRespPtr

    def __post_init__(self) -> None:
        self.resp = self

    def resDev(self) -> float:
        return self.ptr.resDev()

    def devResid(self) -> np.ndarray:
        return self.ptr.devResid(len(self.y))

    def wrkResids(self) -> np.ndarray:
        return self.ptr.wrkResids(len(self.y))

    def eta(self) -> np.ndarray:
        return self.ptr.eta(len(self.y))


def _family_initialize(fam: GlmerFamily, y: np.ndarray, weights: np.ndarray,
                       etastart, mustart):
    """R's ``family$initialize`` (stats) evaluated in the rho environment, plus
    ``mkRespMod``'s post-processing. Returns ``(y, weights, n, mustart)``.
    ``y``/``weights``/``mustart`` are new arrays; the caller's are untouched."""
    y = np.array(y, dtype=np.float64)
    weights = np.array(weights, dtype=np.float64)
    nobs = y.shape[0]
    n = np.ones(nobs)
    if fam.family == "binomial":
        if y.ndim == 1:
            y = y.copy()
            y[weights == 0] = 0
            if np.any((y < 0) | (y > 1)):
                raise ValueError("y values must be 0 <= y <= 1")
            mustart = (weights * y + 0.5) / (weights + 1)
        else:
            y1, y2 = y[:, 0], y[:, 1]
            n = y1 + y2
            y = y1 / n
            y[n == 0] = 0
            weights = weights * n
            mustart = (n * y + 0.5) / (n + 1)
    elif fam.family == "poisson":
        if np.any(y < 0):
            raise ValueError("negative values not allowed for the 'Poisson' family")
        mustart = y + 0.1
    elif fam.family == "Gamma":
        if np.any(y <= 0):
            raise ValueError("non-positive values not allowed for the 'Gamma' family")
        mustart = y
    elif fam.family == "gaussian":
        mustart = y
    elif fam.family == "inverse.gaussian":
        if np.any(y <= 0):
            raise ValueError("positive values only are allowed for the 'inverse.gaussian' family")
        mustart = y
    elif isNBfamily(fam.family):                       # MASS::negative.binomial
        if np.any(y < 0):
            raise ValueError("negative values not allowed for the negative binomial family")
        mustart = y + (y == 0) / 6
    else:                                              # pragma: no cover (as_family gates)
        raise NotImplementedError(f"family '{fam.family}' not supported")
    return y, weights, n, mustart


def _mk_glm_resp(fam: GlmerFamily, famPtr: glmFamilyPtr, y, weights, offset,
                 mustart, etastart) -> GlmResp:
    """``mkRespMod``'s glm branch (utilities.R:160-247): family$initialize, the
    glmResp fields, and ``ans$updateMu(etastart %||% linkfun(mustart))``."""
    y0 = np.asarray(y, dtype=np.float64)
    nobs = y0.shape[0]
    if weights is None:
        weights = np.ones(nobs)
    if not np.all(np.isfinite(y0)):
        raise ValueError("NA/NaN/Inf in 'y'")
    y, weights, n, mustart = _family_initialize(fam, y0, weights, etastart, mustart)
    if etastart is None and fam.family == "Gamma":
        # mkRespMod: mean(mustart) only when the user did not pass etastart
        m = driver._r_mean(mustart)
        mustart = np.full(nobs, m)
    if mustart is not None and np.asarray(mustart).shape != (nobs,):
        raise ValueError("mustart must have length n")
    if offset is None:
        offset = np.zeros(nobs)
    else:
        offset = np.asarray(offset, dtype=np.float64)
        if offset.shape != (nobs,):
            raise ValueError("offset must have length n")
    mu = np.zeros(nobs)
    sqrtrwt = np.sqrt(weights)
    wtres = sqrtrwt * (y - mu)
    eta = (np.asarray(etastart, dtype=np.float64) if etastart is not None
           else np.zeros(nobs))
    ptr = glmRespPtr(fam.family, fam.link, _theta(fam), y, weights, offset, mu,
                     np.sqrt(weights), sqrtrwt, wtres, eta, n)
    ptr.updateMu(eta - offset)        # R: glmResp$ptr() after glm_Create (a closure call, Q1)
    gamma = eta if etastart is not None else famPtr.linkFun(mustart)
    ptr.updateMu(gamma)
    return GlmResp(y=y, weights=weights, offset=offset, mu=ptr.mu(nobs),
                   wtres=wtres, family=fam, n=n, ptr=ptr)


def _theta(fam: GlmerFamily) -> float:
    return fam.theta if fam.theta is not None else 1.0


def checkResponse(y: np.ndarray, control: LmerControl) -> None:
    """R ``checkResponse(y, ctrl)`` (modular.R:296)."""
    cstr = "check.response.not.const"
    cc = getattr(control, "check_response_not_const", None)
    driver._checkCtrlLevels(cstr, cc)
    if driver._doCheck(cc) and (y.size == 0 or np.unique(y).size < 2):
        wstr = "Response is constant"
        if cc == "warning":
            warnings.warn(wstr)
        elif cc == "stop":
            raise ValueError(wstr)
        else:
            raise ValueError(f"unknown check level for '{cstr}'")


def _mkdevfun(rho: Rho, nAGQ: int) -> Callable:
    """R ``mkdevfun(rho, nAGQ)`` glmer branch (lmer.R:308-340)."""
    mkTheta, ppPtr, resp = rho.mkTheta, rho.ppPtr, rho.resp
    if nAGQ == 0:
        def devfun(par) -> float:
            resp.ptr.updateMu(rho.lp0)
            ppPtr.setTheta(mkTheta(np.asarray(par, dtype=np.float64)))
            p = glmerLaplace(ppPtr, resp.ptr, 0, rho.tolPwrss, rho.maxit, rho.verbose,
                             rho.dispProfile, rho.maxPhiIter, rho.qEff)
            resp.ptr.updateWts()
            return p
    else:
        X, npar = rho.pp.X, rho.npar
        def devfun(pars) -> float:
            pars = np.asarray(pars, dtype=np.float64)
            resp.ptr.setOffset(rho.baseOffset)
            resp.ptr.updateMu(rho.lp0)
            ppPtr.setTheta(mkTheta(pars[:npar]))
            spars = pars[npar:]
            offset = rho.baseOffset if spars.size == 0 else rho.baseOffset + X @ spars
            resp.ptr.setOffset(offset)
            if nAGQ < 2:
                p = glmerLaplace(ppPtr, resp.ptr, nAGQ, rho.tolPwrss, rho.maxit, rho.verbose,
                                 rho.dispProfile, rho.maxPhiIter, rho.qEff)
            else:
                p = glmerAGQ(ppPtr, resp.ptr, rho.tolPwrss, rho.maxit, rho.GQmat,
                             rho.fac, rho.verbose, rho.dispProfile, rho.maxPhiIter, rho.qEff)
            resp.ptr.updateWts()
            return p
    devfun.rho = rho
    return devfun


def updateGlmerDevfun(devfun: Callable, reTrms, nAGQ: int,
                      bound_tol: float | None = None) -> Callable:
    """R ``updateGlmerDevfun(devfun, reTrms, nAGQ)`` (modular.R:961): add fixed
    effects to the parameter vector and return a devfun over (theta, beta)."""
    if nAGQ > 1 and (len(reTrms.flist) != 1 or len(reTrms.cnms[0][1]) != 1):
        raise ValueError("nAGQ > 1 is only available for models with a single, "
                         "scalar random-effects term")
    rho: Rho = devfun.rho
    p = rho.pp.beta0.size
    lower = np.asarray(reTrms.lower, float)
    upper = (np.asarray(reTrms.upper, float) if reTrms.upper is not None
             else np.full(lower.size, np.inf))
    rho.nAGQ = nAGQ
    rho.lower = np.concatenate([lower, np.full(p, -np.inf)])
    rho.upper = np.concatenate([upper, np.full(p, np.inf)])
    rho.npar = lower.size
    rho.dpars = np.arange(lower.size)
    rho.lp0 = rho.ppPtr.linPred(1.0)
    rho.baseOffset = np.array(rho.resp.offset, dtype=np.float64)   # forceCopy
    rho.GQmat = GHrule(nAGQ)
    rho.fac = (list(reTrms.flist.values())[0].codes + 1).astype(np.int32)  # R factor
    return _mkdevfun(rho, nAGQ)


def computeQEff(X: np.ndarray, reTrms, enable: bool, family: GlmerFamily) -> float:
    """lme4 2.1-0 modular.R computeQEff: rank of [X, Z] (the dispersion's degrees-of-freedom
    correction, phi = deviance/(n - qEff)); NA (nan) when disabled or for a family without
    a free dispersion.
    shortcut: R uses rankMatrix(<sparse>, method = "qr") (Matrix's sparse QR, CSparse, not
    vendored); numpy's SVD rank with R's tolerance (max(dim) * eps, relative) gives the
    same integer except at a borderline singular value (as modular.checkZrank); R's
    fallback warning when its QR fails (out of memory) is not reachable here."""
    if not enable or hasNoScale(family.family):
        return math.nan
    Zt = reTrms.Zt
    Z = np.zeros((Zt.shape[1], Zt.shape[0]))
    Z[np.repeat(np.arange(Zt.shape[1]), np.diff(Zt.p)), Zt.i] = Zt.x
    full = np.hstack([np.asarray(X, dtype=np.float64), Z])
    sv = np.linalg.svd(full, compute_uv=False)
    tol = max(full.shape) * np.finfo(float).eps
    return float(np.sum(sv >= tol * sv[0])) if sv.size and sv[0] > 0 else 0.0


def mkGlmerDevfun(lf: LFormula, family: GlmerFamily, nAGQ: int,
                  control: LmerControl, verbose: int = 0, maxit: int = 100,
                  mustart=None, etastart=None) -> Callable:
    """R ``mkGlmerDevfun(fr, X, reTrms, family, nAGQ, verbose, maxit, control)``
    (modular.R:841): the glmer deviance function(s)."""
    X, rt = lf.X, lf.reTrms
    n = X.shape[0]
    pp = merPredD(X, rt.Zt, rt.Lambdat, rt.Lind, rt.theta, n=n)
    ppPtr = merPredDPtr(pp)
    famPtr = glmFamilyPtr(family.family, family.link, _theta(family))
    resp = _mk_glm_resp(family, famPtr, lf.y, lf.weights, lf.offset, mustart, etastart)
    rho = Rho(pp, resp, ppPtr, resp.ptr, mkMkPar(rt.reCovs), mkMkTheta(rt.reCovs))
    rho.tolPwrss = control.tol_pwrss
    rho.compDev = control.compDev
    # lme4 2.1-0: glmerControl's disp_method / maxPhiIter / disp_dof_correction
    rho.dispProfile = control.disp_method == "moment"
    rho.maxPhiIter = int(control.maxPhiIter)
    rho.qEff = computeQEff(X, rt, control.disp_dof_correction, family)
    rho.verbose = int(verbose)
    rho.maxit = int(maxit)
    if resp.y.size > 0:
        checkResponse(resp.y, control)                 # modular.R:858
        glmerLaplace(ppPtr, resp.ptr, 1 if nAGQ > 0 else 0,
                     control.tol_pwrss, int(maxit), int(verbose),
                     rho.dispProfile, rho.maxPhiIter, rho.qEff)
        rho.lp0 = ppPtr.linPred(1.0)
    devfun = _mkdevfun(rho, 0)
    if nAGQ > 0:
        return updateGlmerDevfun(devfun, rt, nAGQ)
    rho.nAGQ = 0
    rho.npar = len(rt.lower)
    rho.lower = np.asarray(rt.lower, float)
    rho.upper = (np.asarray(rt.upper, float) if rt.upper is not None
                 else np.full(rho.npar, np.inf))
    return devfun


def optimizeGlmer(devfun, optimizer="Nelder_Mead", restart_edge=False,
                  boundary_tol=1e-5, verbose=0, control: Mapping = {},
                  nAGQ: int = 1, start=None, calc_derivs: bool | None = None,
                  use_last_params: bool = False) -> dict:
    """R ``optimizeGlmer`` (modular.R:891)."""
    verbose = int(verbose)
    rho: Rho = devfun.rho
    start = getStart(start, rho, nAGQ)

    def rec(par):
        d = devfun(par)
        tr = _TRACE.get()
        if tr is not None:
            tr.append((driver._PHASE.get(), np.array(par, dtype=np.float64), d,
                       nAGQ))
        return d
    rec.rho = rho
    lower, upper = rho.lower, rho.upper
    opt = optwrap(optimizer, rec, start, lower=lower, upper=upper, control=control,
                  adj=nAGQ > 0, verbose=verbose, calc_derivs=calc_derivs,
                  use_last_params=use_last_params)
    if nAGQ > 0:
        rho.resp.ptr.setOffset(rho.baseOffset)
    if restart_edge:
        raise NotImplementedError("restart_edge not implemented for optimizeGlmer yet")  # R's text
    if boundary_tol > 0:
        opt = driver.check_boundary(rho, opt, rec, boundary_tol)
        if nAGQ > 0:
            rho.resp.ptr.setOffset(rho.baseOffset)
    return opt


def _mkGlmerMod(rho: Rho, opt: dict, lf: LFormula, lme4conv) -> LmerMod:
    """The glmer branch of ``mkMerMod`` (utilities.R:479)."""
    pp, resp = rho.ppPtr, rho.resp
    n, p = rho.pp.V.shape
    dims = {"N": rho.pp.X.shape[0], "n": n, "p": p, "nmp": n - p,
            "q": rho.pp.Zt.shape[0], "nth": len(rho.pp.theta),
            "nAGQ": int(rho.nAGQ), "compDev": int(bool(rho.compDev)),
            "useSc": int(not hasNoScale(resp.family.family)),
            "reTrms": len(lf.reTrms.cnms), "spFe": 0, "REML": 0, "GLMM": 1, "NLMM": 0,
            "npar": len(lf.reTrms.lower),
            # lme4 2.1-0 (storage.mode integer; NA as nan, TD2)
            "dispProfile": int(rho.dispProfile), "maxPhiIter": int(rho.maxPhiIter),
            "qEff": math.nan if math.isnan(rho.qEff) else int(rho.qEff)}
    sqrLenU = pp.sqrL(1.0)
    beta = pp.beta(1.0)
    if int(rho.nAGQ) > 0:
        beta = np.asarray(opt["par"], float)[dims["npar"]:]
    nan = math.nan
    dev = opt["fval"]
    wrss = resp.ptr.wrss()   # R: resp$wrss() = the core's d_wrss (Eigen squaredNorm order)
    muv = resp.ptr.mu(n)
    pwrss = wrss + sqrLenU
    # lme4 2.1-0: a free-dispersion family reports the profiled phi (resp$phi()), unless
    # disp_method = "old/buggy" (phi stays 1 there, pwrss/n is the old estimate)
    hasFreeDisp = not hasNoScale(resp.family.family)
    if hasFreeDisp and resp.y.size > 0 and rho.dispProfile:
        sigmaML = resp.ptr.phi()
    else:
        sigmaML = pwrss / n
    useSc = dims["useSc"]
    cmp = {"ldL2": pp.ldL2(), "ldRX2": pp.ldRX2(), "wrss": wrss, "ussq": sqrLenU,
           "pwrss": pwrss, "drsum": resp.resDev(), "REML": nan, "dev": dev,
           "sigmaML": math.sqrt(sigmaML) if useSc else nan, "sigmaREML": nan,
           "tolPwrss": rho.tolPwrss}
    optinfo = OptInfo(optimizer=opt["optimizer"], control=opt["control"],
                      derivs=opt["derivs"],
                      conv=OptConv(opt=getConv(opt), lme4=lme4conv),
                      feval=opt.get("feval"), message=getMsg(opt),
                      warnings=opt["warnings"], val=opt["par"])
    fixef = dict(zip(lf.X_colnames, np.asarray(beta, float).tolist()))
    for k, sd in (getattr(lf, "X_scale", None) or {}).items():
        fixef[k] = fixef[k] / sd
    m = LmerMod(fixef=fixef, theta=rho.pp.theta.copy(),
                sigma=math.sqrt(sigmaML) if useSc else 1.0,   # sigma.merMod: 1 for no-scale
                logLik=nan, devcomp=Devcomp(cmp, dims), optinfo=optinfo, REML=False,
                cnms=lf.reTrms.cnms, flist=lf.reTrms.flist, b=pp.b(1.0),
                y=resp.y.copy(), mu=muv.copy(),
                pp=pp, resp=resp, lf=lf,
                reCovs=upReCovs(lf.reTrms.reCovs, rho.pp.theta),
                beta=np.asarray(beta, float).copy(),
                na_action=lf.na_action, row_names=lf.row_names,
                GLMM=True, family=resp.family)
    m.resp.mu = muv.copy()                # resp$mu after the final PIRLS update
    m.mu = m.resp.mu
    m.logLik = -devCrit(m) / 2            # logLik.merMod, REML = isREML(m) = False
    return m


def glmer(formula: str, data: Mapping[str, Any], family="gaussian",
          control: LmerControl | None = None, start=None, verbose: int = 0,
          nAGQ: int = 1, subset=None, weights=None, na_action: str = "na.omit",
          offset=None, contrasts=None, mustart=None, etastart=None,
          devFunOnly: bool = False) -> LmerMod | Callable:
    """R ``glmer(formula, data, family, control, start, verbose, nAGQ, subset,
    weights, na.action, offset, contrasts, mustart, etastart, devFunOnly)``
    (lmer.R:86). ``family`` is a name or spec (``as_family``, DESIGN D30)."""
    fam = as_family(family)
    if fam.family == "gaussian" and fam.link == "identity":
        # lmer.R:120: redirect to lmer with R's deprecation warning
        warnings.warn("calling glmer() with family=gaussian (identity link) as a "
                      "shortcut to lmer() is deprecated; please call lmer() directly")
        from .driver import lmer
        return lmer(formula, data, control=control, start=start, verbose=verbose,
                    contrasts=contrasts, subset=subset, weights=weights,
                    na_action=na_action, offset=offset)
    control_arg = control                  # R's call$control: NULL unless given (Track Z1)
    control = control if control is not None else driver.glmerControl()
    lf = lFormula(formula, data, REML=False, contrasts=contrasts, subset=subset,
                  weights=weights, na_action=na_action, offset=offset,
                  control=control, allow_matrix=True)
    y = lf.y
    if isinstance(y, np.ndarray) and y.ndim > 1:
        if fam.family != "binomial" or y.shape[1] != 2:
            raise ValueError("can't handle matrix-valued responses: consider using refit()")
    nAGQinit = 0 if control.nAGQ0initStep else nAGQ
    devfun = mkGlmerDevfun(lf, fam, nAGQinit, control, verbose=verbose,
                           mustart=mustart, etastart=etastart)
    if devFunOnly and nAGQ == 0:
        return devfun
    rho: Rho = devfun.rho

    if nAGQinit == 0:
        start0 = start
        if nAGQ > 0 and isinstance(start, Mapping) and all(isinstance(k, str) for k in start):
            start0 = {k: v for k, v in start.items() if k not in ("fixef", "beta")}
        opt = optimizeGlmer(devfun, optimizer=control.optimizer[0],
                            restart_edge=control.restart_edge if nAGQ == 0 else False,
                            boundary_tol=control.boundary_tol if nAGQ == 0 else 0,
                            control=control.optCtrl, start=start0, nAGQ=0,
                            verbose=verbose, calc_derivs=False)
        if nAGQ > 0:
            devfun = updateGlmerDevfun(devfun, lf.reTrms, nAGQ)
            if devFunOnly:
                return devfun
            start = _updateStart(start, opt["par"])
            rho = devfun.rho

    nobs = lf.X.shape[0]
    npar = len(rho.lower)                 # R: length(rho$lower) after updateGlmerDevfun
    calc_derivs = (control.calc_derivs if control.calc_derivs is not None else
                   (nobs < control.check_conv_nobsmax and npar < control.check_conv_nparmax))
    if nAGQ > 0:
        opt = optimizeGlmer(devfun, optimizer=control.optimizer[1],
                            restart_edge=control.restart_edge,
                            boundary_tol=control.boundary_tol,
                            control=control.optCtrl, start=start, nAGQ=nAGQ,
                            verbose=verbose, calc_derivs=calc_derivs,
                            use_last_params=control.use_last_params)
    if calc_derivs:
        cc = checkConv(opt["derivs"], opt["par"], ctrl=control, lbound=rho.lower,
                       ubound=rho.upper, nobs=nobs, ndim=npar)
    else:
        cc = None
    m = _mkGlmerMod(rho, opt, lf, lme4conv=cc)
    from .inference import _model_frame
    from .rformula import _take
    frame = {k: _take(v, lf.rows) for k, v in _model_frame(formula, data).items()}
    if weights is not None:
        frame["(weights)"] = lf.weights
    m.frame, m.call = frame, {"formula": formula, "family": fam, "nAGQ": nAGQ}
    m.call["data"] = data
    m.call.update({k: v for k, v in (("control", control_arg), ("contrasts", contrasts),
                                     ("subset", subset), ("weights", weights),
                                     ("offset", offset), ("start", start)) if v is not None})
    if verbose:
        m.call["verbose"] = verbose
    if na_action != "na.omit":
        m.call["na_action"] = na_action
    return m


def _updateStart(start, par):
    """R ``updateStart(start, par)`` (modular.R:614)."""
    # lme4 2.1-0: NULL or numeric -> par itself (theta -> par loses information at the
    # boundary, e.g. rho NA for a zero-variance ar1()/cs() term)
    if start is None or driver._is_numeric(start):
        return par
    if isinstance(start, Mapping):
        out = dict(start)
        if out.get("par") is not None:
            out["par"] = par
        if out.get("theta") is not None:
            out["theta"] = par
        return out
    raise ValueError("'start' is not NULL, a numeric vector, or a list")
