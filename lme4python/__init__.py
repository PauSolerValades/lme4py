"""lme4python: standalone Python port of a subset of R's lme4 (GPL-2.0-or-later)."""
from .modular import (CSC, LFormula, LmerResp, MerPredD, ReTrms, lFormula, merPredD,
                      mkLmerConstruction, mkReTrms, mkRespMod, parse_formula)
from .driver import (Devcomp, LmerControl, LmerMod, OptInfo, REMLcrit, devCrit, glmerControl,
                     lmer, lmerControl, mkLmerDevfun)
from .glmer import GHrule, GlmerFamily, GlmResp, glmer, mkGlmerDevfun, optimizeGlmer, updateGlmerDevfun
from .glmer import negative_binomial
from .glmernb import glmer_nb, theta_ml
from .accessors import (RanefFrame, RanefVector, VarCorr, VarCorrMerMod, VcMat, fitted, fixef, ranef, sigma,
                        residuals)
from .inference import (AIC, BIC, CharMatrix, Family, LogLik, SummaryMerMod, coef, cov2sdcor,
                        df_residual, extractAIC, family, formatVC, formula, getME, isGLMM, isLMM,
                        isNLMM, isREML, isSingular, llikAIC, logLik, methTitle, model_frame,
                        model_matrix, na_action, ngrps, nobs, print_merMod, print_summary,
                        sdcor2cov, summary, vcov, weights)
from .prediction import (SimFrame, isRE, mkDataTemplate, mkNewReTrms, mkParsTemplate,  # Track L
                         predict, simulate, simulate_formula)
from . import rrng                                                       # Track L: R's RNG
from .compare import (AnovaTable, anova, drop1, print_anova, refit, refitML, update,
                      update_formula)
from .diagnostics import Prcomp, cooks_distance, hatvalues, rePCA, rstudent   # Track N
from .optimizer import Nelder_Mead                                       # Track P (WP-OPT)
from .allfit import AllFit, SummaryAllFit, allFit, print_allFit, summary_allFit  # Track P
from .diagnostics import InfluenceMerMod, dfbeta, dfbetas, influence      # Track Q
from .nlminb import nlminbwrap                                           # Track S (WP-OPT)
from .confint import ConfInt, confint, confint_profile                    # Track O
from .bootmer import BootMer, bootMer, confint_bootMer
from .profiling import Profile, logProf, profile, varianceProf
from .inference import ModelMatrix, terms                                # Track U
from .prediction import PredictSE                                        # Track U
# Track Z2 (helpers)
from .vcconv import (ClenVector, Cv_to_Sv, Cv_to_Vv, Sv_to_Cv, Vv_to_Cv, mlist2vec, vec2mlist,
                     vec2STlist)
from .formula_tools import (expandDoubleVerts, factorize, findbars, isNested, nobars, reOnly,
                            subbars)
from .helpers import (GQN, GQdk, GlFormula, anyStructured, fortify_merMod, getData, getL, getReCovs,
                      glFormula, mkVarCorr, rstandard)
from .lmlist import LmList4, LmListConfint, SummaryLmList, lmList
from .nlmm import NlmerControl, nlmer, nlmerControl                       # Track N1
from . import nlmodels                                                   # Track N1: selfStart models

__all__ = ["CSC", "LFormula", "LmerResp", "MerPredD", "ReTrms", "lFormula", "merPredD",
           "mkLmerConstruction", "mkReTrms", "mkRespMod", "parse_formula",
           "LmerControl", "LmerMod", "OptInfo", "lmer", "lmerControl", "mkLmerDevfun",
           "Devcomp", "REMLcrit", "devCrit",
           # Track Y2 (WP-GLM)
           "GlmerFamily", "GlmResp", "glmer", "glmerControl", "GHrule", "mkGlmerDevfun",
           "optimizeGlmer", "updateGlmerDevfun",
           # Track Y4 (glmer.nb)
           "glmer_nb", "negative_binomial", "theta_ml",
           "RanefFrame", "RanefVector", "VarCorr", "VarCorrMerMod", "VcMat", "fitted", "fixef", "sigma", "ranef",
           "residuals",
           # Track H (WP-INF)
           "AIC", "BIC", "CharMatrix", "Family", "LogLik", "SummaryMerMod", "coef", "cov2sdcor",
           "df_residual", "extractAIC", "family", "formatVC", "formula", "getME", "isGLMM",
           "isLMM", "isNLMM", "isREML", "isSingular", "llikAIC", "logLik", "methTitle",
           "model_frame", "model_matrix", "na_action", "ngrps", "nobs", "print_merMod",
           "print_summary", "sdcor2cov", "summary", "vcov", "weights",
           # Track L (WP-PRED)
           "SimFrame", "isRE", "mkDataTemplate", "mkNewReTrms", "mkParsTemplate", "predict",
           "simulate", "simulate_formula", "rrng",
           # Track M (WP-CMP)
           "AnovaTable", "anova", "drop1", "print_anova", "refit", "refitML", "update",
           "update_formula",
           # Track N (WP-DIAG)
           "Prcomp", "cooks_distance", "hatvalues", "rePCA", "rstudent",
           # Track P (WP-OPT)
           "Nelder_Mead", "AllFit", "SummaryAllFit", "allFit", "print_allFit", "summary_allFit",
           # Track Q
           "InfluenceMerMod", "dfbeta", "dfbetas", "influence",
           # Track S (WP-OPT)
           "nlminbwrap",
           # Track O (WP-CI)
           "ConfInt", "confint", "confint_profile", "Profile", "logProf", "profile",
           "varianceProf", "BootMer", "bootMer", "confint_bootMer",
           # Track U
           "ModelMatrix", "terms", "PredictSE",
           # Track Z2 (helpers)
           "ClenVector", "Cv_to_Sv", "Cv_to_Vv", "Sv_to_Cv", "Vv_to_Cv", "mlist2vec", "vec2mlist",
           "vec2STlist", "expandDoubleVerts", "factorize", "findbars", "isNested", "nobars",
           "reOnly", "subbars", "GlFormula", "anyStructured", "fortify_merMod", "getData", "getL",
           "getReCovs", "glFormula", "mkVarCorr", "rstandard", "GQN", "GQdk", "LmList4", "LmListConfint",
           "SummaryLmList", "lmList",
           # Track N1 (nlmer)
           "NlmerControl", "nlmer", "nlmerControl", "nlmodels"]
from .plots import (dotplot_ranef, dotplot_ranef_data, plot_merMod, plot_merMod_data,  # Track Z3
                    plot_ranef_data, qqmath_merMod, qqmath_merMod_data, qqmath_ranef,
                    qqmath_ranef_data, xyplot_profile, xyplot_profile_data)
__all__ += ["dotplot_ranef", "dotplot_ranef_data", "plot_merMod", "plot_merMod_data",  # Track Z3
            "plot_ranef_data", "qqmath_merMod", "qqmath_merMod_data", "qqmath_ranef",
            "qqmath_ranef_data", "xyplot_profile", "xyplot_profile_data"]
from .plots import (densityplot_profile_data, dotplot_coef_data, plot_allFit_data,  # Track Z3
                    plot_coef_data)
__all__ += ["densityplot_profile_data", "dotplot_coef_data", "plot_allFit_data",  # Track Z3
            "plot_coef_data"]
from .plots import (plot_lmList4_confint_data, plot_lmList4_data,  # Track P1
                    splom_profile_data)
__all__ += ["plot_lmList4_confint_data", "plot_lmList4_data", "splom_profile_data"]  # Track P1
