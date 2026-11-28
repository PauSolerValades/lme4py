# Build the vendored SuiteSparse subset (CHOLMOD + ordering deps) as a static
# library. Mirrors R's Matrix 1.7-5 src/SuiteSparse/*/Makefile source lists and
# include flags exactly, so our numerics match R's.
#
# The CHOLMOD source list (src/cholmod_sources.txt) is R's exact list, extracted
# from Matrix_1.7-5 src/SuiteSparse/CHOLMOD/Makefile (`sources = ...`). It
# intentionally uses an explicit list
# rather than a wildcard: the t_*.c files are templates #included by their
# parents, and CHOLMOD's METIS is #included by cholmod_metis_wrapper.c.
#
# All of R's CHOLMOD is built, including Supernodal (BLAS) and METIS: lme4
# leaves Eigen's default supernodal=CHOLMOD_AUTO and CHOLMOD's default ordering
# strategy, so both are reachable on larger models (sleepstudy: AMD, simplicial).
# Linking needs BLAS/LAPACK (see BLAS_LIBS).

VENDOR := vendor/suitesparse
BUILD  := build
CC     ?= cc
AR     ?= ar
RANLIB ?= ranlib
CFLAGS ?= -O2 -fPIC -std=c11
CPPFLAGS_COMMON := -DNDEBUG -DNPRINT -DNTIMER

SS_INC := \
	-I$(CURDIR)/src/compat \
	-I$(VENDOR)/SuiteSparse_config \
	-I$(VENDOR)/AMD/Include \
	-I$(VENDOR)/COLAMD/Include \
	-I$(VENDOR)/CAMD/Include \
	-I$(VENDOR)/CCOLAMD/Include
CHOLMOD_INC := $(SS_INC) -I$(VENDOR)/CHOLMOD/Include -I$(VENDOR)/CHOLMOD \
	-I$(VENDOR)/CHOLMOD/SuiteSparse_metis/include \
	-I$(VENDOR)/CHOLMOD/SuiteSparse_metis/GKlib \
	-I$(VENDOR)/CHOLMOD/SuiteSparse_metis/libmetis

CHOLMOD_SRC := $(addprefix $(VENDOR)/CHOLMOD/,$(shell cat src/cholmod_sources.txt))
AMD_SRC     := $(wildcard $(VENDOR)/AMD/Source/*.c)
COLAMD_SRC  := $(wildcard $(VENDOR)/COLAMD/Source/*.c)
CAMD_SRC    := $(wildcard $(VENDOR)/CAMD/Source/*.c)
CCOLAMD_SRC := $(wildcard $(VENDOR)/CCOLAMD/Source/*.c)
CFG_SRC     := $(VENDOR)/SuiteSparse_config/SuiteSparse_config.c
SUPPORT_SRC := src/compat/lme4_rmath_support.c

VENDOR_SRC := $(CHOLMOD_SRC) $(AMD_SRC) $(COLAMD_SRC) $(CAMD_SRC) \
	$(CCOLAMD_SRC) $(CFG_SRC)
OBJ := $(patsubst $(VENDOR)/%.c,$(BUILD)/%.o,$(VENDOR_SRC)) \
	$(patsubst src/compat/%.c,$(BUILD)/src/compat/%.o,$(SUPPORT_SRC))

LIB := $(BUILD)/libsuitesparse.a

.PHONY: all clean
all: $(LIB)

# Our shims are #included by vendored sources (e.g. R_ext/Random.h by METIS):
# rebuild SuiteSparse when they change (explicit targets; found at E4).
$(OBJ): $(wildcard src/compat/*.h src/compat/R_ext/*.h)

$(LIB): $(OBJ)
	@mkdir -p $(@D)
	@$(AR) -cr $@ $(OBJ)
	$(RANLIB) $@
	@echo "built $@ ($(words $(OBJ)) objects)"

# __FILE__ as R's Matrix build sees it (compiled from inside CHOLMOD/): CHOLMOD's
# error handler reports e.g. 'Cholesky/t_cholmod_rowfac_worker.c' (Track V, E5).
# Only string constants change. Objects depend on this Makefile so flags apply.
$(BUILD)/%.o: $(VENDOR)/%.c Makefile
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) $(CPPFLAGS_COMMON) -fmacro-prefix-map=$(VENDOR)/CHOLMOD/= $(CHOLMOD_INC) -c $< -o $@

$(BUILD)/src/compat/%.o: src/compat/%.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) $(CPPFLAGS_COMMON) $(CHOLMOD_INC) -c $< -o $@

clean:
	rm -rf $(BUILD)

# --- tests ---
# Acceptance test for the vendor/build track: exercises the exact CHOLMOD call
# sequence lme4 uses (analyze -> factorize beta=1 -> solve -> ldetL2) on a small
# known SPD system, independent of the lmer pipeline.
TESTS_DIR := tests/c
CHOLMOD_INC_TEST := -Isrc/compat -I$(VENDOR)/CHOLMOD/Include -I$(VENDOR)/SuiteSparse_config

# BLAS/LAPACK: used by supernodal CHOLMOD (reachable, see header). Match R's
# Matrix, which links conda's OpenBLAS.
# shortcut: path is this machine's conda; make it configurable when we package (pip build).
BLAS_LIBS ?= -L/home/psoler/.local/miniconda3/lib -llapack -lblas -Wl,-rpath,/home/psoler/.local/miniconda3/lib

test-cholmod: $(LIB)
	@mkdir -p $(BUILD)/tests
	$(CC) $(CFLAGS) $(CPPFLAGS_COMMON) $(CHOLMOD_INC_TEST) \
		$(TESTS_DIR)/test_cholmod.c $(LIB) $(BLAS_LIBS) -lm -o $(BUILD)/tests/test_cholmod
	@$(BUILD)/tests/test_cholmod

.PHONY: test-cholmod
# --- Eigen (header-only, vendored from RcppEigen 0.3.4.0.2; see D4) ---
# lme4's Makevars: -DNDEBUG -DEIGEN_DONT_VECTORIZE. Keep identical: vectorization
# changes floating-point summation order.
CXX ?= c++
CXXFLAGS_LME4 := -std=c++17 -O2 -fPIC -DNDEBUG -DEIGEN_DONT_VECTORIZE
EIGEN_INC := -Ivendor/eigen -Isrc/compat -I$(VENDOR)/CHOLMOD/Include -I$(VENDOR)/SuiteSparse_config

test-eigen: $(LIB)
	@mkdir -p $(BUILD)/tests
	$(CXX) $(CXXFLAGS_LME4) $(EIGEN_INC) $(TESTS_DIR)/test_eigen.cpp $(LIB) $(BLAS_LIBS) -lm -o $(BUILD)/tests/test_eigen
	@$(BUILD)/tests/test_eigen

.PHONY: test-eigen

# lme4's own CHOLMOD subclass (src/core), used the way merPredD uses it.
test-lme4-cholmod: $(LIB)
	@mkdir -p $(BUILD)/tests
	$(CXX) $(CXXFLAGS_LME4) -Isrc/core $(EIGEN_INC) $(TESTS_DIR)/test_lme4_cholmod.cpp $(LIB) $(BLAS_LIBS) -lm -o $(BUILD)/tests/test_lme4_cholmod
	@$(BUILD)/tests/test_lme4_cholmod

.PHONY: test-lme4-cholmod

# R's real sleepstudy LamtUt through the ported CHOLMOD path vs R's ldL2/perm.
test-sleepstudy-cholmod: $(LIB)
	@mkdir -p $(BUILD)/tests
	$(CXX) $(CXXFLAGS_LME4) -Isrc/core -I$(TESTS_DIR) $(EIGEN_INC) $(TESTS_DIR)/test_sleepstudy_cholmod.cpp $(LIB) $(BLAS_LIBS) -lm -o $(BUILD)/tests/test_sleepstudy_cholmod
	@$(BUILD)/tests/test_sleepstudy_cholmod tests/fixtures/sleepstudy_ml

.PHONY: test-sleepstudy-cholmod

test: test-cholmod test-eigen test-lme4-cholmod test-sleepstudy-cholmod
.PHONY: test

# --- Track A: ported lme4 2.0-6 C++ core + C interface (src/lme4_capi.h) ---
# build/liblme4core.a holds core + capi only; link it with $(LIB) and BLAS.
CORE_INC := -Isrc -Isrc/core $(EIGEN_INC)
CORE_SRC := src/core/predModule.cpp src/core/respModule.cpp src/capi/lme4_capi.cpp src/core/optimizer.cpp
CORE_HDR := src/lme4_capi.h $(wildcard src/core/*.h) src/compat/lme4_rmath_support.h
CORE_OBJ := $(patsubst %.cpp,$(BUILD)/%.o,$(CORE_SRC))
CORE_LIB := $(BUILD)/liblme4core.a

# Explicit targets: a recipe-less *pattern* rule does not add prerequisites in GNU
# make, so header edits never triggered a rebuild (found at E1 and,
# independently, by Track V).
$(CORE_OBJ): $(CORE_HDR)
$(BUILD)/src/%.o: src/%.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_LME4) $(CORE_INC) -c $< -o $@

$(CORE_LIB): $(CORE_OBJ)
	@mkdir -p $(@D)
	@$(AR) -cr $@ $(CORE_OBJ)
	$(RANLIB) $@

core: $(CORE_LIB)
.PHONY: core

# R's sleepstudy construction arrays through the C interface only:
# lmer_Deviance at theta_t0 then theta_hat vs R's deviance/ldL2/LamtUt/fixef.
test-sleepstudy-deviance: $(CORE_LIB) $(LIB)
	@mkdir -p $(BUILD)/tests
	$(CXX) $(CXXFLAGS_LME4) -Isrc -I$(TESTS_DIR) $(EIGEN_INC) $(TESTS_DIR)/test_sleepstudy_deviance.cpp $(CORE_LIB) $(LIB) $(BLAS_LIBS) -lm -o $(BUILD)/tests/test_sleepstudy_deviance
	@$(BUILD)/tests/test_sleepstudy_deviance tests/fixtures/sleepstudy_ml

.PHONY: test-sleepstudy-deviance
test: test-sleepstudy-deviance

# Shared library for Python (ctypes, D10): core + capi + static SuiteSparse,
# BLAS dynamic (as R). Exports only lme4_* (src/capi/exports.map).
CORE_SO := $(BUILD)/liblme4core.so
$(CORE_SO): $(CORE_OBJ) $(LIB) src/capi/exports.map
	$(CXX) -shared -o $@ $(CORE_OBJ) $(LIB) $(BLAS_LIBS) -lm \
		-Wl,--version-script=src/capi/exports.map -Wl,-z,defs
shared: $(CORE_SO)
.PHONY: shared

# Track R: CHOLMOD's METIS does not read the R RNG shim (src/compat/R_ext/Random.h):
# same ordering after the shim's RNG advanced; control: METIS's own seed matters.
test-metis-rng: $(LIB)
	@mkdir -p $(BUILD)/tests
	$(CC) $(CFLAGS) $(CPPFLAGS_COMMON) $(CHOLMOD_INC_TEST) -I$(VENDOR)/CHOLMOD/SuiteSparse_metis/include \
		$(TESTS_DIR)/test_metis_rng.c $(LIB) $(BLAS_LIBS) -lm -o $(BUILD)/tests/test_metis_rng
	@$(BUILD)/tests/test_metis_rng

.PHONY: test-metis-rng
test: test-metis-rng

# Track V (E5): CHOLMOD error handler through the C API: R's warnings (count, text) at a
# degenerate theta; CHOLMOD allocation failures -> LME4_ERR_RUNTIME with R's text, no crash.
test-cholmod-handler: $(CORE_LIB) $(LIB)
	@mkdir -p $(BUILD)/tests
	$(CXX) $(CXXFLAGS_LME4) -Isrc -I$(TESTS_DIR) $(EIGEN_INC) $(TESTS_DIR)/test_cholmod_handler.cpp $(CORE_LIB) $(LIB) $(BLAS_LIBS) -lm -o $(BUILD)/tests/test_cholmod_handler
	@$(BUILD)/tests/test_cholmod_handler tests/fixtures/sleepstudy_ml tests/fixtures/leftovers/cholmod_notposdef

.PHONY: test-cholmod-handler
test: test-cholmod-handler
