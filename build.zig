// Build for lme4python. Replaces the Makefile; mirrors its sources, flags and
// outputs exactly. See docs/tracks/TRACK_W_NOTES.md.
//
// The one numerical trap: Zig/clang defaults to the native CPU, and this
// machine has FMA, so clang may fuse multiply-adds. R's lme4/Matrix were built
// by gcc for generic x86-64. So the default target here is baseline x86-64
// (-Dcpu=native is the opt-in override). See TRACK_W_NOTES.md for the control.

const std = @import("std");

const ss_inc = [_][]const u8{
    "src/compat",
    "vendor/suitesparse/SuiteSparse_config",
    "vendor/suitesparse/AMD/Include",
    "vendor/suitesparse/COLAMD/Include",
    "vendor/suitesparse/CAMD/Include",
    "vendor/suitesparse/CCOLAMD/Include",
    "vendor/suitesparse/CHOLMOD/Include",
    "vendor/suitesparse/CHOLMOD",
    "vendor/suitesparse/CHOLMOD/SuiteSparse_metis/include",
    "vendor/suitesparse/CHOLMOD/SuiteSparse_metis/GKlib",
    "vendor/suitesparse/CHOLMOD/SuiteSparse_metis/libmetis",
};

const cholmod_test_inc = [_][]const u8{
    "src/compat",
    "vendor/suitesparse/CHOLMOD/Include",
    "vendor/suitesparse/SuiteSparse_config",
};

const eigen_inc = [_][]const u8{
    "vendor/eigen",
    "src/compat",
    "vendor/suitesparse/CHOLMOD/Include",
    "vendor/suitesparse/SuiteSparse_config",
};

const core_inc = [_][]const u8{ "src", "src/core" };

const c_flags = [_][]const u8{
    "-O2",
    "-std=c11",
    "-DNDEBUG",
    "-DNPRINT",
    "-DNTIMER",
    // R's Matrix builds CHOLMOD from inside CHOLMOD/, so its error handler
    // reports e.g. 'Cholesky/t_cholmod_rowfac_worker.c' (Track V, E5).
    // Both spellings: zig's clang sees the include as './vendor/...', gcc as
    // 'vendor/...'.
    "-fmacro-prefix-map=./vendor/suitesparse/CHOLMOD/=",
    "-fmacro-prefix-map=vendor/suitesparse/CHOLMOD/=",
};

const cxx_flags = [_][]const u8{
    "-std=c++17",
    "-O2",
    "-DNDEBUG",
    // lme4's Makevars: vectorization changes floating-point summation order.
    "-DEIGEN_DONT_VECTORIZE",
};

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{
        // Baseline x86-64, as gcc's generic default that R's build used.
        .default_target = .{ .cpu_arch = .x86_64, .cpu_model = .baseline },
    });
    // Owner (2026-11-30): Debug, ReleaseSafe and ReleaseFast must all give R's bits.
    const optimize = b.option(std.builtin.Optimize, "optimize", "debug, safe, fast (default), small") orelse .fast;

    const blas_dir = b.option(
        []const u8,
        "blas-dir",
        "Directory holding liblapack/libblas, or libscipy_openblas (default: this machine's conda)",
    ) orelse "/home/psoler/.local/miniconda3/lib";
    const blas_path = b.graph.cwdRelativePath(blas_dir);
    const blas = Blas{
        .kind = b.option(BlasKind, "blas", "BLAS/LAPACK flavour (default: system liblapack + libblas)") orelse .system,
        .path = blas_path,
        // e.g. '$ORIGIN' for the wheel (packaging, Track X); default: blas-dir.
        .rpath = b.option([]const u8, "rpath", "RUNPATH of liblme4core.so and the tests (default: blas-dir)"),
    };

    // --- libsuitesparse.a: vendored SuiteSparse subset -----------------------
    const ss_mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        // UB checks trap without a runtime: the UBSan runtime pulls in compiler-rt, whose musl
        // exp/log then displace glibc's (debug builds differed from R by 1 ulp).
        .sanitize_c = .trap,
        .pic = true,
        .link_libc = true,
    });
    addIncludes(b, ss_mod, &ss_inc);
    // scipy-openblas32 prefixes every symbol: rename CHOLMOD's BLAS calls (the
    // token pasted by SuiteSparse_config.h's SUITESPARSE_FORTRAN is rescanned).
    if (blas.kind == .@"scipy-openblas") for (scipy_blas_names) |n| ss_mod.addCMacro(n, b.fmt("scipy_{s}", .{n}));
    var ss_files: std.ArrayList([]const u8) = .empty;
    defer ss_files.deinit(b.allocator);
    appendSourceList(b, &ss_files, "src/cholmod_sources.txt", "vendor/suitesparse/CHOLMOD");
    appendGlobbed(b, &ss_files, "vendor/suitesparse/AMD/Source");
    appendGlobbed(b, &ss_files, "vendor/suitesparse/COLAMD/Source");
    appendGlobbed(b, &ss_files, "vendor/suitesparse/CAMD/Source");
    appendGlobbed(b, &ss_files, "vendor/suitesparse/CCOLAMD/Source");
    appendGlobbed(b, &ss_files, "vendor/suitesparse/SuiteSparse_config");
    // addCSourceFile per file, not addCSourceFiles: Zig 0.17.1's dep tracking
    // for the multi-source form misses headers (see TRACK_W_NOTES Pitfall 108).
    for (ss_files.items) |f| ss_mod.addCSourceFile(.{ .file = b.path(f), .flags = &c_flags });
    ss_mod.addCSourceFile(.{ .file = b.path("src/compat/lme4_rmath_support.c"), .flags = &c_flags });
    const ss_lib = b.addLibrary(.{ .name = "suitesparse", .linkage = .static, .root_module = ss_mod });
    b.installArtifact(ss_lib);

    // --- liblme4core.a: ported lme4 C++ core + C interface -------------------
    const core_sources = [_][]const u8{
        "src/core/predModule.cpp",
        "src/core/respModule.cpp",
        "src/core/glmFamily.cpp",
        "src/capi/lme4_capi.cpp",
        "src/core/optimizer.cpp",
    };
    const core_lib_mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        // UB checks trap without a runtime: the UBSan runtime pulls in compiler-rt, whose musl
        // exp/log then displace glibc's (debug builds differed from R by 1 ulp).
        .sanitize_c = .trap,
        .pic = true,
        .link_libc = true,
        .link_libcpp = true,
    });
    addIncludes(b, core_lib_mod, &core_inc);
    addIncludes(b, core_lib_mod, &eigen_inc);
    for (core_sources) |f| core_lib_mod.addCSourceFile(.{ .file = b.path(f), .flags = &cxx_flags });
    // Standalone R-nmath subset (C), linked into both the static and shared core.
    core_lib_mod.addCSourceFile(.{ .file = b.path("src/compat/lme4_nmath.c"), .flags = &c_flags });
    const core_lib = b.addLibrary(.{ .name = "lme4core", .linkage = .static, .root_module = core_lib_mod });
    b.installArtifact(core_lib);

    // --- liblme4core.so: core + static SuiteSparse, BLAS dynamic (as R) ------
    const so_mod = coreModule(b, target, optimize, &core_sources, &core_inc, &eigen_inc);
    so_mod.linkLibrary(ss_lib);
    addBlas(so_mod, blas);
    const core_so = b.addLibrary(.{ .name = "lme4core", .linkage = .dynamic, .root_module = so_mod });
    core_so.link_z_defs = true;
    // Zig's compiler-rt carries musl exp/log; in debug builds they displaced glibc's (1-ulp
    // differences vs R). Never bundle it: libm calls must resolve to the system libm, as R's do.
    core_so.bundle_compiler_rt = false;
    core_so.setVersionScript(b.path("src/capi/exports.map"));
    b.installArtifact(core_so);

    // --- C/C++ tests ---------------------------------------------------------
    const test_step = b.step("test", "Run all C/C++ tests");

    // test-cholmod: exact CHOLMOD call sequence lme4 uses.
    runTest(b, test_step, "test-cholmod", testExec(b, target, optimize, .{
        .name = "test_cholmod",
        .file = "tests/c/test_cholmod.c",
        .flags = &c_flags,
        .inc = &cholmod_test_inc,
        .libs = &.{ss_lib},
        .blas = blas,
    }));

    // test-eigen: vendored Eigen's CHOLMOD wrapper with lme4's flags.
    runTest(b, test_step, "test-eigen", testExec(b, target, optimize, .{
        .name = "test_eigen",
        .file = "tests/c/test_eigen.cpp",
        .flags = &cxx_flags,
        .inc = &eigen_inc,
        .libs = &.{ss_lib},
        .blas = blas,
    }));

    // test-lme4-cholmod: ported lme4CholmodDecomposition in merPredD's sequence.
    runTest(b, test_step, "test-lme4-cholmod", testExec(b, target, optimize, .{
        .name = "test_lme4_cholmod",
        .file = "tests/c/test_lme4_cholmod.cpp",
        .flags = &cxx_flags,
        .inc = &eigen_inc,
        .extra_inc = &.{"src/core"},
        .libs = &.{ss_lib},
        .blas = blas,
    }));

    // test-sleepstudy-cholmod: R's real LamtUt through the ported path.
    runTest(b, test_step, "test-sleepstudy-cholmod", testExec(b, target, optimize, .{
        .name = "test_sleepstudy_cholmod",
        .file = "tests/c/test_sleepstudy_cholmod.cpp",
        .flags = &cxx_flags,
        .inc = &eigen_inc,
        .extra_inc = &.{ "src/core", "tests/c" },
        .libs = &.{ss_lib},
        .blas = blas,
    }));

    // test-nmath: our R-nmath subset (src/compat/lme4_nmath.c) vs R bitwise.
    runTest(b, test_step, "test-nmath", testExec(b, target, optimize, .{
        .name = "test_nmath",
        .file = "tests/c/test_nmath.c",
        .flags = &c_flags,
        .inc = &.{},
        .extra_inc = &.{"src"},
        .libs = &.{core_lib},
        .blas = blas,
    }));

    // test-sleepstudy-deviance: R's arrays through the C interface only.
    runTest(b, test_step, "test-sleepstudy-deviance", testExec(b, target, optimize, .{
        .name = "test_sleepstudy_deviance",
        .file = "tests/c/test_sleepstudy_deviance.cpp",
        .flags = &cxx_flags,
        .inc = &eigen_inc,
        .extra_inc = &.{ "src", "tests/c" },
        .libs = &.{ core_lib, ss_lib },
        .blas = blas,
    }));

    // test-metis-rng: METIS ordering is independent of the R RNG shim.
    runTest(b, test_step, "test-metis-rng", testExec(b, target, optimize, .{
        .name = "test_metis_rng",
        .file = "tests/c/test_metis_rng.c",
        .flags = &c_flags,
        .inc = &cholmod_test_inc,
        .extra_inc = &.{"vendor/suitesparse/CHOLMOD/SuiteSparse_metis/include"},
        .libs = &.{ss_lib},
        .blas = blas,
    }));

    // test-cholmod-handler: R's warning text and runtime errors (Track V).
    runTest(b, test_step, "test-cholmod-handler", testExec(b, target, optimize, .{
        .name = "test_cholmod_handler",
        .file = "tests/c/test_cholmod_handler.cpp",
        .flags = &cxx_flags,
        .inc = &eigen_inc,
        .extra_inc = &.{ "src", "tests/c" },
        .libs = &.{ core_lib, ss_lib },
        .blas = blas,
    }));
}

fn addIncludes(b: *std.Build, m: *std.Build.Module, dirs: []const []const u8) void {
    for (dirs) |d| m.addIncludePath(b.path(d));
}

fn coreModule(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.Optimize,
    sources: []const []const u8,
    inc: []const []const u8,
    eigen: []const []const u8,
) *std.Build.Module {
    const m = b.createModule(.{
        .target = target,
        .optimize = optimize,
        // UB checks trap without a runtime: the UBSan runtime pulls in compiler-rt, whose musl
        // exp/log then displace glibc's (debug builds differed from R by 1 ulp).
        .sanitize_c = .trap,
        .pic = true,
        .link_libc = true,
        .link_libcpp = true,
    });
    addIncludes(b, m, inc);
    addIncludes(b, m, eigen);
    for (sources) |f| m.addCSourceFile(.{ .file = b.path(f), .flags = &cxx_flags });
    m.addCSourceFile(.{ .file = b.path("src/compat/lme4_nmath.c"), .flags = &c_flags });
    return m;
}

const BlasKind = enum { system, @"scipy-openblas" };

const Blas = struct {
    kind: BlasKind,
    path: std.Build.LazyPath,
    rpath: ?[]const u8,
};

// The BLAS/LAPACK symbols libsuitesparse.a references (nm --undefined-only).
const scipy_blas_names = [_][]const u8{
    "dgemm_", "dgemv_", "dpotrf_", "dsyrk_", "dtrsm_", "dtrsv_",
    "zgemm_", "zgemv_", "zherk_", "zpotrf_", "ztrsm_", "ztrsv_",
};

fn addBlas(m: *std.Build.Module, blas: Blas) void {
    m.addLibraryPath(blas.path);
    if (blas.rpath) |r| m.addRPathSpecial(r) else m.addRPath(blas.path);
    switch (blas.kind) {
        .system => {
            m.linkSystemLibrary("lapack", .{ .use_pkg_config = .no, .preferred_link_mode = .dynamic });
            m.linkSystemLibrary("blas", .{ .use_pkg_config = .no, .preferred_link_mode = .dynamic });
        },
        .@"scipy-openblas" => m.linkSystemLibrary("scipy_openblas", .{ .use_pkg_config = .no, .preferred_link_mode = .dynamic }),
    }
    m.linkSystemLibrary("m", .{ .use_pkg_config = .no });
}

const TestSpec = struct {
    name: []const u8,
    file: []const u8,
    flags: []const []const u8,
    inc: []const []const u8,
    extra_inc: []const []const u8 = &.{},
    libs: []const *std.Build.Step.Compile,
    blas: Blas,
};

fn testExec(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.Optimize, spec: TestSpec) *std.Build.Step.Compile {
    const m = b.createModule(.{
        .target = target,
        .optimize = optimize,
        // UB checks trap without a runtime: the UBSan runtime pulls in compiler-rt, whose musl
        // exp/log then displace glibc's (debug builds differed from R by 1 ulp).
        .sanitize_c = .trap,
        .pic = true,
        .link_libc = true,
        .link_libcpp = true,
    });
    addIncludes(b, m, spec.inc);
    addIncludes(b, m, spec.extra_inc);
    m.addCSourceFile(.{ .file = b.path(spec.file), .flags = spec.flags });
    for (spec.libs) |lib| m.linkLibrary(lib);
    addBlas(m, spec.blas);
    const exe = b.addExecutable(.{ .name = spec.name, .root_module = m });
    exe.bundle_compiler_rt = false; // as core_so: system libm only
    return exe;
}

fn runTest(
    b: *std.Build,
    test_step: *std.Build.Step,
    name: []const u8,
    exe: *std.Build.Step.Compile,
) void {
    const run = b.addRunArtifact(exe);
    run.setCwd(b.path("."));
    for (testArgs(name)) |a| run.addArg(a);
    const s = b.step(name, name);
    s.dependOn(&run.step);
    test_step.dependOn(&run.step);
}

fn testArgs(name: []const u8) []const []const u8 {
    // Only these two take fixture paths (see Makefile).
    if (std.mem.eql(u8, name, "test-sleepstudy-cholmod")) return &.{"tests/fixtures/sleepstudy_ml"};
    if (std.mem.eql(u8, name, "test-sleepstudy-deviance")) return &.{"tests/fixtures/sleepstudy_ml"};
    if (std.mem.eql(u8, name, "test-nmath")) return &.{"tests/fixtures/nmath"};
    if (std.mem.eql(u8, name, "test-cholmod-handler"))
        return &.{ "tests/fixtures/sleepstudy_ml", "tests/fixtures/leftovers/cholmod_notposdef" };
    return &.{};
}

fn appendSourceList(b: *std.Build, list: *std.ArrayList([]const u8), list_path: []const u8, prefix: []const u8) void {
    const data = b.root.root_dir.handle.readFileAlloc(b.graph.io, list_path, b.allocator, .limited(1 << 20)) catch |e| std.debug.panic("cannot read {s}: {t}", .{ list_path, e });
    defer b.allocator.free(data);
    var it = std.mem.tokenizeAny(u8, data, "\r\n");
    while (it.next()) |line| {
        if (line.len == 0) continue;
        list.append(b.allocator, b.pathJoin(&.{ prefix, line })) catch @panic("OOM");
    }
}

fn appendGlobbed(b: *std.Build, list: *std.ArrayList([]const u8), dir: []const u8) void {
    const d = b.root.root_dir.handle.openDir(b.graph.io, dir, .{ .iterate = true }) catch |e| std.debug.panic("cannot open {s}: {t}", .{ dir, e });
    defer d.close(b.graph.io);
    var it = d.iterate();
    while (it.next(b.graph.io) catch @panic("iterate")) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".c")) continue;
        list.append(b.allocator, b.pathJoin(&.{ dir, entry.name })) catch @panic("OOM");
    }
}