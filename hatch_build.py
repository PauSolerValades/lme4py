"""Wheel build hook (Track X): build liblme4core.so with Zig from PyPI against
scipy-openblas32 and put both into lme4py/_lib/ (RUNPATH $ORIGIN).

shortcut: Linux x86_64 only (manylinux_2_28); other platforms raise here.
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

TARGET = "x86_64-linux-gnu.2.28"     # glibc 2.28 -> manylinux_2_28
TAG = "py3-none-manylinux_2_28_x86_64"


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version: str, build_data: dict) -> None:
        if self.target_name != "wheel" or version == "editable":
            return
        if sys.platform != "linux" or platform.machine() != "x86_64":
            raise RuntimeError("lme4py wheels are built for Linux x86_64 only for now")
        import scipy_openblas32

        blas_dir = Path(scipy_openblas32.get_lib_dir())
        self._tmp = tempfile.TemporaryDirectory(prefix="lme4py-build-")
        tmp = Path(self._tmp.name)
        # Baseline x86-64 as the dev build (DESIGN D28: no FMA); own caches so the
        # build needs no HOME and leaves nothing behind.
        cmd = [sys.executable, "-m", "ziglang", "build",
               f"-Dtarget={TARGET}", "-Dcpu=baseline",
               "-Dblas=scipy-openblas", f"-Dblas-dir={blas_dir}", "-Drpath=$ORIGIN",
               "--prefix", str(tmp / "out")]
        env = {**os.environ, "ZIG_LOCAL_CACHE_DIR": str(tmp / "cache"),
               "ZIG_GLOBAL_CACHE_DIR": str(tmp / "gcache")}
        subprocess.run(cmd, cwd=self.root, env=env, check=True)

        lib = tmp / "_lib"
        lib.mkdir()
        shutil.copy2(tmp / "out" / "lib" / "liblme4core.so", lib)
        # Strip debug info: it is ~4/5 of the file, and it embeds this machine's build
        # paths. Symbols of interest are dynamic (exports.map), so nothing is lost.
        subprocess.run(["strip", "--strip-debug", str(lib / "liblme4core.so")], check=True)
        for f in blas_dir.iterdir():     # libscipy_openblas.so + its libgfortran/libquadmath
            if f.is_file() and ".so" in f.name:
                shutil.copy2(f, lib)
        lic = next(Path(scipy_openblas32.__file__).parent.parent.glob(
            "scipy_openblas32-*.dist-info/licenses/LICENSE.txt"))
        shutil.copy2(lic, lib / "LICENSE.scipy-openblas32.txt")
        for f in lib.iterdir():
            build_data["force_include"][str(f)] = f"lme4py/_lib/{f.name}"
        build_data["pure_python"] = False
        build_data["tag"] = TAG

    def finalize(self, version: str, build_data: dict, artifact_path: str) -> None:
        if getattr(self, "_tmp", None) is not None:
            self._tmp.cleanup()
