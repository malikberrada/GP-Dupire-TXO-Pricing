"""Standalone C ABI, no CMake, no Python or NumPy header dependency."""

from pathlib import Path
import os, shlex, subprocess, sys
from setuptools import setup, Distribution
from setuptools.command.build_py import build_py


class NativeDistribution(Distribution):
    def has_ext_modules(self):
        return True


class Build(build_py):
    def run(self):
        super().run()
        windows = sys.platform == "win32"
        out = (
            Path(self.build_lib)
            / "better_dupire"
            / ("libdupire.dll" if windows else "libdupire.so")
        )
        cmd = (
            [sys.executable, "-m", "ziglang", "c++"]
            if windows
            else shlex.split(os.environ.get("CXX", "c++"))
        )
        flags = ["-std=c++17", "-O3", "-fno-fast-math", "-shared"]
        if windows:
            flags += [
                "-target",
                "x86_64-windows-gnu",
                "-fno-exceptions",
                "-fno-rtti",
                "-s",
            ]
        else:
            flags += ["-fPIC", "-fvisibility=hidden"]
        print("Compiling native CPU pricing library", flush=True)
        subprocess.check_call(
            [*cmd, *flags, "src/better_dupire/native/engine.cpp", "-o", str(out)]
        )


setup(distclass=NativeDistribution, cmdclass={"build_py": Build})
