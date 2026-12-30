"""Only names the wheel's platform; everything else is in pyproject.toml."""

from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel


class Wheel(bdist_wheel):
    def get_tag(self):
        if not Path("src/orge/liborge.so").exists():
            raise SystemExit("src/orge/liborge.so is missing: run native/build.sh first")
        # One wheel for every Python 3, since the library is called through ctypes. It uses symbols of glibc up to 2.34.
        return "py3", "none", "manylinux_2_34_x86_64"


class WithLibrary(Distribution):
    def has_ext_modules(self):
        return True  # The package holds a compiled library, although setuptools does not build it.


setup(cmdclass={"bdist_wheel": Wheel}, distclass=WithLibrary)
