from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

setup(ext_modules=[Pybind11Extension("mrirecon._core", ["cpp/bindings.cpp", "cpp/recon.cpp"],
                                     depends=["cpp/recon.hpp"], cxx_std=17)])
