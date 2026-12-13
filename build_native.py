"""Compile the optional search backend in-place using the active Python environment."""

import sys

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

setup(
    ext_modules=[
        Pybind11Extension(
            "azchess._native",
            ["native/search.cpp"],
            depends=["native/chess.hpp"],
            cxx_std=20,
            extra_compile_args=["/O2", "/fp:precise"]
            if sys.platform == "win32"
            else ["-O3", "-ffp-contract=off"],
        )
    ],
    script_args=["build_ext", "--inplace"],
)
