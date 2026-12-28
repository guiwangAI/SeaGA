"""CUDA kernels for geometry training and texture fusion."""

import ctypes
import os

from seaga.paths import NATIVE


def library_path(name):
    suffix = '.dll' if os.name == 'nt' else '.so'
    return NATIVE / (name + suffix)


def load_library(name):
    # All native entry points use the C calling convention on both platforms.
    return ctypes.CDLL(str(library_path(name)))
