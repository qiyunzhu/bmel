import os
import subprocess
import sys
import tempfile

import numpy as np
from Cython.Build import cythonize
from setuptools import Extension, find_packages, setup


def _detect_openmp_flags():
    """Probe compiler OpenMP support across Linux GCC, macOS Clang, and MSVC."""
    if os.environ.get("BMEL_NO_OPENMP", "0") == "1":
        return [], []

    if sys.platform == "win32":
        return ["/O2", "/openmp"], []

    # Probe `-fopenmp` with the configured C compiler (handles macOS Apple Clang cleanly)
    cc = os.environ.get("CC", "cc")
    compile_flags = ["-O3"]
    link_flags = []
    if os.environ.get("BMEL_NATIVE", "0") == "1":
        compile_flags.append("-march=native")

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            src = os.path.join(tmpdir, "omp_test.c")
            out = os.path.join(tmpdir, "omp_test")
            with open(src, "w", encoding="utf-8") as fh:
                fh.write("#include <omp.h>\nint main(void) { return omp_get_max_threads() < 0; }\n")
            res = subprocess.run(
                [cc, "-fopenmp", src, "-o", out],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            if res.returncode == 0:
                compile_flags.append("-fopenmp")
                link_flags.append("-fopenmp")
    except OSError:
        pass
    return compile_flags, link_flags


extra_compile_args, extra_link_args = _detect_openmp_flags()

extensions = [
    Extension(
        "bmel._c_bme_dfree",
        ["src/bmel/_c_bme_dfree.pyx"],
        include_dirs=[np.get_include()],
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
    ),
    Extension(
        "bmel._c_lazy_dm",
        ["src/bmel/_c_lazy_dm.pyx"],
        include_dirs=[np.get_include()],
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
    ),
    Extension(
        "bmel._c_radius_r",
        ["src/bmel/_c_radius_r.pyx"],
        include_dirs=[np.get_include()],
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
    ),
    Extension(
        "bmel._c_bnni",
        ["src/bmel/_c_bnni.pyx"],
        include_dirs=[np.get_include()],
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
    ),
    Extension(
        "bmel._c_bspr",
        ["src/bmel/_c_bspr.pyx"],
        include_dirs=[np.get_include()],
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
    ),
]

setup(
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    ext_modules=cythonize(
        extensions,
        compiler_directives={
            "language_level": "3",
            "boundscheck": False,
            "wraparound": False,
            "cdivision": True,
            "initializedcheck": False,
        },
    ),
)
