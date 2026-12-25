# SPDX-License-Identifier: AGPL-3.0-only WITH AdditionRef-Linking-Attribution-Exception
# Copyright (C) 2026 srose69. NVFP4EffMA; see NOTICE, LICENSE and LICENSE-EXCEPTION (additional terms).
"""Build of the NVFP4EffMA PyTorch extension: ``pip install ./binds/python --no-build-isolation`` (from the repository root).
Architectures: NVFP4EFFMA_ARCHS="61 75", else TORCH_CUDA_ARCH_LIST="6.1;7.5", else the GPUs visible to PyTorch, else sm_50..sm_90;
those outside sm_50..sm_90 are dropped (native FP4, or too old).
EXPERIMENTAL_SM120_PTX=1 overrides architecture selection with sm_89 SASS + compute_89 PTX.
EXPERIMENTAL_NATIVE_SM120=1 also accepts the native-FP4 architectures (sm_100..sm_121) that this nvcc can generate. Other variables: CUDA_HOME, NVFP4EFFMA_CCBIN, NVFP4EFFMA_FLAGS, MAX_JOBS, NVFP4EFFMA_ROOT."""
import os
import re
import subprocess
import sys

from setuptools import find_packages, setup

try:
    import torch
    from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CUDAExtension
except ImportError as e:  # build isolation hides the installed torch
    sys.exit(f"NVFP4EffMA needs PyTorch at build time ({e}); install torch first and use "
             "`pip install --no-build-isolation ...`")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("NVFP4EFFMA_ROOT", os.path.normpath(os.path.join(HERE, "..", "..")))
HEADER = os.path.join(ROOT, "include", "nvfp4effma.h")
if not os.path.isfile(HEADER):
    sys.exit(f"NVFP4EffMA sources not found at {ROOT}; build from a repository checkout or set NVFP4EFFMA_ROOT")
VERSION = re.search(r'#define NVFP4EFFMA_VERSION "([^"]+)"', open(HEADER).read()).group(1)
if os.environ.get("NVFP4EFFMA_LOCAL_VERSION"):  # e.g. cu126torch2.7 for release wheels (dev/release.sh)
    VERSION += "+" + os.environ["NVFP4EFFMA_LOCAL_VERSION"]
SUPPORTED = [50, 52, 53, 60, 61, 62, 70, 72, 75, 80, 86, 87, 89, 90]
NATIVE_FP4 = [100, 101, 103, 110, 120, 121]  # accepted only with EXPERIMENTAL_NATIVE_SM120=1
# the license files live at the repository root; wheels must carry them (setuptools only takes
# license files from the package directory)
LICENSE_FILES = ["LICENSE", "LICENSE-EXCEPTION", "NOTICE"]
for f in LICENSE_FILES:
    src = os.path.join(ROOT, f)
    if os.path.isfile(src):
        with open(src) as i, open(os.path.join(HERE, f), "w") as o: o.write(i.read())
# the C header and the device-side codecs go into the package (nvfp4effma.get_include()) for extensions that
# build on it; src/ next to include/ keeps nvfp4effma.cuh's #include "../include/nvfp4effma.h" valid
HEADERS = {"include": ["nvfp4effma.h"], "src": ["nvfp4effma.cuh", "nvfp4effma_tuned.h"]}
for d, names in HEADERS.items():
    os.makedirs(os.path.join(HERE, "nvfp4effma", d), exist_ok=True)
    for f in names:
        with open(os.path.join(ROOT, d, f)) as i, open(os.path.join(HERE, "nvfp4effma", d, f), "w") as o: o.write(i.read())


def experimental_sm120_ptx():
    return os.environ.get("EXPERIMENTAL_SM120_PTX") == "1"


def experimental_native_sm120():
    return os.environ.get("EXPERIMENTAL_NATIVE_SM120") == "1"


def toolkit_codes():
    """The sm_XY targets this nvcc can generate (nvcc --list-gpu-code), as integers."""
    if CUDA_HOME is None:
        sys.exit("NVFP4EffMA: CUDA toolkit not found; set CUDA_HOME")
    out = subprocess.check_output([os.path.join(CUDA_HOME, "bin", "nvcc"), "--list-gpu-code"], text=True)
    return {int(m) for m in re.findall(r"sm_(\d+)", out)}


def target_archs():
    if experimental_sm120_ptx() and experimental_native_sm120():
        sys.exit("NVFP4EffMA: EXPERIMENTAL_SM120_PTX=1 and EXPERIMENTAL_NATIVE_SM120=1 are alternatives: set one")
    supported = list(SUPPORTED)
    if experimental_native_sm120():
        codes = toolkit_codes()
        supported += [a for a in NATIVE_FP4 if a in codes]
        print(f"NVFP4EffMA: EXPERIMENTAL_NATIVE_SM120=1: native SASS also for sm_{', sm_'.join(str(a) for a in NATIVE_FP4 if a in codes)} "
              "(legacy mma.sync / CUDA-core paths; not native FP4 block-scaled MMA)", file=sys.stderr)
    if experimental_sm120_ptx():
        print("NVFP4EffMA: EXPERIMENTAL_SM120_PTX=1: building sm_89 SASS + compute_89 PTX; "
              "overriding NVFP4EFFMA_ARCHS / TORCH_CUDA_ARCH_LIST / visible GPUs. "
              "Forward JIT on sm_120 is experimental, not native FP4.", file=sys.stderr)
        return [89]
    env = os.environ.get("NVFP4EFFMA_ARCHS") or os.environ.get("TORCH_CUDA_ARCH_LIST")
    if env:
        archs = set()
        for tok in re.split(r"[;,\s]+", env.strip()):
            m = re.fullmatch(r"(\d+)\.?(\d)?(\+PTX)?", tok)
            if not m:
                sys.exit(f"cannot parse architecture '{tok}' (expected e.g. 61 or 6.1)")
            if m.group(3):
                print(f"NVFP4EffMA: '{tok}': +PTX is ignored by the default SASS-only build; "
                      "use EXPERIMENTAL_SM120_PTX=1 to embed compute_89 PTX in the static library",
                      file=sys.stderr)
            archs.add(int(m.group(1) + (m.group(2) or "")))
        source = "NVFP4EFFMA_ARCHS / TORCH_CUDA_ARCH_LIST"
    elif torch.cuda.is_available() and torch.cuda.device_count():
        archs = {10 * a + b for a, b in (torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count()))}
        source = "visible GPUs"
    else:
        archs, source = set(supported), "default (no GPU visible)"
    dropped = sorted(a for a in archs if a not in supported)
    archs = sorted(a for a in archs if a in supported)
    if dropped:
        print(f"NVFP4EffMA: skipping sm_{', sm_'.join(map(str, dropped))} (native FP4 or unsupported)", file=sys.stderr)
    if not archs:
        sys.exit(f"NVFP4EffMA: no supported architecture to build for ({source}: {sorted(dropped)}); "
                 "it targets sm_50..sm_90 -- GPUs with native FP4 should use cuBLASLt / TE")
    print(f"NVFP4EffMA: building for sm_{', sm_'.join(map(str, archs))} ({source})", file=sys.stderr)
    return archs


class Build(BuildExtension):
    def run(self):
        if CUDA_HOME is None:
            sys.exit("NVFP4EffMA: CUDA toolkit not found; set CUDA_HOME")
        # NVFP4EFFMA_OBJDIR: an object directory that already holds the library for these architectures
        # (dev/release.sh builds it once for all wheels); make then only checks that it is up to date
        objdir = os.path.abspath(os.environ.get("NVFP4EFFMA_OBJDIR") or os.path.join(self.build_temp, "libnvfp4effma"))
        # the library is built first with the repository Makefile; NVFP4EFFMA_CCBIN: host compiler for nvcc, MAX_JOBS: make JOBS
        cmd = ["make", "-C", ROOT, f"OBJDIR={objdir}", f"ARCHS={' '.join(map(str, target_archs()))}",
               f"CUDA_HOME={CUDA_HOME}", f"EXPERIMENTAL_SM120_PTX={int(experimental_sm120_ptx())}",
               f"EXPERIMENTAL_NATIVE_SM120={int(experimental_native_sm120())}",
               f"{objdir}/libnvfp4effma.a"]
        if os.environ.get("NVFP4EFFMA_CCBIN"):
            cmd.append(f"CCBIN={os.environ['NVFP4EFFMA_CCBIN']}")
        if os.environ.get("NVFP4EFFMA_FLAGS"):
            cmd.append(f"FLAGS={os.environ['NVFP4EFFMA_FLAGS']}")
        if os.environ.get("MAX_JOBS"):
            cmd.append(f"JOBS={os.environ['MAX_JOBS']}")
        print(" ".join(cmd), file=sys.stderr)
        subprocess.check_call(cmd)
        for ext in self.extensions:
            archive = os.path.join(objdir, "libnvfp4effma.a")
            ext.extra_objects.append(archive)
            # build_ext must relink an existing extension after make changes the
            # archive (e.g. switching an NVFP4EFFMA_OBJDIR from SASS-only to PTX).
            ext.depends = list(ext.depends or []) + [archive]
        super().run()


setup(
    name="nvfp4effma",
    version=VERSION,
    description="NVFP4 linear layers, GEMM / GEMV and quantization for NVIDIA GPUs without native FP4 (sm_50..sm_90)",
    long_description=open(os.path.join(HERE, "README.md")).read(),
    long_description_content_type="text/markdown",
    packages=find_packages(include=["nvfp4effma", "nvfp4effma.*"]),
    package_data={"nvfp4effma": [f"{d}/{f}" for d, names in HEADERS.items() for f in names]},
    ext_modules=[CUDAExtension("nvfp4effma._C", ["csrc/nvfp4effma_torch.cpp"], include_dirs=[os.path.join(ROOT, "include")],
                               define_macros=[("NVFP4EFFMA_NATIVE_SM120", "1")] if experimental_native_sm120() else [],
                               extra_compile_args={"cxx": ["-O2"]})],
    cmdclass={"build_ext": Build},
    python_requires=">=3.9",
    license_files=LICENSE_FILES,
    url="https://github.com/srose69/nvfp4effma",
    install_requires=["torch>=2.1"],
    zip_safe=False,
)
