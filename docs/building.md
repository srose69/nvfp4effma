# Building, installing, tuning

## Requirements

- CUDA 12.0 or newer and GNU make.
- A host compiler your CUDA accepts. The Makefile uses `g++-12` when it is installed (CUDA 12.0–12.3
  reject GCC 13); otherwise nvcc's default. Override with `CCBIN=...`.
- PyTorch only for the bindings ([binds/python](../binds/python/README.md)).

## Make targets

```sh
make lib                    # out/libnvfp4effma.a for sm_50 52 53 60 61 62 70 72 75 80 86 87 89 90
make lib ARCHS=native       # only the architecture of GPU $(GPU), detected with nvidia-smi
make lib ARCHS="61 75 86"   # any subset
make test                   # bit-exact and exhaustive tests on GPU $(GPU) (default 0)
make test-sm60              # GEMM / GEMV / work-item tests against an sm_60-only build: on an sm_61+ GPU this runs
                            # the code of GPUs without DP4A and the default tables
make test-sm75              # compute_75 PTX under JIT: the Turing tensor-core layout, including work items
make bench                  # GEMM / GEMV / quantization vs cuBLAS and memory bandwidth
bench/run_bench.sh          # controlled run (board settings, cool-downs) -> benches/<gpu>.md
make tune                   # tune the kernels for GPU $(GPU) -> src/nvfp4effma_tuned.h
make install PREFIX=...     # header, static library, pkg-config file
```

Variables: `ARCHS`, `GPU`, `CUDA_HOME` (default `/usr/local/cuda`), `CCBIN`, `JOBS`, `JOB_MB`,
`OBJDIR` (where the multi-architecture objects go), `PREFIX`, `DESTDIR`.

The library ships SASS only (no PTX), so it is never JIT-compiled onto GPUs it was not built for. sm_100+
(native FP4) builds too and runs the legacy `mma.sync` and CUDA-core paths there. A
GPU missing from `ARCHS` gets a clear error at run time (`nvfp4a_last_error`).

## Experimental RTX 5090 / sm_120 PTX fallback

The default remains **SASS only**. Set **`EXPERIMENTAL_SM120_PTX=1` at build and run time**
to opt into an Ada-target fallback, not native Blackwell FP4 kernels:

```sh
export EXPERIMENTAL_SM120_PTX=1
make lib CUDA_HOME=/usr/local/cuda JOBS=1
# PyTorch must itself support the installed GPU / driver:
MAX_JOBS=1 python -m pip install ./binds/python --no-build-isolation --no-cache-dir
python tests/sm120_smoke.py
```

This switch **overrides** `ARCHS`, `TEST_ARCH`, `NVFP4EFFMA_ARCHS`,
`TORCH_CUDA_ARCH_LIST` and GPU auto-detection with sm_89 SASS **plus embedded compute_89 PTX**.
Every library object is compiled with both
`-gencode arch=compute_89,code=sm_89` and `-gencode arch=compute_89,code=compute_89`;
`ar` preserves their fatbins in `out/libnvfp4effma.a`. Setting `TORCH_CUDA_ARCH_LIST=8.9+PTX`
alone does **not** add PTX to this Makefile-built archive (the default binding parser now warns
that it ignores the suffix). The extension source is C++, so its own architecture flags
cannot retroactively add device code to a prebuilt library.

Object-directory config stamps force recompilation when the architecture / PTX flags change,
including `NVFP4EFFMA_OBJDIR` reuse; the Python extension tracks the archive as a relink dependency.
The experimental build's C API, and the Python GPU guard, require the runtime switch on sm_100+.
Only the exact string `1` enables it; unset / `0` / `true` do not. Upstream's default direct
C-API native sm_100+ build remains unchanged. An old SASS-only wheel cannot be enabled by a runtime
variable: **rebuild it**. An Ada sm_89 cubin cannot execute on sm_120; the driver must JIT the PTX.
A sufficiently recent NVIDIA driver supporting the GPU and the toolkit's PTX ISA is required.

Dispatch uses the **source compute target** (`cudaFuncAttributes.ptxVersion`) for DP4A and
tensor-core variants. A JIT result may report `binaryVersion == 120`; that is not evidence that
sm_120-only tuned kernel bodies were compiled. Tuned tables require both versions to match the
physical GPU, otherwise the existing safe default configurations are used. Work items already
carry the selected kernel's `ptxVersion`: compile their NVRTC executor for `compute_<items.arch>`
(89 here), not the physical GPU's 120. Do not use this mode to tune sm_120-specific tables.

### Check on the target machine

```sh
# Inspect the ACTUAL static library, not an unrelated extension's fatbin:
cuobjdump --list-ptx out/libnvfp4effma.a
cuobjdump --dump-ptx out/libnvfp4effma.a > out/embedded-ptx.txt
# Expect .target sm_89 in the PTX sections. PTX uses 'sm_89' in this directive;
# nvcc calls the virtual build architecture compute_89.

# Small functional test, including tensor-core weight images; requires RTX 5090:
EXPERIMENTAL_SM120_PTX=1 CUDA_FORCE_PTX_JIT=1 python tests/sm120_smoke.py

# Full CUDA API / NVRTC suites (larger GPU-memory and time requirements):
EXPERIMENTAL_SM120_PTX=1 CUDA_FORCE_PTX_JIT=1 make test JOBS=1
EXPERIMENTAL_SM120_PTX=1 CUDA_FORCE_PTX_JIT=1 pytest binds/python/tests

# GPU-free policy / mocked host-dispatch tests (not CUDA numerical tests):
make test-ptx-policy
# If /tmp is noexec, first export TMPDIR to an executable writable directory.
```

Use `JOBS=1` / `MAX_JOBS=1` on memory-constrained builders. This limits concurrency, **not**
the memory of one `nvcc` process. If a tensor-core instance still exhausts RAM, CUDA 13.0+
offers a lower-optimization fast-compile alternative (do not add `-Xptxas -O3` to it):

```sh
LOWMEM_FLAGS='-Ofc=max -O0 -std=c++14 -Xcompiler -ffp-contract=off,-fPIC'
EXPERIMENTAL_SM120_PTX=1 make lib JOBS=1 FLAGS="$LOWMEM_FLAGS"
EXPERIMENTAL_SM120_PTX=1 MAX_JOBS=1 NVFP4EFFMA_FLAGS="$LOWMEM_FLAGS" \
  python -m pip install ./binds/python --no-build-isolation --no-cache-dir
```

`NVFP4EFFMA_FLAGS` replaces the static library's Makefile `FLAGS`; the opt-in macro and PTX
architecture flags are still enforced. This can reduce performance; benchmark your actual build.
The smoke test uses small matrices; the full suites and benchmarks are not memory-bounded.
Keep this opt-in experimental until the forced-JIT numerical suites have passed on your actual
card; no performance claim is implied. Neither cuobjdump inspection nor CPU policy tests
establish sm_120 runtime correctness.

## Native sm_100+ / sm_120 build

The direct C API build for a native-FP4 GPU needs no switch (`make ARCHS=120`, or `ARCHS=native` on the card).
For the Python binding and the default architecture list, **`EXPERIMENTAL_NATIVE_SM120=1`** accepts the sm_100+
targets this nvcc can generate (`nvcc --list-gpu-code`) next to sm_50..sm_90, as SASS like every other target:

```sh
export EXPERIMENTAL_NATIVE_SM120=1
NVFP4EFFMA_ARCHS="89 120" MAX_JOBS=1 python -m pip install ./binds/python --no-build-isolation --no-cache-dir
make lib                      # no ARCHS: sm_50..sm_90 and every sm_100+ target of this nvcc
```

The kernels are the same as on sm_100+ in the C API build (`9a03420`): the legacy `mma.sync` (INT8, BF16) and CUDA-core
paths, not the block-scaled FP4 MMA; no sm_120 tuned table exists, so the default configurations run. A requested target
the toolkit cannot generate stops `make` and the wheel build; the switch and `EXPERIMENTAL_SM120_PTX=1` are alternatives.
Only the exact string `1` enables it. The binding accepts sm_100+ GPUs when it was built with the switch; a GPU the
library has no code for is still refused by `check_device`.

Checked on an RTX PRO 4500 Blackwell (sm_120, CUDA 13.0, `-O3`, `ARCHS="89 120"`): `make test` (test_gemm, test_gemv,
test_gemv_rows, test_epilogue, test_gemv_split, test_images, test_grouped, test_nvfp4effma and its negative controls)
and `pytest binds/python/tests`. `test_items` did not finish within 45 minutes there, native and PTX alike (a WSL2 /
Docker host). GPU-free policy tests: `make test-native-policy`.

## Parallel build

The build runs in parallel by default with `JOBS = min(cores, ½ · MemAvailable / JOB_MB)`
(`JOB_MB = 512`; one nvcc process peaks at about 110 MB). `make JOBS=n` overrides it; a plain `-j` on
the command line is overridden. When there are more job slots than objects, the objects also compile
their architectures in parallel (`nvcc --threads`).

Kernel instances are split into small objects, one per instance (GEMM: configuration × B dtype × block
scale format; DP4A: B dtype × format; GEMV: configuration × x dtype × format; quantization: dense dtype ×
rowwise / columnwise × tile rows — [design.md](design.md#operand-formats-one-kernel-instance-per-scale-format)),
and each architecture's SASS contains kernel bodies only for the configurations it can dispatch to
(trapping stubs elsewhere): its table and the defaults, the DP4A kernel from sm_61, the FFMA NVFP4 × NVFP4
kernel below. On a 20-thread CPU the library for all 14 architectures (about 280 objects, 228 MB of SASS)
builds in about 3 minutes, the one for the local GPU in about 25 s.

## Installing for C / C++

```sh
make install PREFIX=$HOME/.local ARCHS="61 75 86"
cc app.c $(pkg-config --cflags --libs nvfp4effma)     # PKG_CONFIG_PATH=$HOME/.local/lib/pkgconfig
```

The pkg-config file adds the CUDA include directory and `-lcudart -lstdc++`. Without installing,
include `include/nvfp4effma.h` and link `out/libnvfp4effma.a` plus the CUDA runtime. The library is
compiled with `-fPIC`, so it can be linked into shared objects (the Python extension does that).

## Tuning

`make tune` benchmarks every dense-B GEMM / GEMV candidate ([design.md](design.md#kernel-configurations)) on
GPU `$(GPU)` and writes the winners for its compute capability to `src/nvfp4effma_tuned.h`; entries
for other compute capabilities in that file are kept, so one table can be built on several machines.
A candidate replaces the default only if it is at least 2 % faster, so noise does not add kernels to
the library. Rebuild the library afterwards.

At run time the library uses the entry for the device's compute capability, or the defaults for GPUs
without one. A GPU that runs binary-compatible SASS of another minor version (say, a library built for
sm_60 on an sm_61 card) falls back to the defaults automatically, since that SASS only carries the
defaults' kernel bodies. The NVFP4 × NVFP4 path is chosen the same way, by the SASS the device runs: DP4A
from sm_61 SASS, FFMA below (this is how `make test-sm60` exercises the FFMA path on a GTX 1080). Tuned entries for GPUs other than the GTX 1080 are very welcome as pull
requests.

## Project layout

```
include/nvfp4effma.h          public C API
src/nvfp4effma.cuh            core: exact E2M1 / E4M3 decode, PRMT int8 decode, E2M1 / E4M3 / BF16
                              rounding, typed loads / stores, GEMM / GEMV epilogue, kernel tables
src/nvfp4effma.cu             nvfp4a_quantize(_ex) / nvfp4a_dequantize / swizzle / transpose (host side, the
                              amax and INT8 kernels), errors (nvfp4a_last_error), kernel table and SASS
                              version of the current device
src/quant_nvfp4effma.cuh      quantization / dequantization kernel templates (Transformer Engine's arithmetic)
src/quant_nvfp4effma_inst.cu  quantization instances (one object per dense dtype × rowwise / columnwise × tile)
src/nvfp4effma_tuned.h        tuning results (generated by `make tune`)
src/gemm_nvfp4effma.cuh       GEMM kernel templates (FFMA, DP4A) and the configuration candidates
src/gemm_nvfp4effma.cu        nvfp4a_gemm: validation, routing to GEMV, path and configuration choice
src/gemm_nvfp4effma_inst.cu   FFMA GEMM instances (one object per configuration × B dtype × scale format)
src/gemm_dp4a_inst.cu         DP4A GEMM instances (one object per B dtype × scale format)
src/gemv_nvfp4effma.cuh       GEMV kernel template and its configuration candidates
src/gemv_nvfp4effma.cu        GEMV configuration choice
src/gemv_nvfp4effma_inst.cu   GEMV instances (one object per configuration × x dtype × scale format)
binds/python/                 PyTorch bindings: pip package `nvfp4effma`
tune/tune.cu                  tuner
tests/                        C tests (see testing.md)
bench/                        bench_gemm, bench_gemv, bench_quant; run_bench.sh + report.py (benches/)
benches/                      benchmark results: table.md (one row per GPU), <gpu>.md (full runs)
docs/                         this documentation
```
