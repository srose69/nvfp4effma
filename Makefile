# SPDX-License-Identifier: AGPL-3.0-only WITH AdditionRef-Linking-Attribution-Exception
# Copyright (C) 2026 srose69. NVFP4EffMA; see NOTICE, LICENSE and LICENSE-EXCEPTION (additional terms).
# NVFP4EffMA: NVFP4 GEMM / GEMV / quantization for GPUs without native FP4 (sm_50 ... sm_90).
# Targets (described beside each): lib, tune, test, test-sm60, test-sm75, bench, install; Python bindings: binds/python.
# JOBS = min(cores, half of MemAvailable / JOB_MB); override with `make JOBS=n` (a plain -j is overridden).
CUDA_HOME ?= /usr/local/cuda
NVCC  ?= $(CUDA_HOME)/bin/nvcc
# host compiler for nvcc; g++-12 if present (CUDA 12.0-12.3 do not accept GCC 13), else nvcc's default
CCBIN ?= $(shell command -v g++-12 2>/dev/null)
GPU   ?= 0
RUN    = CUDA_VISIBLE_DEVICES=$(GPU)
DETECTED := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i $(GPU) 2>/dev/null | head -1 | tr -d '.')
TEST_ARCH ?= $(if $(DETECTED),$(DETECTED),61)
VERSION := $(shell sed -n 's/^\#define NVFP4EFFMA_VERSION "\(.*\)"/\1/p' include/nvfp4effma.h)
ALL_ARCHS = 50 52 53 60 61 62 70 72 75 80 86 87 89 90
ARCHS ?= $(ALL_ARCHS)
ifeq ($(ARCHS),native)
  override ARCHS := $(TEST_ARCH)
endif
FLAGS  = $(if $(CCBIN),-ccbin $(CCBIN)) -O3 -Xptxas -O3 -std=c++14 -Xcompiler -ffp-contract=off,-fPIC
GENCODE = $(foreach a,$(ARCHS),-gencode arch=compute_$(a),code=sm_$(a))
# Explicit opt-in: compile the Ada code paths and retain compute_89 PTX in EVERY
# object in the archive, not just in the final test executable / Python extension.
# Pin both arch selections even if ARCHS=native / TEST_ARCH=120 was supplied.
EXPERIMENTAL_SM120_PTX ?= 0
ifeq ($(EXPERIMENTAL_SM120_PTX),1)
  override ARCHS := 89
  override TEST_ARCH := 89
  override GENCODE := -gencode arch=compute_89,code=sm_89 -gencode arch=compute_89,code=compute_89
  override FLAGS += -DNVFP4EFFMA_EXPERIMENTAL_SM120_PTX=1
  NATIVE_GENCODE = $(GENCODE)
else
  NATIVE_GENCODE = -arch=sm_$(TEST_ARCH)
endif
# Explicit opt-in: native SASS for native-FP4 GPUs (sm_100+), listed in ARCHS next to the older ones.
# Each requested sm_100+ target must be one this nvcc can generate; the kernels keep the legacy
# mma.sync / CUDA-core paths there (nvfp4effma.cuh). The define enables the run-time guards' native case.
EXPERIMENTAL_NATIVE_SM120 ?= 0
ifeq ($(EXPERIMENTAL_NATIVE_SM120),1)
  ifeq ($(EXPERIMENTAL_SM120_PTX),1)
    $(error EXPERIMENTAL_NATIVE_SM120=1 and EXPERIMENTAL_SM120_PTX=1 are alternatives: set one)
  endif
  NATIVE_FP4_CODES := $(shell $(NVCC) --list-gpu-code 2>/dev/null)
  ifeq ($(origin ARCHS),file)  # ARCHS not given: the default list plus the native-FP4 targets this nvcc has
    override ARCHS := $(ARCHS) $(filter $(patsubst sm_%,%,$(NATIVE_FP4_CODES)),100 101 103 110 120 121)
  endif
  NATIVE_FP4_WANTED := $(filter 100 101 103 110 120 121,$(ARCHS) $(TEST_ARCH))
  NATIVE_FP4_MISSING := $(filter-out $(patsubst sm_%,%,$(NATIVE_FP4_CODES)),$(NATIVE_FP4_WANTED))
  ifneq ($(NATIVE_FP4_MISSING),)
    $(error nvcc $(NVCC) cannot generate sm_$(NATIVE_FP4_MISSING) (nvcc --list-gpu-code))
  endif
  override FLAGS += -DNVFP4EFFMA_NATIVE_SM120=1
endif

# one nvcc process is budgeted JOB_MB of RAM; at most half of MemAvailable is used
JOB_MB ?= 512
NPROC  := $(shell nproc 2>/dev/null || echo 4)
MEM_MB := $(shell awk '/^MemAvailable:/ {print int($$2 / 1024)}' /proc/meminfo 2>/dev/null)
JOBS   ?= $(shell n=$$(( $(or $(MEM_MB),4096) / 2 / $(JOB_MB) )); [ $$n -gt $(NPROC) ] && n=$(NPROC); [ $$n -lt 1 ] && n=1; echo $$n)
MAKEFLAGS += -j$(JOBS)

CORE_H = include/nvfp4effma.h src/nvfp4effma.cuh src/nvfp4effma_tuned.h
GEMM_H = $(CORE_H) src/gemm_nvfp4effma.cuh
TC_H = $(GEMM_H) src/tensors/gemm_tc.cuh src/tensors/gemv_tc.cuh src/tensors/image.cuh src/tensors/mma.cuh
GEMV_H = $(CORE_H) src/gemv_nvfp4effma.cuh
QUANT_H = $(CORE_H) src/quant_nvfp4effma.cuh

# kernel configurations the library instantiates: defaults + those used by tuned entries
TUNED_IDS = $(shell sed -n 's/^\#define NVFP4A_$(1)_USED(X)//p' src/nvfp4effma_tuned.h | grep -o '[0-9]\+')
GEMM_IDS  = 0 1 $(call TUNED_IDS,GEMM)
GEMV_IDS  = 0 $(call TUNED_IDS,GEMV)
# one object per kernel instance; F = block scale format (nvfp4effma.cuh: kF_*): 16 for NVFP4 B, 4 otherwise;
# dtype codes: NVFP4 0, BF16 1, FP16 2, FP32 3, INT8 4. GEMV: config x dtype x F; FFMA GEMM: config x B dtype x F (+ NVFP4 / INT8 B
# below sm_61: 0_0, 0_4); DP4A GEMM: B dtype x F; quantization: dtype x row/col x tile rows
F_ALL = $(shell seq 0 15)
F_A   = 0 1 2 3
EX_ALL = 1 2 3 4 5
INST = $(foreach i,$(GEMV_IDS),$(foreach t,1 4,$(foreach x,$(EX_ALL),inst_gemvx_$(i)_$(t)_$(x)))) \
       $(foreach x,$(EX_ALL),$(foreach i,$(GEMM_IDS),inst_gemmx_$(i)_1_$(x)) inst_gemmx_0_4_$(x) inst_dp4ax_$(x)) \
       $(foreach x,$(EX_ALL),inst_gtcx_4_$(x) inst_gtcx_1_$(x) inst_tcx_4_$(x) inst_tcx_1_$(x)) \
       $(foreach i,$(GEMV_IDS),$(foreach f,$(F_ALL),inst_gemv_$(i)_0_$(f)) $(foreach t,1 2 3 4,$(foreach f,$(F_A),inst_gemv_$(i)_$(t)_$(f)))) \
       $(foreach i,$(GEMM_IDS),$(foreach t,1 2 3,$(foreach f,$(F_A),inst_gemm_$(i)_$(t)_$(f)))) \
       $(foreach f,$(F_ALL),inst_gemm_0_0_$(f) inst_dp4a_0_$(f)) $(foreach f,$(F_A),inst_gemm_0_4_$(f) inst_dp4a_4_$(f)) \
       $(foreach f,0 2 8 10,inst_tc_0_$(f)) $(foreach f,0 2,inst_tc_4_$(f) inst_tc_1_$(f)) \
       $(foreach f,0 2 4 6 8 10 12 14 16 18 24 26,inst_gtc_0_$(f)) $(foreach f,0 2,inst_gtc_4_$(f) inst_gtc_1_$(f)) \
       $(foreach t,1 2 3,$(foreach c,0 1,inst_quant_$(t)_$(c)_1 inst_quant_$(t)_$(c)_16))
OBJS = nvfp4effma gemm_nvfp4effma gemv_nvfp4effma tc_image $(INST)
# architectures of one object compile in parallel (nvcc --threads) when there are more slots than objects
NVCC_THREADS := $(shell t=$$(( $(JOBS) / $(words $(OBJS)) )); [ $$t -lt 1 ] && t=1; a=$(words $(ARCHS)); [ $$t -gt $$a ] && t=$$a; echo $$t)
word_ = $(word $(1),$(subst _, ,$(2)))

all: lib test-bin bench-bin

# ---- library: all pre-FP4 architectures (out/obj) and the local one (out/native) ---------------
define LIBRARY  # $(1) = object dir, $(2) = arch flags
# Invalidate reused object directories when flags / PTX policy change.  A
# phony prerequisite checks the content, but leaves the stamp mtime unchanged
# on an identical build, so unchanged objects are not recompiled.
$(1)/.build-config: FORCE | $(1)
	@printf '%s\n' '$(NVCC) $(FLAGS) $(2)' > $$@.tmp
	@cmp -s $$@.tmp $$@ || mv -f $$@.tmp $$@
	@rm -f $$@.tmp
$(foreach o,$(OBJS),$(1)/$(o).o): $(1)/.build-config
$(1)/nvfp4effma.o: src/nvfp4effma.cu $(QUANT_H) | $(1)
	$(NVCC) $(FLAGS) $(2) -c -o $$@ $$<
$(1)/gemm_nvfp4effma.o: src/gemm_nvfp4effma.cu $(TC_H) src/gemv_nvfp4effma.cuh include/nvfp4effma_items.h | $(1)
	$(NVCC) $(FLAGS) $(2) -c -o $$@ $$<
$(1)/gemv_nvfp4effma.o: src/gemv_nvfp4effma.cu $(GEMV_H) | $(1)
	$(NVCC) $(FLAGS) $(2) -c -o $$@ $$<
$(1)/inst_gemmx_%.o: src/gemm_nvfp4effma_inst.cu $(GEMM_H) | $(1)
	$(NVCC) $(FLAGS) $(2) -DNVFP4A_ID=$$(call word_,1,$$*) -DNVFP4A_TB=$$(call word_,2,$$*) -DNVFP4A_EX=$$(call word_,3,$$*) -c -o $$@ $$<
$(1)/inst_dp4ax_%.o: src/gemm_dp4a_inst.cu $(GEMM_H) | $(1)
	$(NVCC) $(FLAGS) $(2) -DNVFP4A_EX=$$* -c -o $$@ $$<
$(1)/inst_gemm_%.o: src/gemm_nvfp4effma_inst.cu $(GEMM_H) | $(1)
	$(NVCC) $(FLAGS) $(2) -DNVFP4A_ID=$$(call word_,1,$$*) -DNVFP4A_TB=$$(call word_,2,$$*) -DNVFP4A_F=$$(call word_,3,$$*) -c -o $$@ $$<
$(1)/inst_dp4a_%.o: src/gemm_dp4a_inst.cu $(GEMM_H) | $(1)
	$(NVCC) $(FLAGS) $(2) -DNVFP4A_TB=$$(call word_,1,$$*) -DNVFP4A_F=$$(call word_,2,$$*) -c -o $$@ $$<
$(1)/tc_image.o: src/tensors/image.cu $(TC_H) | $(1)
	$(NVCC) $(FLAGS) $(2) -c -o $$@ $$<
$(1)/inst_tcx_%.o: src/tensors/gemm_tc_inst.cu $(TC_H) | $(1)
	$(NVCC) $(FLAGS) $(2) -DNVFP4A_TB=$$(call word_,1,$$*) -DNVFP4A_EX=$$(call word_,2,$$*) -c -o $$@ $$<
$(1)/inst_tc_%.o: src/tensors/gemm_tc_inst.cu $(TC_H) | $(1)
	$(NVCC) $(FLAGS) $(2) -DNVFP4A_TB=$$(call word_,1,$$*) -DNVFP4A_F=$$(call word_,2,$$*) -c -o $$@ $$<
$(1)/inst_gtcx_%.o: src/tensors/gemv_tc_inst.cu $(TC_H) | $(1)
	$(NVCC) $(FLAGS) $(2) -DNVFP4A_TB=$$(call word_,1,$$*) -DNVFP4A_EX=$$(call word_,2,$$*) -c -o $$@ $$<
$(1)/inst_gtc_%.o: src/tensors/gemv_tc_inst.cu $(TC_H) | $(1)
	$(NVCC) $(FLAGS) $(2) -DNVFP4A_TB=$$(call word_,1,$$*) -DNVFP4A_F=$$(call word_,2,$$*) -c -o $$@ $$<
$(1)/inst_quant_%.o: src/quant_nvfp4effma_inst.cu $(QUANT_H) | $(1)
	$(NVCC) $(FLAGS) $(2) -DNVFP4A_QT=$$(call word_,1,$$*) -DNVFP4A_QCOL=$$(call word_,2,$$*) -DNVFP4A_QTILE=$$(call word_,3,$$*) -c -o $$@ $$<
$(1)/inst_gemvx_%.o: src/gemv_nvfp4effma_inst.cu $(GEMV_H) | $(1)
	$(NVCC) $(FLAGS) $(2) -DNVFP4A_ID=$$(call word_,1,$$*) -DNVFP4A_TX=$$(call word_,2,$$*) -DNVFP4A_F=0 -DNVFP4A_EX=$$(call word_,3,$$*) -c -o $$@ $$<
$(1)/inst_gemv_%.o: src/gemv_nvfp4effma_inst.cu $(GEMV_H) | $(1)
	$(NVCC) $(FLAGS) $(2) -DNVFP4A_ID=$$(call word_,1,$$*) -DNVFP4A_TX=$$(call word_,2,$$*) -DNVFP4A_F=$$(call word_,3,$$*) -c -o $$@ $$<
$(1)/libnvfp4effma.a: $(foreach o,$(OBJS),$(1)/$(o).o)
	rm -f $$@ && ar rcs $$@ $$^
$(1):
	mkdir -p $$@
endef
# multi-architecture objects (binds/python builds its own copy for the architectures it targets)
OBJDIR ?= out/obj
ifneq ($(OBJDIR),out/native)
$(eval $(call LIBRARY,$(OBJDIR),$(GENCODE) --threads $(NVCC_THREADS)))
endif
$(eval $(call LIBRARY,out/native,$(NATIVE_GENCODE)))
$(eval $(call LIBRARY,out/sm60,-arch=sm_60))
$(eval $(call LIBRARY,out/sm75,-arch=compute_75 -code=compute_75))
out/libnvfp4effma.a: $(OBJDIR)/libnvfp4effma.a
	cp $< $@
# Default: SASS only, no PTX. EXPERIMENTAL_SM120_PTX=1: sm_89 SASS + compute_89 PTX.
# ARCHS=native builds only the local one
lib: out/libnvfp4effma.a

# ---- tuning, tests, benchmarks (local architecture) -------------------------------------------
NATIVE = out/native/libnvfp4effma.a
NATIVE_FLAGS = $(FLAGS) $(NATIVE_GENCODE)
out/tune: tune/tune.cu $(GEMM_H) $(GEMV_H) out/native/.build-config | out/native
	$(NVCC) $(NATIVE_FLAGS) -o $@ $<
# tunes the kernel candidates on GPU $(GPU); winners for its compute capability go to src/nvfp4effma_tuned.h
# (other architectures keep the defaults); rebuild the library afterwards
tune: out/tune
	$(RUN) ./out/tune src/nvfp4effma_tuned.h

TESTS   = test_gemm test_gemv test_gemv_rows test_epilogue test_nvfp4effma test_images test_grouped
BENCHES = bench_gemm bench_gemv bench_quant bench_epilogue
$(addprefix out/,$(TESTS)): out/%: tests/%.cu tests/test_util.h $(NATIVE)
	$(NVCC) $(NATIVE_FLAGS) -o $@ $< $(NATIVE) -lpthread
# the work items through an NVRTC-compiled executor (the library's headers from this tree)
ITEM_TEST_H = tests/test_util.h include/nvfp4effma_items.h include/nvfp4effma_items.cuh $(TC_H) $(GEMV_H)
ITEM_TEST_FLAGS = -DNVFP4A_ROOT='"$(CURDIR)"' -DNVFP4A_CUDA_INCLUDE='"$(CUDA_HOME)/include"'
out/test_items: tests/test_items.cu $(ITEM_TEST_H) $(NATIVE)
	$(NVCC) $(NATIVE_FLAGS) $(ITEM_TEST_FLAGS) -o $@ $< $(NATIVE) -lnvrtc -lcuda -lpthread
out/test_gemv_split: tests/test_gemv_split.cu tests/test_util.h include/nvfp4effma_items.h include/nvfp4effma_items.cuh $(TC_H) $(GEMV_H) $(NATIVE)
	$(NVCC) $(NATIVE_FLAGS) $(ITEM_TEST_FLAGS) -o $@ $< $(NATIVE) -lnvrtc -lcuda -lpthread
out/sm60/test_items: tests/test_items.cu $(ITEM_TEST_H) out/sm60/libnvfp4effma.a
	$(NVCC) $(FLAGS) -arch=sm_60 $(ITEM_TEST_FLAGS) -o $@ $< out/sm60/libnvfp4effma.a -lnvrtc -lcuda -lpthread
out/sm75/test_items: tests/test_items.cu $(ITEM_TEST_H) out/sm75/libnvfp4effma.a
	$(NVCC) $(FLAGS) -arch=compute_75 -code=compute_75 $(ITEM_TEST_FLAGS) -o $@ $< out/sm75/libnvfp4effma.a -lnvrtc -lcuda -lpthread
out/test_nvfp4effma_neg: tests/test_nvfp4effma.cu tests/test_util.h $(NATIVE)
	$(NVCC) $(NATIVE_FLAGS) -DNVFP4A_NEGATIVE_CONTROLS -o $@ $< $(NATIVE)
out/sm60/test_%: tests/test_%.cu tests/test_util.h out/sm60/libnvfp4effma.a
	$(NVCC) $(FLAGS) -arch=sm_60 -o $@ $< out/sm60/libnvfp4effma.a -lpthread
out/sm75/test_%: tests/test_%.cu tests/test_util.h out/sm75/libnvfp4effma.a
	$(NVCC) $(FLAGS) -arch=compute_75 -code=compute_75 -o $@ $< out/sm75/libnvfp4effma.a -lpthread
$(addprefix out/,$(BENCHES)): out/%: bench/%.cu bench/bench_util.h include/nvfp4effma.h $(NATIVE)
	$(NVCC) $(NATIVE_FLAGS) -o $@ $< $(NATIVE) -lcublas -lnvidia-ml

test-bin: $(addprefix out/,$(TESTS)) out/test_nvfp4effma_neg out/test_items out/test_gemv_split
bench-bin: $(addprefix out/,$(BENCHES))

# bit-exact API tests, exhaustive encoder validation, negative controls (GPU $(GPU))
test: test-bin
	$(RUN) ./out/test_gemm
	$(RUN) ./out/test_gemv
	$(RUN) ./out/test_gemv_rows
	$(RUN) ./out/test_epilogue
	$(RUN) ./out/test_items
	$(RUN) ./out/test_gemv_split
	$(RUN) ./out/test_images
	$(RUN) ./out/test_grouped
	$(RUN) ./out/test_nvfp4effma
	$(RUN) ./out/test_nvfp4effma_neg
# GEMM / GEMV / epilogue / items tests against a library built for sm_60 only: on sm_61+ this runs
# the paths for GPUs without DP4A and the default tables
test-sm60: out/sm60/test_gemm out/sm60/test_gemv out/sm60/test_epilogue out/sm60/test_items out/sm60/test_grouped
	$(RUN) ./out/sm60/test_gemm
	$(RUN) ./out/sm60/test_gemv
	$(RUN) ./out/sm60/test_epilogue
	$(RUN) ./out/sm60/test_items
	$(RUN) ./out/sm60/test_grouped
# the same against compute_75 PTX only: on sm_80+ the driver JIT-compiles it and the tensor-core
# kernels run their Turing variant (no cp.async)
test-sm75: out/sm75/test_gemm out/sm75/test_gemv out/sm75/test_epilogue out/sm75/test_items out/sm75/test_grouped
	$(RUN) ./out/sm75/test_gemm
	$(RUN) ./out/sm75/test_gemv
	$(RUN) ./out/sm75/test_epilogue
	$(RUN) ./out/sm75/test_items
	$(RUN) ./out/sm75/test_grouped
# GEMM / GEMV / quantization throughput vs cuBLAS and memory bandwidth
# (bench/run_bench.sh: controlled run with board settings -> benches/<gpu>.md)
bench: bench-bin
	$(RUN) ./out/bench_gemm
	$(RUN) ./out/bench_gemv
	$(RUN) ./out/bench_quant

# ---- install (C / C++ projects: pkg-config --cflags --libs nvfp4effma) -------------------------
PREFIX ?= /usr/local
# headers, static library and pkg-config file under PREFIX
install: $(OBJDIR)/libnvfp4effma.a
	install -d "$(DESTDIR)$(PREFIX)/include" "$(DESTDIR)$(PREFIX)/lib/pkgconfig" \
	           "$(DESTDIR)$(PREFIX)/include/nvfp4effma/include" "$(DESTDIR)$(PREFIX)/include/nvfp4effma/src/tensors"
	install -m 644 include/nvfp4effma.h include/nvfp4effma_items.h "$(DESTDIR)$(PREFIX)/include/"
	install -m 644 include/nvfp4effma.h include/nvfp4effma_items.cuh "$(DESTDIR)$(PREFIX)/include/nvfp4effma/include/"
	install -m 644 $(sort $(filter src/%,$(CORE_H) $(GEMV_H) $(GEMM_H))) "$(DESTDIR)$(PREFIX)/include/nvfp4effma/src/"
	install -m 644 $(filter src/tensors/%,$(TC_H)) "$(DESTDIR)$(PREFIX)/include/nvfp4effma/src/tensors/"
	{ sed -n '1,2p' include/nvfp4effma_items.cuh; printf '#include "nvfp4effma/include/nvfp4effma_items.cuh"\n'; } \
	    > "$(DESTDIR)$(PREFIX)/include/nvfp4effma_items.cuh"
	chmod 644 "$(DESTDIR)$(PREFIX)/include/nvfp4effma_items.cuh"
	install -m 644 $(OBJDIR)/libnvfp4effma.a "$(DESTDIR)$(PREFIX)/lib/"
	printf 'prefix=%s\nincludedir=$${prefix}/include\nlibdir=$${prefix}/lib\n\nName: nvfp4effma\nDescription: NVFP4 GEMM / GEMV / quantization for GPUs without native FP4\nVersion: $(VERSION)\nCflags: -I$${includedir} -I$(CUDA_HOME)/include\nLibs: -L$${libdir} -lnvfp4effma -L$(CUDA_HOME)/lib64 -lcudart -lstdc++\n' \
	       '$(PREFIX)' > "$(DESTDIR)$(PREFIX)/lib/pkgconfig/nvfp4effma.pc"

test-install: $(NATIVE)
	$(MAKE) install OBJDIR=out/native PREFIX="$(CURDIR)/out/install-test"
	$(NVCC) $(NATIVE_FLAGS) -DNVFP4A_ROOT='"$(CURDIR)/out/install-test"' -DNVFP4A_CUDA_INCLUDE='"$(CUDA_HOME)/include"' \
	    -o out/test_items_installed tests/test_items.cu out/install-test/lib/libnvfp4effma.a -lnvrtc -lcuda -lpthread
	$(RUN) ./out/test_items_installed --coherence-only

test-ptx-policy:
	python3 tests/test_ptx_policy.py

test-native-policy:
	python3 tests/test_native_policy.py

FORCE:

clean:
	rm -rf out/obj out/native out/sm60 out/sm75 out/libnvfp4effma.a out/tune \
	       $(addprefix out/,$(TESTS) $(BENCHES)) out/test_nvfp4effma_neg out/test_items out/test_items_installed

.PHONY: FORCE test-ptx-policy test-native-policy all lib tune test-bin bench-bin test test-sm60 test-sm75 test-install bench install clean
