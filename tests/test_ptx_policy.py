#!/usr/bin/env python3
"""CPU-only build-policy / host-dispatch tests; no torch, toolkit or GPU needed.

CUDA calls and the compiler in the make incremental-build test are explicit
mocks. These tests do NOT validate CUDA compilation, JIT, numerics or speed.
If the system temporary directory is mounted noexec, set TMPDIR to an
executable writable directory before running the tests.
"""
import ast
import contextlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
ENV_KEYS = ("EXPERIMENTAL_SM120_PTX", "NVFP4EFFMA_ARCHS", "TORCH_CUDA_ARCH_LIST",
            "NVFP4EFFMA_CCBIN", "NVFP4EFFMA_FLAGS", "MAX_JOBS", "NVFP4EFFMA_OBJDIR", "MAKEFLAGS", "MFLAGS")


def source_function(source, signature):
    start = source.index(signature)
    opening = source.index("{", start)
    depth = 1
    end = opening + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end]


class PolicyTests(unittest.TestCase):
    def setUp(self):
        env = {k: v for k, v in os.environ.items() if k not in ENV_KEYS}
        self.env = mock.patch.dict(os.environ, env, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.cuda = types.SimpleNamespace(is_available=lambda: False, device_count=lambda: 0)
        self.calls = []
        parent = type("BuildExtension", (), {"run": lambda obj: None})
        self.ns = dict(os=os, re=__import__("re"), sys=sys, torch=types.SimpleNamespace(cuda=self.cuda),
                       BuildExtension=parent, ROOT=str(ROOT), CUDA_HOME="/mock/cuda",
                       subprocess=types.SimpleNamespace(check_call=lambda cmd: self.calls.append(cmd)))
        tree = ast.parse((ROOT / "binds/python/setup.py").read_text())
        # Execute only reviewed definitions; not setup(), imports or file-copy side effects.
        nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) or
                 isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SUPPORTED" for t in n.targets)]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "setup.py definitions", "exec"), self.ns)

    def select(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            result = self.ns["target_archs"]()
        return result, stderr.getvalue()

    def test_default_sass_targets_unchanged(self):
        self.assertEqual(self.select()[0], [50, 52, 53, 60, 61, 62, 70, 72, 75, 80, 86, 87, 89, 90])

    def test_default_filters_native_fp4(self):
        os.environ["TORCH_CUDA_ARCH_LIST"] = "8.9;12.0"
        targets, log = self.select()
        self.assertEqual(targets, [89])
        self.assertIn("skipping sm_120", log)

    def test_default_native_only_rejected(self):
        os.environ["NVFP4EFFMA_ARCHS"] = "120"
        with self.assertRaises(SystemExit):
            self.select()

    def test_visible_sm120_opt_in(self):
        self.cuda.is_available = lambda: True
        self.cuda.device_count = lambda: 1
        self.cuda.get_device_capability = lambda i: (12, 0)
        with self.assertRaises(SystemExit):
            self.select()
        os.environ["EXPERIMENTAL_SM120_PTX"] = "1"
        self.assertEqual(self.select()[0], [89])

    def test_opt_in_overrides_both_arch_environments(self):
        os.environ.update(EXPERIMENTAL_SM120_PTX="1", NVFP4EFFMA_ARCHS="120", TORCH_CUDA_ARCH_LIST="12.0")
        targets, log = self.select()
        self.assertEqual(targets, [89])
        self.assertIn("sm_89 SASS + compute_89 PTX", log)

    def test_opt_in_is_exactly_one(self):
        for value in ("0", "true", "yes", "1x", ""):
            os.environ.update(EXPERIMENTAL_SM120_PTX=value, NVFP4EFFMA_ARCHS="61")
            self.assertEqual(self.select()[0], [61])

    def test_ptx_suffix_not_silently_promised(self):
        os.environ["TORCH_CUDA_ARCH_LIST"] = "8.9+PTX"
        targets, log = self.select()
        self.assertEqual(targets, [89])
        self.assertIn("+PTX is ignored", log)
        self.assertIn("static library", log)

    def test_invalid_arch_rejected(self):
        os.environ["NVFP4EFFMA_ARCHS"] = "garbage"
        with self.assertRaises(SystemExit):
            self.select()

    def test_python_build_forwards_policy_and_relink_dependency(self):
        with tempfile.TemporaryDirectory() as temp:
            for mode in ("0", "1"):
                os.environ.update(EXPERIMENTAL_SM120_PTX=mode, NVFP4EFFMA_ARCHS="89",
                                  NVFP4EFFMA_OBJDIR=temp, NVFP4EFFMA_FLAGS="-Ofc=max -O0 -std=c++14")
                ext = types.SimpleNamespace(extra_objects=[], depends=None)
                build = self.ns["Build"]()
                build.build_temp, build.extensions = temp, [ext]
                with contextlib.redirect_stderr(io.StringIO()):
                    build.run()
                cmd = self.calls[-1]
                self.assertIn("EXPERIMENTAL_SM120_PTX=" + mode, cmd)
                self.assertIn("ARCHS=89", cmd)
                self.assertIn("FLAGS=-Ofc=max -O0 -std=c++14", cmd)
                archive = str(Path(temp) / "libnvfp4effma.a")
                self.assertEqual(ext.extra_objects, [archive])
                self.assertEqual(ext.depends, [archive])

    def make(self, *args):
        result = subprocess.run(["make", "--no-print-directory", "JOBS=1", *args], cwd=ROOT,
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def test_make_default_remains_sass_only(self):
        output = self.make("-n", "lib")
        lines = [line for line in output.splitlines() if " -c -o " in line]
        self.assertTrue(lines)
        for line in lines:
            self.assertIn("arch=compute_89,code=sm_89", line)
            self.assertNotIn("code=compute_", line)
            self.assertNotIn("NVFP4EFFMA_EXPERIMENTAL", line)

    def test_make_opt_in_library_install_tests_and_bench(self):
        for target in ("lib", "test-bin", "bench-bin", "install"):
            output = self.make("-n", target, "EXPERIMENTAL_SM120_PTX=1", "ARCHS=native", "TEST_ARCH=120")
            lines = [line for line in output.splitlines() if "/bin/nvcc " in line]
            self.assertTrue(lines, target)
            for line in lines:
                self.assertIn("arch=compute_89,code=sm_89", line)
                self.assertIn("arch=compute_89,code=compute_89", line)
                self.assertIn("-DNVFP4EFFMA_EXPERIMENTAL_SM120_PTX=1", line)
                self.assertNotIn("compute_120", line)
                self.assertNotIn("sm_120", line)

    def test_make_custom_flags_cannot_drop_runtime_gate(self):
        output = self.make("-n", "lib", "EXPERIMENTAL_SM120_PTX=1", "FLAGS=-O0")
        self.assertIn("-O0 -DNVFP4EFFMA_EXPERIMENTAL_SM120_PTX=1", output)

    def test_make_reused_objdir_rebuilds_with_mock_nvcc(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            compiler = temp / "mock-nvcc"
            compiler.write_text("#!" + sys.executable + "\nimport pathlib,sys\n"
                                "p=pathlib.Path(__file__).with_name('calls')\n"
                                "with p.open('a') as f: f.write(' '.join(sys.argv[1:])+'\\n')\n"
                                "pathlib.Path(sys.argv[sys.argv.index('-o')+1]).write_text('mock object')\n")
            compiler.chmod(0o755)
            obj = temp / "obj"
            for mode, expected in (("0", 1), ("0", 1), ("1", 2), ("1", 2), ("0", 3)):
                self.make("OBJDIR=" + str(obj), "NVCC=" + str(compiler), "OBJS=nvfp4effma",
                          "ARCHS=89", "EXPERIMENTAL_SM120_PTX=" + mode, str(obj / "libnvfp4effma.a"))
                self.assertEqual(len((temp / "calls").read_text().splitlines()), expected)

    def test_dp4a_dispatch_uses_source_compute_target(self):
        source = (ROOT / "src/gemm_nvfp4effma.cu").read_text()
        self.assertNotIn(".sass >= 61", source)
        self.assertEqual(source.count(".ptx >= 61"), 4)

    @unittest.skipUnless(shutil.which("g++"), "requires g++ for mocked host-dispatch tests")
    def test_real_host_functions_with_mock_cuda(self):
        core = (ROOT / "src/nvfp4effma.cu").read_text()
        cpp = (ROOT / "binds/python/csrc/nvfp4effma_torch.cpp").read_text()
        device = source_function(core, "const DeviceInfo &device_info()")
        check = source_function(core, "nvfp4a_status check_device()")
        gpu = source_function(cpp, "void check_gpu(")
        harness = r"""
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <cstdio>
using nvfp4a_status = int;
using cudaError_t = int;
constexpr int NVFP4A_OK=0, NVFP4A_NOT_SUPPORTED=2, cudaSuccess=0;
enum { cudaDevAttrComputeCapabilityMajor, cudaDevAttrComputeCapabilityMinor, cudaDevAttrMultiProcessorCount };
struct cudaFuncAttributes { int binaryVersion, ptxVersion; };
static int cc=120, sass=120, ptx=89, dev=0, loads=1, device_error=0;
int cudaGetDevice(int *d) { *d=dev; return device_error; }
int cudaDeviceGetAttribute(int *v, int attr, int) { *v=attr==0 ? cc/10 : attr==1 ? cc%10 : 128; return 0; }
int cudaGetLastError() { return 0; }
int probe_kernel;
int cudaFuncGetAttributes(cudaFuncAttributes *a, int) { a->binaryVersion=sass; a->ptxVersion=ptx; return loads ? 0 : 1; }
namespace nvfp4a {
int fail(int s, const char *, ...) { return s; }
int cuda_status(int e, const char *) { return e; }
namespace kern {
struct ArchTable { int cc; };
const ArchTable kTables[]={{0},{61},{120}}; // sentinel tuned table must NOT be used by compute_89 JIT
int table_index(int x) { return x==61 ? 1 : x==120 ? 2 : 0; }
struct DeviceInfo { int cc,sass,ptx,sms; bool supported,tc; const ArchTable *table; };
DEVICE_FUNCTION
}
CHECK_FUNCTION
}
struct cudaDeviceProp { int major,minor; const char *name; };
namespace at {
struct Device { int index() const { return 0; } };
namespace cuda {
cudaDeviceProp *getDeviceProperties(int) { static cudaDeviceProp p; p={cc/10,cc%10,"mock GPU"}; return &p; }
}
}
#define TORCH_CHECK_NOT_IMPLEMENTED(ok, ...) do { if (!(ok)) throw std::runtime_error("unsupported"); } while (0)
GPU_FUNCTION
bool gpu_ok() { try { check_gpu(at::Device{}); return true; } catch (...) { return false; } }
int main() {
  using namespace nvfp4a;
  unsetenv("EXPERIMENTAL_SM120_PTX"); unsetenv("NVFP4A_DP4A");
  const auto &jit=kern::device_info();
  assert(jit.supported && jit.tc && jit.ptx==89 && jit.sass==120 && jit.table->cc==0);
  assert(!gpu_ok());
  for (const char *value : {"0","true","1x","1"}) {
    setenv("EXPERIMENTAL_SM120_PTX",value,1);
    assert(gpu_ok()==(strcmp(value,"1")==0));
#ifdef NVFP4EFFMA_EXPERIMENTAL_SM120_PTX
    assert((check_device()==NVFP4A_OK)==(strcmp(value,"1")==0));
#else
    assert(check_device()==NVFP4A_OK); // native/default C API policy unchanged
#endif
  }
  unsetenv("EXPERIMENTAL_SM120_PTX");
#ifdef NVFP4EFFMA_EXPERIMENTAL_SM120_PTX
  assert(check_device()==NVFP4A_NOT_SUPPORTED); // cached probe does not cache opt-in
#endif
  ++dev; cc=sass=ptx=61;
  assert(kern::device_info().table->cc==61 && check_device()==NVFP4A_OK && gpu_ok());
  ++dev; cc=sass=120; ptx=120;
  assert(kern::device_info().table->cc==120); // true native build may use its own table
  ++dev; cc=sass=80; ptx=75;
  assert(kern::device_info().table->cc==0 && kern::device_info().tc);
  ++dev; cc=sass=61; ptx=60;
  assert(kern::device_info().ptx<61 && kern::device_info().table->cc==0);
  ++dev; cc=sass=ptx=90;
  assert(!kern::device_info().tc);
  ++dev; cc=sass=120; ptx=89; setenv("NVFP4A_DP4A","1",1);
  assert(!kern::device_info().tc); unsetenv("NVFP4A_DP4A");
  ++dev; cc=sass=ptx=89; loads=0;
  assert(!kern::device_info().supported && check_device()==NVFP4A_NOT_SUPPORTED);
  ++dev; cc=sass=ptx=49; loads=1;
  assert(!kern::device_info().supported && !gpu_ok());
  device_error=7; assert(check_device()==7);
  puts("mock CUDA: host runtime guard and source-target dispatch PASS");
}
"""
        harness = "#include <initializer_list>\n" + harness.replace("DEVICE_FUNCTION", device).replace("CHECK_FUNCTION", check).replace("GPU_FUNCTION", gpu)
        with tempfile.TemporaryDirectory() as temp:
            src, exe = Path(temp) / "host.cpp", Path(temp) / "host"
            src.write_text(harness)
            for flags in ([], ["-DNVFP4EFFMA_EXPERIMENTAL_SM120_PTX=1"]):
                subprocess.run(["g++", "-std=c++14", "-Wall", "-Wextra", "-Werror", *flags, str(src), "-o", str(exe)], check=True)
                subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
