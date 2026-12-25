#!/usr/bin/env python3
"""CPU-only tests of the EXPERIMENTAL_NATIVE_SM120 build policy; no torch, GPU or real compilation.

nvcc is replaced by explicit fixtures that only answer --version / --list-gpu-code. These tests do NOT
validate CUDA compilation, numerics or speed: the GPU smoke and the suites do that on the target card.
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
ENV_KEYS = ("EXPERIMENTAL_SM120_PTX", "EXPERIMENTAL_NATIVE_SM120", "NVFP4EFFMA_ARCHS", "TORCH_CUDA_ARCH_LIST",
            "NVFP4EFFMA_CCBIN", "NVFP4EFFMA_FLAGS", "MAX_JOBS", "NVFP4EFFMA_OBJDIR", "MAKEFLAGS", "MFLAGS")
CODES = "sm_50\nsm_75\nsm_80\nsm_86\nsm_89\nsm_90\nsm_100\nsm_120\n"


def source_function(source, signature):
    start = source.index(signature)
    depth, end = 1, source.index("{", start) + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end]


class SetupPolicy(unittest.TestCase):
    def setUp(self):
        env = {k: v for k, v in os.environ.items() if k not in ENV_KEYS}
        self.env = mock.patch.dict(os.environ, env, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.codes = CODES
        self.cuda = types.SimpleNamespace(is_available=lambda: False, device_count=lambda: 0)
        self.calls = []
        parent = type("BuildExtension", (), {"run": lambda obj: None})
        sub = types.SimpleNamespace(check_call=lambda cmd: self.calls.append(cmd),
                                    check_output=lambda cmd, text=True: self.codes)
        self.ns = dict(os=os, re=__import__("re"), sys=sys, torch=types.SimpleNamespace(cuda=self.cuda),
                       BuildExtension=parent, ROOT=str(ROOT), CUDA_HOME="/mock/cuda", subprocess=sub)
        tree = ast.parse((ROOT / "binds/python/setup.py").read_text())
        keep = ("SUPPORTED", "NATIVE_FP4")
        nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) or
                 isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in keep for t in n.targets)]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "setup.py definitions", "exec"), self.ns)

    def select(self):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            return self.ns["target_archs"](), err.getvalue()

    def test_default_unchanged(self):
        self.assertEqual(self.select()[0], [50, 52, 53, 60, 61, 62, 70, 72, 75, 80, 86, 87, 89, 90])
        os.environ["NVFP4EFFMA_ARCHS"] = "120"
        with self.assertRaises(SystemExit):
            self.select()

    def test_native_accepts_listed_archs(self):
        os.environ.update(EXPERIMENTAL_NATIVE_SM120="1", NVFP4EFFMA_ARCHS="89 120")
        archs, log = self.select()
        self.assertEqual(archs, [89, 120])
        self.assertIn("EXPERIMENTAL_NATIVE_SM120=1", log)

    def test_native_visible_gpu(self):
        os.environ["EXPERIMENTAL_NATIVE_SM120"] = "1"
        self.cuda.is_available, self.cuda.device_count = (lambda: True), (lambda: 1)
        self.cuda.get_device_capability = lambda i: (12, 0)
        self.assertEqual(self.select()[0], [120])

    def test_native_respects_toolkit(self):
        os.environ.update(EXPERIMENTAL_NATIVE_SM120="1", NVFP4EFFMA_ARCHS="120")
        self.codes = "sm_89\nsm_90\n"
        with self.assertRaises(SystemExit):
            self.select()

    def test_only_exact_opt_in(self):
        for value in ("0", "true", ""):
            os.environ.update(EXPERIMENTAL_NATIVE_SM120=value, NVFP4EFFMA_ARCHS="120")
            with self.assertRaises(SystemExit):
                self.select()

    def test_modes_are_exclusive(self):
        os.environ.update(EXPERIMENTAL_NATIVE_SM120="1", EXPERIMENTAL_SM120_PTX="1")
        with self.assertRaises(SystemExit):
            self.select()

    def test_build_forwards_native_switch(self):
        with tempfile.TemporaryDirectory() as temp:
            os.environ.update(EXPERIMENTAL_NATIVE_SM120="1", NVFP4EFFMA_ARCHS="89 120", NVFP4EFFMA_OBJDIR=temp)
            ext = types.SimpleNamespace(extra_objects=[], depends=None)
            build = self.ns["Build"]()
            build.build_temp, build.extensions = temp, [ext]
            with contextlib.redirect_stderr(io.StringIO()):
                build.run()
            cmd = self.calls[-1]
            self.assertIn("EXPERIMENTAL_NATIVE_SM120=1", cmd)
            self.assertIn("EXPERIMENTAL_SM120_PTX=0", cmd)
            self.assertIn("ARCHS=89 120", cmd)


class MakePolicy(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.nvcc = Path(self.tmp.name) / "nvcc-fixture"
        self.write_fixture(CODES)
        self.env = {k: v for k, v in os.environ.items() if k not in ENV_KEYS}

    def write_fixture(self, codes):
        self.nvcc.write_text("#!/bin/sh\ncase \"$1\" in\n  --list-gpu-code) printf '%s' '" + codes + "';;\n"
                             "  --version) echo 'Cuda compilation tools, release 13.0, V13.0.0';;\n"
                             "  *) echo 'TEST FIXTURE REFUSES COMPILATION' >&2; exit 77;;\nesac\n")
        self.nvcc.chmod(0o755)

    def make(self, *args, ok=True):
        result = subprocess.run(["make", "--no-print-directory", "-n", "JOBS=1", f"NVCC=sh {self.nvcc}", *args],
                                cwd=ROOT, env=self.env, text=True, capture_output=True)
        self.assertEqual(result.returncode == 0, ok, result.stdout + result.stderr)
        return result

    def compile_lines(self, result):
        return [line for line in result.stdout.splitlines() if " -c -o " in line]

    def test_native_lib_has_sm120_and_define(self):
        lines = self.compile_lines(self.make("lib", "EXPERIMENTAL_NATIVE_SM120=1", "ARCHS=89 120"))
        self.assertTrue(lines)
        for line in lines:
            self.assertIn("arch=compute_120,code=sm_120", line)
            self.assertIn("arch=compute_89,code=sm_89", line)
            self.assertIn("-DNVFP4EFFMA_NATIVE_SM120=1", line)
            self.assertNotIn("code=compute_", line)

    def test_native_default_archs_include_sm120(self):
        lines = self.compile_lines(self.make("lib", "EXPERIMENTAL_NATIVE_SM120=1"))
        self.assertTrue(lines)
        for line in lines:
            self.assertIn("arch=compute_120,code=sm_120", line)
            self.assertIn("arch=compute_50,code=sm_50", line)

    def test_default_has_no_define(self):
        for line in self.compile_lines(self.make("lib", "ARCHS=89")):
            self.assertNotIn("NVFP4EFFMA_NATIVE_SM120", line)

    def test_modes_are_exclusive(self):
        result = self.make("lib", "EXPERIMENTAL_NATIVE_SM120=1", "EXPERIMENTAL_SM120_PTX=1", ok=False)
        self.assertIn("alternatives", result.stderr)

    def test_toolkit_without_sm120_refused(self):
        self.write_fixture("sm_89\nsm_90\n")
        result = self.make("lib", "EXPERIMENTAL_NATIVE_SM120=1", "ARCHS=89 120", ok=False)
        self.assertIn("cannot generate sm_120", result.stderr)


@unittest.skipUnless(shutil.which("g++"), "requires g++")
class BindingGuard(unittest.TestCase):
    def test_check_gpu_native_and_default(self):
        cpp = (ROOT / "binds/python/csrc/nvfp4effma_torch.cpp").read_text()
        gpu = source_function(cpp, "void check_gpu(")
        harness = r"""
#include <cstdlib>
#include <cstring>
#include <stdexcept>
struct cudaDeviceProp { int major, minor; const char *name; };
static int cc = 120;
namespace at { struct Device { int index() const { return 0; } };
namespace cuda { cudaDeviceProp *getDeviceProperties(int) { static cudaDeviceProp p; p = {cc / 10, cc % 10, "mock"}; return &p; } } }
#define TORCH_CHECK_NOT_IMPLEMENTED(ok, ...) do { if (!(ok)) throw std::runtime_error("unsupported"); } while (0)
GPU_FUNCTION
bool ok() { try { check_gpu(at::Device{}); return true; } catch (...) { return false; } }
int main() {
  unsetenv("EXPERIMENTAL_SM120_PTX");
#ifdef NVFP4EFFMA_NATIVE_SM120
  if (!ok()) return 1;            // native build: sm_120 accepted without the PTX run-time switch
#else
  if (ok()) return 2;             // default build: sm_120 still refused
#endif
  cc = 89; if (!ok()) return 3;   // older GPUs unchanged
  cc = 30; if (ok()) return 4;    // too old still refused
  return 0;
}
""".replace("GPU_FUNCTION", gpu)
        with tempfile.TemporaryDirectory() as temp:
            src, exe = Path(temp) / "guard.cpp", Path(temp) / "guard"
            src.write_text(harness)
            for flags in ([], ["-DNVFP4EFFMA_NATIVE_SM120=1"]):
                subprocess.run(["g++", "-std=c++17", "-Wall", "-Werror", *flags, str(src), "-o", str(exe)], check=True)
                subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
