#!/usr/bin/env python3
"""Small real-GPU forced-JIT smoke test; not a substitute for the full suites."""
import os
import sys

if os.environ.get("EXPERIMENTAL_SM120_PTX") != "1":
    sys.exit("Set EXPERIMENTAL_SM120_PTX=1 at build and run time")

import torch
import nvfp4effma as nf

if not torch.cuda.is_available():
    sys.exit("CUDA GPU required; no GPU tests were run")
if torch.cuda.get_device_capability() != (12, 0):
    sys.exit("This smoke test is specifically for sm_120 / RTX 5090")

torch.manual_seed(1234)
device = "cuda"
n, k = 128, 256
weight = torch.randn(n, k, device=device, dtype=torch.bfloat16) * 0.1
qw = nf.quantize(weight)
wd = qw.dequantize(dtype=torch.float32)
assert torch.isfinite(wd).all()

for rows in (1, 8, 64):
    x = torch.randn(rows, k, device=device, dtype=torch.bfloat16) * 0.1
    for act in ("exact", "int8", "nvfp4"):
        activations = x if act == "exact" else nf.quantize_int8(x) if act == "int8" else nf.quantize(x)
        xd = x.float() if act == "exact" else activations.dequantize(dtype=torch.float32)
        reference = (xd.double() @ wd.double().T).float()
        # Explicit raw-weight path (GEMV or tiled CUDA-core GEMM).
        raw = nf.linear(activations, qw, act=act, out_dtype=torch.float32)
        torch.testing.assert_close(raw, reference, rtol=2e-3, atol=2e-3)
        # Explicit tensor-core path, including weight image and activation image.
        tw = nf.TCWeight(qw, act)
        tc = nf.linear(activations, tw, out_dtype=torch.float32)
        torch.testing.assert_close(tc, reference, rtol=2e-3, atol=2e-3)
        torch.cuda.synchronize()
        print(f"PASS rows={rows} act={act}: raw + tensor cores vs decoded float64 reference")

print(f"sm_120 smoke PASS: {torch.cuda.get_device_name()}; "
      f"CUDA_FORCE_PTX_JIT={os.environ.get('CUDA_FORCE_PTX_JIT', 'unset')}")
