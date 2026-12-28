"""Kaggle GPU environment check for Skimmer (Phase 0).

Checks: GPU and versions, fla install without touching torch, and whether the
Gated DeltaNet Triton kernels compile, agree and backprop on a T4 (sm_75).
"""
import subprocess
import sys
import time

import torch

print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda", torch.version.cuda)
print("gpus", torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
print("capability", torch.cuda.get_device_capability(0))

# --no-deps keeps Kaggle's torch; fla-core holds the kernels, flash-linear-attention the layers.
r = subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "flash-linear-attention==0.6.2", "fla-core==0.6.2", "einops"],
    capture_output=True, text=True,
)
print("pip rc", r.returncode, r.stderr[-300:])
print("torch after install", torch.__version__)

import torch.nn.functional as F  # noqa: E402
from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule  # noqa: E402


def make(B, T, H, K, dtype):
    g = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn(B, T, H, K, device="cuda", generator=g)
    k = F.normalize(torch.randn(B, T, H, K, device="cuda", generator=g), dim=-1)
    v = torch.randn(B, T, H, K, device="cuda", generator=g)
    gate = F.logsigmoid(torch.randn(B, T, H, device="cuda", generator=g))
    beta = torch.rand(B, T, H, device="cuda", generator=g)
    return [x.to(dtype) for x in (q, k, v, gate, beta)]


for dtype in (torch.float16, torch.float32):
    q, k, v, gate, beta = make(2, 512, 4, 64, dtype)
    t0 = time.time()
    o1, s1 = chunk_gated_delta_rule(q, k, v, gate, beta, output_final_state=True)
    torch.cuda.synchronize()
    t_first = time.time() - t0
    o2, s2 = fused_recurrent_gated_delta_rule(q, k, v, gate, beta, output_final_state=True)
    torch.cuda.synchronize()
    print(
        f"{dtype}: first chunk call {t_first:.1f}s | max out diff {(o1.float() - o2.float()).abs().max().item():.2e}"
        f" | max state diff {(s1.float() - s2.float()).abs().max().item():.2e} | finite {o1.isfinite().all().item()}"
    )

q, k, v, gate, beta = make(2, 512, 4, 64, torch.float16)
qq = q.clone().requires_grad_()
o, _ = chunk_gated_delta_rule(qq, k, v, gate, beta)
o.float().sum().backward()
print("backward ok, grad finite:", qq.grad.isfinite().all().item())

for T in (2048, 8192):
    q, k, v, gate, beta = make(1, T, 8, 64, torch.float16)
    chunk_gated_delta_rule(q, k, v, gate, beta)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(10):
        chunk_gated_delta_rule(q, k, v, gate, beta)
    torch.cuda.synchronize()
    print(f"T={T}: {1000 * (time.time() - t0) / 10:.2f} ms per chunk forward (fp16, 8 heads x 64)")

print("ENV CHECK DONE")
