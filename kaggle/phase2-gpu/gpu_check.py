"""Phase 2 GPU check on Kaggle (2x T4): fla kernels in our GDN, fp16 training, throughput, decode, DDP.

Run from the repo root: python kaggle/phase2-gpu/gpu_check.py
Every check prints PASS or FAIL; the last line is PHASE2 GPU CHECK DONE, or PHASE2 GPU CHECK FAIL: <checks>.
Throughput and decode lines are Phase 2 schedule inputs, not paper numbers (untrained weights).
"""

import importlib.metadata as md
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for tools/
from tools.profile_step import profile

from skimmer.config import preset
from skimmer.layers import gdn
from skimmer.layers.gdn import GatedDeltaNet
from skimmer.model import SkimmerLM
from skimmer.planner import sample_stage_a_modes

DEV = torch.device("cuda")
WORK = Path("/kaggle/working")


def emit(**rec) -> None:
    print(json.dumps(rec), flush=True)


def max_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).abs().max().item()


def check_kernels() -> bool:
    """Our GDN on fla kernels vs the same layer on the PyTorch reference: forward, input grad, 64 decode steps."""
    if gdn._kernels() is None:
        raise RuntimeError("fla kernels not importable: pip install --no-deps flash-linear-attention fla-core")
    torch.manual_seed(0)
    layer = GatedDeltaNet(preset("XS", "L1")).to(DEV)
    x = torch.randn(2, 256, layer.q_proj.in_features, device=DEV, requires_grad=True)
    w = torch.randn(x.shape, device=DEV)
    real = gdn._use_kernels

    def run(kernels: bool):
        gdn._use_kernels = real if kernels else (lambda t: False)
        try:
            x.grad = None
            y = layer(x)
            (y * w).sum().backward()
            with torch.no_grad():
                st, steps = None, []
                for t in range(64):
                    o, st = layer.step(x[:, t : t + 1].detach(), st)
                    steps.append(o)
            return y.detach(), x.grad.clone(), torch.cat(steps, 1)
        finally:
            gdn._use_kernels = real

    (y_k, g_k, s_k), (y_r, g_r, s_r) = run(True), run(False)
    d = {"forward": max_diff(y_k, y_r), "input_grad": max_diff(g_k, g_r), "decode": max_diff(s_k, s_r)}
    x.grad = None
    with torch.autocast("cuda", dtype=torch.float16):
        y16 = layer(x)
    y16.float().sum().backward()
    d["fp16_finite"] = bool(y16.isfinite().all() and x.grad.isfinite().all())
    emit(check="kernels", **d)
    return d["forward"] < 1e-3 and d["input_grad"] < 1e-2 and d["decode"] < 1e-3 and d["fp16_finite"]


def check_illegal_memory() -> bool:
    """The earlier T4 crash case: chunk kernel, fp16, B=2, T=512, final state, no CUDA_LAUNCH_BLOCKING."""
    chunk, _ = gdn._kernels()
    gen = torch.Generator(device=DEV).manual_seed(0)
    for _ in range(5):
        q, k, v = (torch.randn(2, 512, 4, 64, device=DEV, generator=gen) for _ in range(3))
        k = F.normalize(k, dim=-1)
        g = F.logsigmoid(torch.randn(2, 512, 4, device=DEV, generator=gen))  # fp32, as GatedDeltaNet passes it
        beta = torch.rand(2, 512, 4, device=DEV, generator=gen)
        o, s = chunk(q.half(), k.half(), v.half(), g, beta.half(), output_final_state=True)
        torch.cuda.synchronize()
        if not (o.isfinite().all() and s.isfinite().all()):
            return False
    return True


def train_step(model: SkimmerLM, cfg, B: int, T: int, scaler, opt=None) -> float:
    """One fp16 step the way skimmer.train runs it (Stage A forced modes for L4). Returns the loss."""
    xy = torch.randint(0, cfg.vocab_size, (B, T + 1), device=DEV)
    kw = {}
    if model.planner is not None:
        kw = {"modes": sample_stage_a_modes(B, T, cfg, 0.5).to(DEV), "explore": True}
    with torch.autocast("cuda", dtype=torch.float16):
        res = model(xy[:, :-1], **kw)
        loss = F.cross_entropy(res.logits.float().flatten(0, 1), xy[:, 1:].flatten()) + res.aux_loss
    scaler.scale(loss).backward()
    if opt is not None:
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
    return loss.item()


def check_train_step() -> bool:
    cfg = preset("S", "L4")
    torch.manual_seed(0)
    loss = train_step(SkimmerLM(cfg).to(DEV), cfg, 2, 1024, torch.amp.GradScaler("cuda"))
    emit(check="l4_fp16_train_step", loss=loss)
    return bool(np.isfinite(loss))


def check_throughput() -> bool:
    """Training tokens/s at S, seq 2048, one GPU: the Phase 3 schedule inputs."""
    T = 2048
    for arch in ["L0", "L1", "L2", "L3", "L4"]:
        cfg, B = preset("S", arch), 8
        while True:
            model = opt = None
            torch.cuda.empty_cache()
            try:
                torch.manual_seed(0)
                model = SkimmerLM(cfg).to(DEV)
                opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
                scaler = torch.amp.GradScaler("cuda")
                for _ in range(3):
                    train_step(model, cfg, B, T, scaler, opt)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                for _ in range(10):
                    train_step(model, cfg, B, T, scaler, opt)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                break
            except torch.OutOfMemoryError:
                if B == 1:
                    raise
                B //= 2
        emit(check="throughput", arch=arch, size="S", seq=T, micro_batch=B, tok_per_s=round(10 * B * T / dt),
             peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
        del model, opt
    return True


def check_decode() -> bool:
    for arch in ["L0", "L4"]:
        emit(check="decode", arch=arch, size="S", len=2048, **profile("S", arch, 2048, device="cuda"))
    return True


def check_ddp() -> bool:
    """torchrun on 2 GPUs with fake shards (as tests/test_train.py::fake_data): exit 0 and a JSONL log."""
    data, out = WORK / "fake", WORK / "ddp"
    data.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for name, n in [("train_000.bin", 40_000), ("val_000.bin", 5_000), ("synth_000.bin", 5_000)]:
        rng.integers(0, 256, n, dtype=np.uint16).tofile(data / name)
    meta = {"vocab_size": 256, "train_shards": ["train_000.bin"], "val_shards": ["val_000.bin"],
            "synth_shards": ["synth_000.bin"]}
    (data / "meta.json").write_text(json.dumps(meta))
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "-m", "skimmer.train",
           "--size", "TINY", "--arch", "L4", "--data", str(data), "--out", str(out), "--seq", "512",
           "--micro_batch", "2", "--accum", "2", "--tokens", "8192", "--eval_batches", "2", "--log_every", "1",
           "--device", "cuda"]
    r = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=1800)
    print(r.stdout[-2000:], r.stderr[-2000:], sep="\n", flush=True)
    return r.returncode == 0 and (out / "log.jsonl").exists()


CHECKS = [("kernels", check_kernels), ("illegal_memory", check_illegal_memory), ("l4_fp16_train_step", check_train_step),
          ("throughput", check_throughput), ("decode", check_decode), ("ddp", check_ddp)]


def main() -> None:
    if not torch.cuda.is_available():
        sys.exit("PHASE2 GPU CHECK FAIL: no CUDA device (set Accelerator: GPU T4 x2)")
    emit(torch=torch.__version__, cuda=torch.version.cuda, gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
         fla_core=md.version("fla-core"))
    failed = []
    for name, fn in CHECKS:
        t0 = time.time()
        try:
            ok = fn()
        except Exception as e:  # noqa: BLE001 — one failed check must not hide the others
            print(f"{name}: {type(e).__name__}: {e}", flush=True)
            ok = False
        torch.cuda.empty_cache()
        print(f"{'PASS' if ok else 'FAIL'} {name} ({time.time() - t0:.0f} s)", flush=True)
        if not ok:
            failed.append(name)
    if failed:
        print("PHASE2 GPU CHECK FAIL: " + ", ".join(failed), flush=True)
        sys.exit(1)
    print("PHASE2 GPU CHECK DONE", flush=True)


if __name__ == "__main__":
    main()
