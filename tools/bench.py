"""Speed and memory benchmark (spec §7): decode ms per token, peak VRAM, KV bytes per token at given lengths.

On the rented RTX 3090 (Phase 6, ask the author before renting):
    python tools/bench.py --size S --archs L0 L1 L4 --lengths 4096 16384 32768 --device cuda
Prints one JSON line per (arch, length). Untrained weights are fine: cost does not depend on the weights, only on
the plan, and L4 uses its own planner's plan from one parallel pass over the same tokens.
"""

import argparse
import json
import time

import torch

from skimmer.config import preset
from skimmer.counters import kv_bytes
from skimmer.model import SkimmerLM


@torch.no_grad()
def bench(size: str, archs: list[str], lengths: list[int], device: str, steps: int = 32) -> list[dict]:
    dev = torch.device(device)
    rows = []
    for arch in archs:
        torch.manual_seed(0)
        cfg = preset(size, arch)
        model = SkimmerLM(cfg).to(dev).eval()
        for n in lengths:
            idx = torch.randint(1, cfg.vocab_size, (1, n + steps), device=dev)
            out = model(idx)  # L4: the plan; L0–L3 read every causal key
            plan = out.stats.get("plan")
            kv = out.stats.get("kv_count", torch.arange(1, n + steps + 1, device=dev)[None])
            del out
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            state = model.init_state(1, n + steps)
            # shortcut: prefill by n step calls (no batched prefill yet), slow at 32K; fine for a one-off rental
            for t in range(n):
                model.step(idx[:, t], state, plan)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            for t in range(n, n + steps):
                model.step(idx[:, t], state, plan)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            ms = (time.perf_counter() - t0) * 1000 / steps
            rows.append({
                "arch": arch, "size": size, "len": n, "device": device, "decode_ms_per_token": ms,
                "peak_mem_bytes": torch.cuda.max_memory_allocated(dev) if dev.type == "cuda" else None,
                "kv_bytes_per_token": kv_bytes(int(kv[0, n:].float().mean().round()), cfg),
            })
    return rows


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--size", default="S")
    p.add_argument("--archs", nargs="+", default=["L0", "L4"])
    p.add_argument("--lengths", nargs="+", type=int, default=[4096, 16384, 32768])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    for row in bench(args.size, args.archs, args.lengths, args.device):
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
