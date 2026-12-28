"""Per-part decode time (ms per token) for one ladder step: where the time of `SkimmerLM.step` goes.

    python tools/profile_step.py --size TINY --archs L0 L4 --length 2000 [--device cuda]

CPU runs on 1 thread, so runs are comparable. On CUDA each timed call is synchronized, which adds a little time
but attributes it to the right part. Untrained weights: cost depends on the plan, not on what was learned.
"""

import argparse
import collections
import json
import time

import torch

from skimmer.config import preset
from skimmer.layers.attention import Attention
from skimmer.layers.basic import SwiGLU
from skimmer.layers.gdn import GatedDeltaNet
from skimmer.layers.moe import SkipMoE
from skimmer.layers.pkm import ProductKeyMemory
from skimmer.model import SkimmerLM

PARTS = [  # (class, method, label); none of these calls another one, so the times do not overlap
    (GatedDeltaNet, "step", "GDN layers"),
    (Attention, "cache_step", "attention layers"),
    (Attention, "attend", "attention layers"),
    (SkipMoE, "step", "Skip-MoE FFN"),
    (ProductKeyMemory, "forward", "PK memory"),
    (SwiGLU, "forward", "dense FFN"),
    (SkimmerLM, "_online_plan", "planner"),
]


@torch.no_grad()
def profile(size: str, arch: str, length: int, steps: int = 64, device: str = "cpu") -> dict:
    """ms per token of each part over `steps` decode tokens after `length` tokens of context, plus other and TOTAL."""
    dev = torch.device(device)
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    threads = torch.get_num_threads()
    if dev.type == "cpu":
        torch.set_num_threads(1)
    times: dict[str, float] = collections.defaultdict(float)
    saved = [(cls, name, cls.__dict__[name]) for cls, name, _ in PARTS]

    def timed(f, label):
        def g(*a, **k):
            sync()
            t0 = time.perf_counter()
            out = f(*a, **k)
            sync()
            times[label] += time.perf_counter() - t0
            return out

        return g

    try:
        torch.manual_seed(0)
        cfg = preset(size, arch)
        model = SkimmerLM(cfg).to(dev).eval()
        idx = torch.randint(1, cfg.vocab_size, (1, length + steps), device=dev)
        state = model.init_state(1, length + steps)
        for t in range(length):
            model.step(idx[:, t], state)
        for cls, name, label in PARTS:
            setattr(cls, name, timed(cls.__dict__[name], label))
        sync()
        t0 = time.perf_counter()
        for t in range(length, length + steps):
            model.step(idx[:, t], state)
        sync()
        total = (time.perf_counter() - t0) * 1000 / steps
    finally:
        for cls, name, f in saved:
            setattr(cls, name, f)
        torch.set_num_threads(threads)
    row = {label: round(v * 1000 / steps, 3) for label, v in sorted(times.items(), key=lambda kv: -kv[1])}
    row["other"] = round(total - sum(row.values()), 3)  # norms, embedding, output head, Python glue
    row["TOTAL"] = round(total, 3)
    return row


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--size", default="TINY")
    p.add_argument("--archs", nargs="+", default=["L0", "L4"])
    p.add_argument("--length", type=int, default=2000)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    for arch in args.archs:
        row = profile(args.size, arch, args.length, args.steps, args.device)
        print(json.dumps({"arch": arch, "size": args.size, "len": args.length, "device": args.device, **row}), flush=True)


if __name__ == "__main__":
    main()
