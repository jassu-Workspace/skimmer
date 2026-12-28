"""Phase 1a exit check (spec §8 "the XS loss falls"): train XS L0 and XS L4 for 200 steps on random fixed data.

Run on a Kaggle CPU session:  python tools/xs_smoke.py
Passes when each model's loss falls by at least 30%. Prints one JSON line per model.
"""

import json
import time

import torch

from skimmer.config import preset
from skimmer.model import SkimmerLM
from skimmer.planner import sample_stage_a_modes

STEPS, BATCH, SEQ = 200, 4, 256


def run(arch: str) -> dict:
    torch.manual_seed(0)
    cfg = preset("XS", arch)
    model = SkimmerLM(cfg)
    data = torch.randint(0, cfg.vocab_size, (BATCH, SEQ + 1))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    gen = torch.Generator().manual_seed(0)
    first = last = None
    t0 = time.time()
    for step in range(STEPS):
        kw = {}
        if arch == "L4":
            kw = {"modes": sample_stage_a_modes(BATCH, SEQ, cfg, step / STEPS, gen), "explore": True}
        loss = model.loss(data[:, :-1], data[:, 1:], **kw)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = loss.item() if first is None else first
        last = loss.item()
    drop = 1 - last / first
    return {"arch": arch, "first_loss": round(first, 4), "last_loss": round(last, 4), "drop": round(drop, 3),
            "seconds": round(time.time() - t0, 1), "pass": drop >= 0.30}


if __name__ == "__main__":
    results = [run(a) for a in ("L0", "L4")]
    for r in results:
        print(json.dumps(r))
    print("XS SMOKE PASS" if all(r["pass"] for r in results) else "XS SMOKE FAIL")
