"""Training loop for Stages A, B and C (spec §6.2): fp16 + GradScaler on GPU, DDP under torchrun, JSONL logs,
timed checkpoints with resume. Stage A pretrains with mixed forced modes; B trains only the planner on a frozen
backbone (--init a Stage A ckpt.pt); C fine-tunes everything on the planner's own plans (--init a Stage B ckpt.pt).

One GPU or CPU:  python -m skimmer.train --size S --arch L4 --data DIR --out DIR
Two T4s:         torchrun --nproc_per_node 2 -m skimmer.train ...
DIR holds data_prep.py output (meta.json, train_*.bin, val_*.bin) plus tools/make_synth.py's synth_000.bin.
OUT/ckpt.pt is resumed automatically.
"""

import argparse
import json
import math
import os
import subprocess
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from skimmer.config import FULL, preset
from skimmer.model import SkimmerLM
from skimmer.planner import sample_stage_a_modes
from skimmer.stage_b import stage_b_loss

# Arguments that only control how the run is driven; any other difference means a different run.
RUN_CONTROL = {"data", "out", "max_minutes", "ckpt_minutes", "log_every", "eval_every", "eval_batches", "device"}


def parse(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--size", default="S")
    p.add_argument("--arch", default="L4")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tokens", type=int, default=1_000_000_000)
    p.add_argument("--seq", type=int, default=2048)
    p.add_argument("--micro_batch", type=int, default=8)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--warmup_frac", type=float, default=0.02)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--synth_frac", type=float, default=0.1)  # spec: FineWeb-Edu plus a 10% synthetic mix
    p.add_argument("--max_minutes", type=float, default=11 * 60)
    p.add_argument("--ckpt_minutes", type=float, default=30)
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--eval_batches", type=int, default=20)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--stage", choices=["A", "B", "C"], default="A")
    p.add_argument("--init", help="Stages B and C: the previous stage's ckpt.pt (model weights only)")
    p.add_argument("--lam", type=float, default=0.0, help="Stage B: cost penalty on the NLL scale")
    return p.parse_args(argv)


def lr_at(step: int, total: int, peak: float, warmup: int) -> float:
    """Linear warmup over `warmup` steps, then cosine decay to 10% of peak at the last step."""
    if step < warmup:
        return peak * (step + 1) / warmup
    frac = (step - warmup) / max(1, total - 1 - warmup)
    return peak * (0.1 + 0.45 * (1 + math.cos(math.pi * frac)))


class Tokens:
    """Random (B, T+1) windows from uint16 shards, picked in proportion to each shard's window count."""

    def __init__(self, data: Path, names: list[str]):
        self.shards = [np.memmap(data / n, dtype=np.uint16, mode="r") for n in names]

    def batch(self, B: int, T: int, gen: torch.Generator) -> torch.Tensor:
        windows = torch.tensor([max(0, len(s) - T) for s in self.shards], dtype=torch.float)
        rows = []
        for i in torch.multinomial(windows, B, replacement=True, generator=gen).tolist():
            off = int(torch.randint(0, len(self.shards[i]) - T, (1,), generator=gen))
            rows.append(torch.from_numpy(self.shards[i][off : off + T + 1].astype(np.int64)))
        return torch.stack(rows)


def mixed_batch(web: Tokens, synth: Tokens | None, frac: float, B: int, T: int, gen: torch.Generator) -> torch.Tensor:
    """B rows, each from the synthetic shards with probability frac, else from web text."""
    n = int(torch.bernoulli(torch.full((B,), frac), generator=gen).sum()) if frac > 0 else 0
    return torch.cat([src.batch(k, T, gen) for src, k in ((web, B - n), (synth, n)) if k])


def git_hash() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=False, cwd=Path(__file__).parent, capture_output=True, text=True
        )
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def main(argv=None) -> None:
    args = parse(argv)
    ddp = "LOCAL_RANK" in os.environ
    rank, world = 0, 1
    device = torch.device(args.device)
    if ddp:
        dist.init_process_group("nccl" if args.device == "cuda" else "gloo")
        rank, world = dist.get_rank(), dist.get_world_size()
        if args.device == "cuda":
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
            torch.cuda.set_device(device)
    fp16 = device.type == "cuda"  # T4 has no bf16
    data, out = Path(args.data), Path(args.out)
    meta = json.loads((data / "meta.json").read_text())
    cfg = preset(args.size, args.arch)
    if meta["vocab_size"] > cfg.vocab_size:
        raise SystemExit(f"data vocab {meta['vocab_size']} > model vocab {cfg.vocab_size}")
    train = Tokens(data, meta["train_shards"])
    if args.synth_frac > 0 and not meta.get("synth_shards"):
        raise SystemExit(f"--synth_frac {args.synth_frac} needs synth_shards in meta.json: run tools/make_synth.py")
    synth = Tokens(data, meta["synth_shards"]) if args.synth_frac > 0 else None
    val = np.concatenate([np.memmap(data / n, dtype=np.uint16, mode="r") for n in meta["val_shards"]])
    total = args.tokens // (world * args.micro_batch * args.accum * args.seq)
    warmup = max(1, int(args.warmup_frac * total))

    out.mkdir(parents=True, exist_ok=True)
    ckpt_path, step = out / "ckpt.pt", 0
    torch.manual_seed(args.seed)
    raw = SkimmerLM(cfg).to(device)
    if args.stage != "A":
        if not args.init:
            raise SystemExit(f"--stage {args.stage} needs --init: the previous stage's ckpt.pt")
        if raw.planner is None:
            raise SystemExit(f"--stage {args.stage} needs the planner (L4), not {args.arch}")
        if not ckpt_path.exists():  # a resumed run continues from its own checkpoint instead
            ck = torch.load(args.init, map_location=device, weights_only=True)
            got = (ck["run_args"]["size"], ck["run_args"]["arch"])
            if got != (args.size, args.arch):
                raise SystemExit(f"--init {args.init} is {got}, this run is {(args.size, args.arch)}")
            raw.load_state_dict(ck["model"])
        if args.stage == "B":
            for name, p in raw.named_parameters():
                p.requires_grad_(name.startswith("planner."))
    model = DistributedDataParallel(raw, find_unused_parameters=True) if ddp else raw  # Stage A leaves heads unused
    params = [p for p in raw.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": [p for p in params if p.dim() >= 2], "weight_decay": args.weight_decay},
         {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), fused=device.type == "cuda",
    )
    scaler = torch.amp.GradScaler(device.type, enabled=fp16)
    autocast = torch.autocast(device.type, dtype=torch.float16, enabled=fp16)

    run_args = {k: v for k, v in vars(args).items() if k not in RUN_CONTROL}
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        if ck["run_args"] != run_args:
            raise SystemExit(f"{ckpt_path} is from a different run: {ck['run_args']} vs {run_args}")
        raw.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        step = ck["step"]

    def log(rec: dict) -> None:
        if rank == 0:
            line = json.dumps(rec)
            print(line, flush=True)
            with open(out / "log.jsonl", "a") as f:
                f.write(line + "\n")

    def save() -> None:
        if rank == 0:
            ck = {"model": raw.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                  "step": step, "run_args": run_args}
            torch.save(ck, out / "ckpt.tmp")
            os.replace(out / "ckpt.tmp", ckpt_path)  # never leave a half-written checkpoint

    planned = raw.planner is not None and args.stage != "A"

    @torch.no_grad()
    def evaluate() -> dict:
        raw.eval()
        T, losses, plan_losses, kv = args.seq, [], [], 0
        hist = torch.zeros(4, dtype=torch.long, device=device)
        for i in range(args.eval_batches):
            rows = [val[(i * args.micro_batch + j) * T :][: T + 1] for j in range(args.micro_batch)]
            xy = torch.from_numpy(np.stack(rows).astype(np.int64)).to(device)
            kw = {"modes": torch.full((xy.shape[0], T), FULL, device=device)} if raw.planner is not None else {}
            with autocast:
                logits = raw(xy[:, :-1], **kw).logits
                losses.append(F.cross_entropy(logits.float().flatten(0, 1), xy[:, 1:].flatten()).item())
                if planned:  # the planner's own plan: quality, mode use and KV reads
                    res = raw(xy[:, :-1])
                    plan_losses.append(F.cross_entropy(res.logits.float().flatten(0, 1), xy[:, 1:].flatten()).item())
                    hist += res.stats["mode_hist"]
                    kv += res.stats["kv_count"].sum().item()
        raw.train()
        rec = {"val_loss": sum(losses) / len(losses)}
        if planned:
            full_reads = args.eval_batches * args.micro_batch * T * (T + 1) / 2
            rec.update(val_loss_plan=sum(plan_losses) / len(plan_losses), mode_hist=hist.tolist(), kv_frac=kv / full_reads)
        return rec

    log({"event": "start", "step": step, "total_steps": total, "seed": args.seed, "git": git_hash(),
         "torch": torch.__version__, "world": world, "config": vars(args), "model": asdict(cfg)})
    t_start = t_ckpt = time.time()
    while step < total:
        t0 = time.time()
        step_seed = args.seed * 1_000_003 + rank * 10_007 + step  # each step's data and noise depend only on this
        torch.manual_seed(step_seed)
        gen = torch.Generator().manual_seed(step_seed)
        for group in opt.param_groups:
            group["lr"] = lr_at(step, total, args.lr, warmup)
        ce_sum = 0.0
        for micro in range(args.accum):
            xy = mixed_batch(train, synth, args.synth_frac, args.micro_batch, args.seq, gen).to(device, non_blocking=True)
            kw = {}
            if raw.planner is not None and args.stage == "A":
                modes = sample_stage_a_modes(args.micro_batch, args.seq, cfg, step / total, gen)
                kw = {"modes": modes.to(device), "explore": True}
            sync = model.no_sync() if ddp and micro < args.accum - 1 else nullcontext()
            with sync, autocast:
                if args.stage == "B":
                    loss, st = stage_b_loss(model, xy[:, :-1], xy[:, 1:], args.lam)
                    ce, hist = st["ce_focus"], st["best_hist"]
                    loss = loss / args.accum
                else:  # A: forced modes; C: the planner's own plan
                    res = model(xy[:, :-1], **kw)
                    ce = F.cross_entropy(res.logits.float().flatten(0, 1), xy[:, 1:].flatten())
                    loss = (ce + res.aux_loss) / args.accum
                    hist = res.stats.get("mode_hist")
            scaler.scale(loss).backward()
            ce_sum += ce.item()
        scaler.unscale_(opt)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        step += 1

        if step % args.log_every == 0 or step == total:
            rec = {"event": "step", "step": step, "loss": ce_sum / args.accum, "lr": opt.param_groups[0]["lr"],
                   "grad_norm": grad_norm,
                   "tok_per_s": world * args.micro_batch * args.accum * args.seq / (time.time() - t0)}
            if hist is not None:
                rec["best_hist" if args.stage == "B" else "mode_hist"] = hist.tolist()
            log(rec)
        if rank == 0 and (step % args.eval_every == 0 or step == total):
            log({"event": "eval", "step": step, **evaluate()})
        now = time.time()
        out_of_time = now - t_start >= args.max_minutes * 60
        if ddp:  # rank 0's clock decides, or one rank stops while the other waits in all-reduce forever
            flag = torch.tensor([out_of_time], device=device)
            dist.broadcast(flag, 0)
            out_of_time = bool(flag.item())
        if step == total or out_of_time or now - t_ckpt >= args.ckpt_minutes * 60:
            save()
            t_ckpt = now
        if out_of_time and step < total:
            log({"event": "stopped", "step": step, "reason": "max_minutes"})
            break
    if step == total:
        log({"event": "done", "step": step})
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
