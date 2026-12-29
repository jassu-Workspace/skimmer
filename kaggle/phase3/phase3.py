"""Phase 3 ladder on Kaggle (2x T4): LR sweep, then L0-L3 x 3 seeds at S and 4K, then the L1-vs-L0 gate.

    python kaggle/phase3/phase3.py --nproc 2

Inputs: skimmer-fineweb-16k and skimmer-synth; optionally an earlier version's output, whose finished runs are kept
and whose unfinished runs resume from their ckpt.pt. Sessions last 12 h, so the 12 main runs span several versions:
each version stops at --hours, then the author re-runs with its output attached.
Last line: PHASE3 GATE PASS / PHASE3 GATE FAIL (exit 1).
"""

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xs-planner"))
from xs_planner import done, link_data

EST_HOURS = {"L0": 13, "L1": 8, "L2": 8, "L3": 8}  # 0.5B tokens at 4K on 2x T4, from the 2K GPU check (STATUS)


def restore(roots: list[Path], runs: Path) -> None:
    """Copy finished runs, and unfinished ones that can resume (ckpt.pt), from an earlier version's output."""
    for log in sorted(p for r in roots for p in r.glob("**/runs/*/log.jsonl")):
        src = log.parent
        if (done(src) or (src / "ckpt.pt").exists()) and not (runs / src.name).exists():
            shutil.copytree(src, runs / src.name)
            print(f"{src.name}: restored from {src}", flush=True)


def last(out: Path, key: str) -> float | None:
    vals = [r[key] for r in map(json.loads, (out / "log.jsonl").read_text().splitlines()) if key in r]
    return vals[-1] if vals else None


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--archs", nargs="+", default=["L0", "L1", "L2", "L3"])
    p.add_argument("--lrs", type=float, nargs="+", default=[1e-3, 2e-3, 4e-3])
    p.add_argument("--sweep_tokens", type=int, default=30_000_000)
    p.add_argument("--tokens", type=int, default=500_000_000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--size", default="S")
    p.add_argument("--seq", type=int, default=4096)
    p.add_argument("--micro_batch", type=int, default=2)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--nproc", type=int, default=2)
    p.add_argument("--inputs", nargs="+", default=["/kaggle/input"])
    p.add_argument("--work", default="/kaggle/working")
    p.add_argument("--hours", type=float, default=11.5, help="stop starting new work after this (Kaggle: 12 h)")
    args = p.parse_args(argv)
    work, deadline = Path(args.work), time.time() + args.hours * 3600
    roots = [Path(r) for r in args.inputs]
    data, runs = link_data(roots, work / "data"), work / "runs"
    restore(roots, runs)
    launch = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", str(args.nproc)] if args.nproc > 1 \
        else [sys.executable]

    def train(name: str, arch: str, lr: float, seed: int, tokens: int) -> Path:
        out = runs / name
        if done(out):
            print(f"{name}: done, skipped", flush=True)
            return out
        minutes = (deadline - time.time()) / 60 - 5
        if minutes <= 0:
            raise SystemExit(f"{name}: out of time; save this version and re-run with this version's output as input")
        cmd = [*launch, "-m", "skimmer.train", "--size", args.size, "--arch", arch, "--data", str(data), "--out",
               str(out), "--seed", str(seed), "--lr", str(lr), "--tokens", str(tokens), "--seq", str(args.seq),
               "--micro_batch", str(args.micro_batch), "--accum", str(args.accum), "--device", args.device,
               "--max_minutes", f"{minutes:.0f}"]
        print(f"{name}: {' '.join(cmd[cmd.index('skimmer.train') + 1:])}", flush=True)
        subprocess.run(cmd, check=True)
        if not done(out):
            raise SystemExit(f"{name}: stopped at the time limit; re-run with this version's output as input")
        return out

    best = {}
    for arch in args.archs:  # same sweep for every model, seed 0
        res = {lr: last(train(f"sweep_{arch}_lr{lr}", arch, lr, 0, args.sweep_tokens), "val_loss") for lr in args.lrs}
        ok = {lr: v for lr, v in res.items() if v is not None and math.isfinite(v)}
        if not ok:
            raise SystemExit(f"sweep {arch}: every lr diverged: {res}")
        best[arch] = min(ok, key=ok.get)
        for lr in args.lrs:  # only the logs are needed now; checkpoints would fill Kaggle's 20 GB output
            (runs / f"sweep_{arch}_lr{lr}" / "ckpt.pt").unlink(missing_ok=True)
        tok_s = last(runs / f"sweep_{arch}_lr{best[arch]}", "tok_per_s")
        hours = args.tokens / tok_s / 3600
        print(json.dumps({"sweep": arch, "val_loss": res, "best_lr": best[arch], "tok_per_s": round(tok_s),
                          "main_run_hours": round(hours, 1)}), flush=True)
        if arch in EST_HOURS and hours > 1.2 * EST_HOURS[arch]:
            print(f"SPEED WARN {arch}: {hours:.1f} h per main run vs {EST_HOURS[arch]} h estimated", flush=True)

    val = {a: [] for a in args.archs}
    for seed in args.seeds:  # seed-major: every arch at seed 0 first
        for arch in args.archs:
            val[arch].append(last(train(f"{arch}_s{seed}", arch, best[arch], seed, args.tokens), "val_loss"))
    mean = {a: sum(v) / len(v) for a, v in val.items()}
    print(json.dumps({"phase3": {a: {"val_loss": v, "mean": round(mean[a], 4)} for a, v in val.items()}}), flush=True)
    ratio = mean["L1"] / mean["L0"] - 1
    if ratio > 0.02:
        print(f"PHASE3 GATE FAIL: L1 is {ratio:+.2%} vs L0 (limit +2%): check the baseline or code", flush=True)
        sys.exit(1)
    print(f"PHASE3 GATE PASS: L1 {ratio:+.2%} vs L0", flush=True)


if __name__ == "__main__":
    main()
