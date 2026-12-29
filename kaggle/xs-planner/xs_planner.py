"""Phase 2b XS run on Kaggle (2x T4): Stage A, then Stage B and C for each λ, then the go/no-go gate (against Stage A).

    python kaggle/xs-planner/xs_planner.py --a_tokens N

Inputs: the datasets skimmer-fineweb-16k (train/val shards) and skimmer-synth (synth_000.bin and the meta.json that
lists both), found by globbing for meta.json under --inputs. Each stage is skipped if its log already has a done
record. Last line: XS PLANNER DONE, or the gate's GATE FAIL line (exit 1).
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def link_data(roots: list[Path], data: Path) -> Path:
    """One data dir: symlinks to the web shards and the synth shard, plus the synth dataset's meta.json."""
    metas = [m.resolve() for r in roots for m in r.glob("**/meta.json")]  # absolute: links resolve from data/
    metas = [m for m in metas if not (m.parent.parent / "runs").is_dir()]  # an earlier version's output, not a dataset
    synth = [m for m in metas if "synth_shards" in json.loads(m.read_text())]
    web = [m for m in metas if m not in synth and "train_shards" in json.loads(m.read_text())]
    if len(synth) != 1 or len(web) != 1:
        raise SystemExit(f"need one web and one synth meta.json under {roots}, found web={web} synth={synth}")
    data.mkdir(parents=True, exist_ok=True)
    meta = json.loads(synth[0].read_text())
    for name in [*meta["train_shards"], *meta["val_shards"]]:
        (data / name).unlink(missing_ok=True)
        (data / name).symlink_to(web[0].parent / name)
    for name in meta["synth_shards"]:
        (data / name).unlink(missing_ok=True)
        (data / name).symlink_to(synth[0].parent / name)
    shutil.copy(synth[0], data / "meta.json")
    return data


def restore_runs(roots: list[Path], runs: Path) -> None:
    """Copy finished stages from an earlier version's output, added as input, so this run skips them."""
    for log in sorted(p for r in roots for p in r.glob("**/runs/*/log.jsonl")):
        if done(log.parent) and not (runs / log.parent.name).exists():
            shutil.copytree(log.parent, runs / log.parent.name)
            print(f"{log.parent.name}: restored from {log.parent}", flush=True)


def done(out: Path) -> bool:
    log = out / "log.jsonl"
    return log.exists() and any(json.loads(line).get("event") == "done" for line in log.read_text().splitlines() if line)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--a_tokens", type=int, required=True, help="Stage A tokens, set from the Phase 2a GPU check")
    p.add_argument("--b_tokens", type=int, help="default: 10%% of --a_tokens")
    p.add_argument("--c_tokens", type=int, help="default: 5%% of --a_tokens")
    p.add_argument("--lams", type=float, nargs="+", default=[0.0, 0.02, 0.05])
    p.add_argument("--c_lr", type=float, default=2e-4, help="Stage C peak lr: Stage A's final lr (2e-3 degraded the model)")
    p.add_argument("--size", default="XS")
    p.add_argument("--device", default="cuda")
    p.add_argument("--nproc", type=int, default=2)
    p.add_argument("--seq", type=int, default=1024)
    p.add_argument("--micro_batch", type=int, default=8)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--inputs", nargs="+", default=["/kaggle/input"])
    p.add_argument("--work", default="/kaggle/working")
    p.add_argument("--hours", type=float, default=11.5, help="stop starting new work after this (Kaggle: 12 h)")
    args = p.parse_args(argv)
    b_tokens = args.b_tokens or args.a_tokens // 10
    c_tokens = args.c_tokens or args.a_tokens // 20
    work, deadline = Path(args.work), time.time() + args.hours * 3600
    data = link_data([Path(r) for r in args.inputs], work / "data")
    runs = work / "runs"
    restore_runs([Path(r) for r in args.inputs], runs)
    launch = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", str(args.nproc)] if args.nproc > 1 \
        else [sys.executable]

    def stage(name: str, tokens: int, *extra: str) -> Path:
        out = runs / name
        if done(out):
            print(f"{name}: done, skipped", flush=True)
            return out
        minutes = (deadline - time.time()) / 60 - 5
        if minutes <= 0:
            raise SystemExit(f"{name}: out of time; save this version and re-run with runs/ as input")
        cmd = [*launch, "-m", "skimmer.train", "--size", args.size, "--arch", "L4", "--data", str(data), "--out", str(out),
               "--seq", str(args.seq), "--micro_batch", str(args.micro_batch), "--accum", str(args.accum),
               "--tokens", str(tokens), "--device", args.device, "--max_minutes", f"{minutes:.0f}", *extra]
        print(f"{name}: {' '.join(cmd[cmd.index('skimmer.train') + 1:])}", flush=True)
        subprocess.run(cmd, check=True)
        if not done(out):
            raise SystemExit(f"{name}: stopped at the time limit; save this version and re-run with runs/ as input")
        return out

    a = stage("A", args.a_tokens)
    b_runs, c_runs = [], []
    for lam in args.lams:
        b_runs.append(stage(f"B_lam{lam}", b_tokens, "--stage", "B", "--init", str(a / "ckpt.pt"), "--lam", str(lam)))
        c_runs.append(stage(f"C_lam{lam}_lr{args.c_lr}", c_tokens, "--stage", "C", "--init", str(b_runs[-1] / "ckpt.pt"),
                            "--lr", str(args.c_lr)))
    r = subprocess.run([sys.executable, str(REPO / "tools" / "gate.py"), *map(str, [a, *b_runs, *c_runs])], check=False)
    if r.returncode:
        sys.exit(1)
    print("XS PLANNER DONE", flush=True)


if __name__ == "__main__":
    main()
