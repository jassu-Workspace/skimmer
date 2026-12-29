import importlib.util
import json
import math
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("p3", Path(__file__).parents[1] / "kaggle" / "phase3" / "phase3.py")
p3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p3)


def datasets(root):
    m = {"train_shards": ["train_000.bin"], "val_shards": ["val_000.bin"]}
    for d, meta in [(root / "web" / "data", m), (root / "syn" / "data", {**m, "synth_shards": ["synth_000.bin"]})]:
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps(meta))


def fake(val, calls, finish=True):
    """subprocess.run stand-in: each train run logs val_loss = val(arch, lr, seed) and 20k tok/s."""
    def run(cmd, check):
        calls.append(cmd)
        out = Path(cmd[cmd.index("--out") + 1])
        out.mkdir(parents=True, exist_ok=True)
        arg = lambda k: cmd[cmd.index(k) + 1]
        recs = [{"event": "step", "tok_per_s": 20000.0},
                {"event": "eval", "val_loss": val(arg("--arch"), float(arg("--lr")), int(arg("--seed")))}]
        if finish:
            recs.append({"event": "done"})
        (out / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        (out / "ckpt.pt").write_bytes(b"x")
        return type("R", (), {"returncode": 0})()
    return run


def run_main(tmp_path, monkeypatch, val, finish=True):
    datasets(tmp_path / "in")
    calls = []
    monkeypatch.setattr(p3.subprocess, "run", fake(val, calls, finish))
    p3.main(["--nproc", "1", "--inputs", str(tmp_path / "in"), "--work", str(tmp_path / "w"), "--device", "cpu"])
    return calls


def test_restore_copies_done_and_resumable_runs(tmp_path):
    old = tmp_path / "in" / "old" / "runs"
    for name, log, ckpt in [("L0_s0", '{"event": "done"}\n', True), ("L1_s0", '{"event": "step"}\n', True),
                            ("L2_s0", '{"event": "step"}\n', False)]:
        (old / name).mkdir(parents=True)
        (old / name / "log.jsonl").write_text(log)
        if ckpt:
            (old / name / "ckpt.pt").write_bytes(b"x")
    runs = tmp_path / "w" / "runs"
    p3.restore([tmp_path / "in"], runs)
    assert (runs / "L0_s0").is_dir() and (runs / "L1_s0" / "ckpt.pt").exists()
    assert not (runs / "L2_s0").exists()


def test_sweep_then_main_runs_use_best_lr_and_gate_passes(tmp_path, monkeypatch, capsys):
    best = {"L0": 1e-3, "L1": 2e-3, "L2": 4e-3, "L3": 2e-3}
    calls = run_main(tmp_path, monkeypatch, lambda a, lr, s: 3.0 + abs(math.log(lr / best[a])))
    outs = [Path(c[c.index("--out") + 1]).name for c in calls]
    assert outs[:12] == [f"sweep_{a}_lr{lr}" for a in ["L0", "L1", "L2", "L3"] for lr in [0.001, 0.002, 0.004]]
    assert outs[12:] == [f"{a}_s{s}" for s in [0, 1, 2] for a in ["L0", "L1", "L2", "L3"]]
    for c in calls[12:]:
        assert float(c[c.index("--lr") + 1]) == best[c[c.index("--arch") + 1]]
        assert c[c.index("--tokens") + 1] == "500000000" and c[c.index("--seq") + 1] == "4096"
    assert capsys.readouterr().out.strip().splitlines()[-1].startswith("PHASE3 GATE PASS")
    runs = tmp_path / "w" / "runs"
    assert not list(runs.glob("sweep_*/ckpt.pt")) and len(list(runs.glob("L*_s*/ckpt.pt"))) == 12  # 20 GB output cap


def test_diverged_sweep_run_never_best(tmp_path, monkeypatch):
    calls = run_main(tmp_path, monkeypatch, lambda a, lr, s: float("nan") if lr == 4e-3 else 3.0 + lr)
    assert all(float(c[c.index("--lr") + 1]) == 1e-3 for c in calls[12:])


def test_gate_fails_when_l1_over_2pct_worse(tmp_path, monkeypatch, capsys):
    with pytest.raises(SystemExit) as e:
        run_main(tmp_path, monkeypatch, lambda a, lr, s: 3.1 if a == "L1" else 3.0)
    assert e.value.code == 1
    assert capsys.readouterr().out.strip().splitlines()[-1].startswith("PHASE3 GATE FAIL")


def test_time_limit_stops_with_resume_message(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="re-run with this version's output as input"):
        run_main(tmp_path, monkeypatch, lambda a, lr, s: 3.0, finish=False)
