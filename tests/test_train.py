import json
import math

import numpy as np
import pytest
import torch

from skimmer.train import lr_at, main


def fake_data(path, vocab=256, n_train=40_000, n_val=5_000):
    path.mkdir()
    rng = np.random.default_rng(0)
    rng.integers(0, vocab, n_train, dtype=np.uint16).tofile(path / "train_000.bin")
    rng.integers(0, vocab, n_train // 2, dtype=np.uint16).tofile(path / "train_001.bin")
    rng.integers(0, vocab, n_val, dtype=np.uint16).tofile(path / "val_000.bin")
    meta = {"vocab_size": vocab, "train_shards": ["train_000.bin", "train_001.bin"], "val_shards": ["val_000.bin"]}
    (path / "meta.json").write_text(json.dumps(meta))
    return path


def args(data, out, *extra):
    return ["--size", "TINY", "--arch", "L4", "--data", str(data), "--out", str(out), "--seq", "512",
            "--micro_batch", "2", "--accum", "2", "--tokens", str(6 * 2 * 2 * 512), "--eval_every", "3",
            "--eval_batches", "2", "--log_every", "1", "--device", "cpu", *extra]


def test_lr_schedule():
    assert lr_at(0, 100, 1.0, 10) == pytest.approx(0.1)
    assert lr_at(9, 100, 1.0, 10) == pytest.approx(1.0)
    assert lr_at(99, 100, 1.0, 10) == pytest.approx(0.1, abs=1e-3)
    assert all(lr_at(s + 1, 100, 1.0, 10) <= lr_at(s, 100, 1.0, 10) for s in range(10, 99))


def test_train_logs_checkpoints_and_resumes_exactly(tmp_path):
    data = fake_data(tmp_path / "data")
    main(args(data, tmp_path / "full"))
    log = [json.loads(line) for line in (tmp_path / "full" / "log.jsonl").read_text().splitlines()]
    start = log[0]
    assert start["event"] == "start" and start["seed"] == 0 and start["git"] and start["total_steps"] == 6
    steps = [r for r in log if r["event"] == "step"]
    assert [r["step"] for r in steps] == [1, 2, 3, 4, 5, 6] and all(math.isfinite(r["loss"]) for r in steps)
    assert sum(steps[-1]["mode_hist"]) == 2 * 512  # Stage A modes for one micro-batch
    evals = [r for r in log if r["event"] == "eval"]
    assert [r["step"] for r in evals] == [3, 6] and all(math.isfinite(r["val_loss"]) for r in evals)

    main(args(data, tmp_path / "split", "--max_minutes", "0"))  # stops after the first step and checkpoints
    assert torch.load(tmp_path / "split" / "ckpt.pt", weights_only=False)["step"] == 1
    main(args(data, tmp_path / "split"))  # resumes from step 1
    a = torch.load(tmp_path / "full" / "ckpt.pt", weights_only=False)["model"]
    b = torch.load(tmp_path / "split" / "ckpt.pt", weights_only=False)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_resume_refuses_other_run(tmp_path):
    data = fake_data(tmp_path / "data")
    main(args(data, tmp_path / "run", "--max_minutes", "0"))
    with pytest.raises(SystemExit, match="different run"):
        main(args(data, tmp_path / "run", "--seed", "1"))
