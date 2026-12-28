import json
import math

import numpy as np
import pytest
import torch

from skimmer.train import Tokens, lr_at, main, mixed_batch


def fake_data(path, vocab=256, n_train=40_000, n_val=5_000):
    path.mkdir()
    rng = np.random.default_rng(0)
    rng.integers(0, vocab, n_train, dtype=np.uint16).tofile(path / "train_000.bin")
    rng.integers(0, vocab, n_train // 2, dtype=np.uint16).tofile(path / "train_001.bin")
    rng.integers(0, vocab, n_val, dtype=np.uint16).tofile(path / "val_000.bin")
    rng.integers(0, vocab, n_val, dtype=np.uint16).tofile(path / "synth_000.bin")
    meta = {"vocab_size": vocab, "train_shards": ["train_000.bin", "train_001.bin"], "val_shards": ["val_000.bin"],
            "synth_shards": ["synth_000.bin"]}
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


def test_synth_mix_fraction_and_determinism(tmp_path):
    tmp_path.joinpath("a.bin").write_bytes(np.full(5_000, 1, dtype=np.uint16).tobytes())
    tmp_path.joinpath("s.bin").write_bytes(np.full(5_000, 2, dtype=np.uint16).tobytes())
    web, synth = Tokens(tmp_path, ["a.bin"]), Tokens(tmp_path, ["s.bin"])
    g = torch.Generator().manual_seed(0)
    rows = torch.cat([mixed_batch(web, synth, 0.1, 8, 16, g) for _ in range(50)])
    assert rows.shape == (400, 17) and set(rows.unique().tolist()) == {1, 2}
    assert 0.06 <= (rows[:, 0] == 2).float().mean() <= 0.14
    a = mixed_batch(web, synth, 0.1, 8, 16, torch.Generator().manual_seed(5))
    assert torch.equal(a, mixed_batch(web, synth, 0.1, 8, 16, torch.Generator().manual_seed(5)))
    assert (mixed_batch(web, synth, 0.0, 8, 16, g) == 1).all()


def test_synth_mix_needs_synth_shards(tmp_path):
    data = fake_data(tmp_path / "data")
    meta = json.loads((data / "meta.json").read_text())
    del meta["synth_shards"]
    (data / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(SystemExit, match="synth"):
        main(args(data, tmp_path / "run"))
    main(args(data, tmp_path / "run0", "--synth_frac", "0"))  # pure web text needs no synth shard
