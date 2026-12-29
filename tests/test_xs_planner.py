import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("xs", Path(__file__).parents[1] / "kaggle" / "xs-planner" / "xs_planner.py")
xs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(xs)


def inputs(root):
    """Two datasets plus an earlier version's output (its data/ copy of the synth meta, and a finished Stage A)."""
    web, syn, old = root / "d" / "web" / "data", root / "d" / "syn" / "data", root / "n" / "old"
    m = {"train_shards": ["train_000.bin"], "val_shards": ["val_000.bin"]}
    for d, meta in [(web, m), (syn, {**m, "synth_shards": ["synth_000.bin"]}),
                    (old / "data", {**m, "synth_shards": ["synth_000.bin"]})]:
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps(meta))
    (old / "runs" / "A").mkdir(parents=True)
    (old / "runs" / "A" / "log.jsonl").write_text('{"event": "start"}\n{"event": "done"}\n')
    (old / "runs" / "A" / "ckpt.pt").write_bytes(b"x")
    (old / "runs" / "B_lam0.0").mkdir()
    (old / "runs" / "B_lam0.0" / "log.jsonl").write_text('{"event": "start"}\n')  # crashed: not restored
    return web, syn


def test_link_data_ignores_earlier_output(tmp_path):
    web, syn = inputs(tmp_path)
    data = xs.link_data([tmp_path], tmp_path / "work" / "data")
    assert (data / "train_000.bin").resolve() == (web / "train_000.bin").resolve()
    assert (data / "synth_000.bin").resolve() == (syn / "synth_000.bin").resolve()


def test_restore_runs_copies_only_finished_stages(tmp_path):
    inputs(tmp_path)
    runs = tmp_path / "work" / "runs"
    xs.restore_runs([tmp_path], runs)
    assert xs.done(runs / "A") and (runs / "A" / "ckpt.pt").read_bytes() == b"x"
    assert not (runs / "B_lam0.0").exists()
