import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

tokenizers = pytest.importorskip("tokenizers")
TOOL = Path(__file__).parents[1] / "tools" / "make_synth.py"


def tiny_tokenizer(path):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=300, special_tokens=["<|endoftext|>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(["The magic number for apple is 1234. Let a = 5."] * 50, trainer)
    tok.save(str(path))


def test_make_synth_writes_shard_and_meta(tmp_path):
    tiny_tokenizer(tmp_path / "tokenizer.json")
    (tmp_path / "meta.json").write_text(json.dumps({"vocab_size": 300, "train_shards": [], "val_shards": []}))
    run = [sys.executable, str(TOOL), "--data", str(tmp_path), "--tokens", "20000", "--n_people", "50"]
    subprocess.run(run, check=True, capture_output=True)
    ids = np.fromfile(tmp_path / "synth_000.bin", dtype=np.uint16)
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert len(ids) >= 20_000 and ids.max() < 300 and (ids == 0).sum() > 10  # EOS-separated documents
    assert meta["synth_shards"] == ["synth_000.bin"] and meta["synth"]["eval_seed_from"] == 10**9
    assert subprocess.run(run, check=False, capture_output=True).returncode != 0  # refuses to overwrite
