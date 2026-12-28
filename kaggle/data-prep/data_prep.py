"""Phase 1c data prep (Kaggle CPU notebook, Accelerator None, Internet on).

Trains a 16K byte-level BPE on a FineWeb-Edu sample, then writes about 3B tokens as uint16 shards.
Output in /kaggle/working/data: tokenizer.json, val_000.bin, train_000.bin ..., meta.json.
Every document ends with <|endoftext|> (id 0). Run with Save Version -> Save & Run All (unattended, <= 12 h).
"""

import json
import os
import time
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import tokenizers
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

REPO = "HuggingFaceFW/fineweb-edu"
FILES = [f"sample/10BT/{i:03d}_00000.parquet" for i in range(14)]
VOCAB = 16384
EOS = "<|endoftext|>"
VAL_DOCS = 20_000  # first docs of file 0: validation, never trained on
TOK_DOCS = 400_000  # next docs of file 0: tokenizer training
TRAIN_TOKENS = 3_000_000_000
SHARD_TOKENS = 500_000_000
OUT = Path(os.environ.get("OUT", "/kaggle/working/data"))
CACHE = Path(os.environ.get("CACHE", "/tmp/fineweb"))
DEADLINE = time.time() + 11 * 3600  # stop cleanly before Kaggle's 12 h limit


def read_docs(path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=["text"]):
        yield from batch.column(0).to_pylist()


def train_tokenizer(texts) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB, min_frequency=2, special_tokens=[EOS], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    tok.train_from_iterator(texts, trainer)
    assert tok.token_to_id(EOS) == 0 and tok.get_vocab_size() <= VOCAB
    return tok


class Shards:
    """Appends uint16 tokens to OUT/<prefix>_NNN.bin, starting a new file every shard_tokens tokens."""

    def __init__(self, prefix: str, shard_tokens: int):
        self.prefix, self.shard_tokens, self.total, self.files = prefix, shard_tokens, 0, []

    def write(self, ids: np.ndarray) -> None:
        while len(ids):
            if self.total % self.shard_tokens == 0:
                self.files.append(f"{self.prefix}_{len(self.files):03d}.bin")
            room = self.shard_tokens - self.total % self.shard_tokens
            with open(OUT / self.files[-1], "ab") as f:
                ids[:room].tofile(f)
            self.total += min(room, len(ids))
            ids = ids[room:]


def encode(tok: Tokenizer, texts: list[str]) -> np.ndarray:
    run = getattr(tok, "encode_batch_fast", tok.encode_batch)  # no offsets: faster, same ids
    return np.concatenate([np.array(e.ids + [0], dtype=np.uint16) for e in run(texts, add_special_tokens=False)])


def fetch(name: str) -> str:
    return hf_hub_download(REPO, name, repo_type="dataset", local_dir=CACHE)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if any(OUT.glob("*.bin")):
        raise SystemExit(f"{OUT} already has shards; delete them first")
    t0 = time.time()
    first = fetch(FILES[0])
    docs = read_docs(first)
    val_docs = list(islice(docs, VAL_DOCS))
    tok = train_tokenizer(islice(docs, TOK_DOCS))
    tok.save(str(OUT / "tokenizer.json"))
    sample = val_docs[0]
    assert tok.decode(tok.encode(sample).ids) == sample, "tokenizer round-trip failed"
    print(f"tokenizer: vocab {tok.get_vocab_size()} in {time.time() - t0:.0f}s", flush=True)

    val = Shards("val", 1 << 40)
    for i in range(0, len(val_docs), 1000):
        val.write(encode(tok, val_docs[i : i + 1000]))
    print(f"val: {val.total:,} tokens", flush=True)

    train, used, n_docs = Shards("train", SHARD_TOKENS), [], 0
    for name in FILES:
        path = first if name == FILES[0] else fetch(name)
        docs = read_docs(path)
        if name == FILES[0]:
            docs = islice(docs, VAL_DOCS, None)  # tokenizer docs stay in train; val docs do not
        used.append(name)
        while train.total < TRAIN_TOKENS and time.time() < DEADLINE:
            batch = list(islice(docs, 1000))
            if not batch:
                break
            train.write(encode(tok, batch)[: TRAIN_TOKENS - train.total])
            n_docs += len(batch)
        Path(path).unlink()
        rate = train.total / (time.time() - t0)
        print(f"{name}: train {train.total:,} tokens, {rate / 1e6:.2f}M tok/s overall", flush=True)
        if train.total >= TRAIN_TOKENS or time.time() >= DEADLINE:
            break

    meta = {
        "source": REPO,
        "files_used": used,
        "vocab_size": tok.get_vocab_size(),
        "eos_id": 0,
        "dtype": "uint16",
        "val_docs": VAL_DOCS,
        "tokenizer_docs": TOK_DOCS,
        "train_docs": n_docs,
        "val_tokens": val.total,
        "train_tokens": train.total,
        "val_shards": val.files,
        "train_shards": train.files,
        "hit_deadline": train.total < TRAIN_TOKENS,
        "tokenizers_version": tokenizers.__version__,
        "seconds": round(time.time() - t0),
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print("DATA PREP DONE" if not meta["hit_deadline"] else "DATA PREP STOPPED AT DEADLINE (partial, see meta)")


if __name__ == "__main__":
    main()
