"""Write the 10% synthetic training mix (spec: recall, facts, arithmetic) to DIR/synth_000.bin and list it in
DIR/meta.json. Run once per dataset, after data_prep:

    python tools/make_synth.py --data /kaggle/working/data

Kinds are balanced by token count: recall (NIAH, variable tracking), facts (the seen people's biographies) and
arithmetic. State tracking is left out on purpose, as a reasoning test the model never trained on. Training text
uses generator seeds below EVAL_SEED; evaluation must draw from EVAL_SEED up, so no eval prompt is trained on.
Held-out people (skimmer.synthetic.biographies with BIO_SEED) never appear here.
"""

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from skimmer.synthetic import arithmetic, biographies, niah, var_track

EVAL_SEED = 10**9
BIO_SEED = 0
EOS = 0  # <|endoftext|>, as in data_prep.py


def chunk(kind: int, seed: int, bios: list[str]) -> list[str]:
    rng = random.Random(seed)
    if kind == 0:
        return [e.prompt + e.answer for e in niah(20, rng.randint(50, 1200), rng.randint(1, 4), seed)]
    if kind == 1:
        return [e.prompt + e.answer for e in var_track(200, rng.randint(1, 8), seed)]
    if kind == 2:
        return rng.sample(bios, min(200, len(bios)))
    return [e.prompt + e.answer for e in arithmetic(200, rng.randint(1, 6), seed)]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", required=True, help="data_prep output: meta.json and tokenizer.json")
    p.add_argument("--tokens", type=int, default=300_000_000)  # 10% of the ~3B-token dataset
    p.add_argument("--n_people", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    data = Path(args.data)
    out, meta_path = data / "synth_000.bin", data / "meta.json"
    if out.exists():
        raise SystemExit(f"{out} exists; delete it first to rebuild")
    if args.seed * 10**7 + args.tokens >= EVAL_SEED:
        raise SystemExit("training seeds would reach EVAL_SEED")
    meta = json.loads(meta_path.read_text())
    tok = Tokenizer.from_file(str(data / "tokenizer.json"))
    bios = biographies(args.n_people, BIO_SEED).train_texts
    counts, i = [0, 0, 0, 0], 0
    with out.open("wb") as f:
        while sum(counts) < args.tokens:
            kind = counts.index(min(counts))  # keep the four kinds level by tokens
            ids = [t for enc in tok.encode_batch(chunk(kind, args.seed * 10**7 + i, bios)) for t in (*enc.ids, EOS)]
            np.asarray(ids, dtype=np.uint16).tofile(f)
            counts[kind] += len(ids)
            i += 1
    meta["synth_shards"] = [out.name]
    meta["synth"] = {"tokens": sum(counts), "tokens_by_kind": dict(zip(("niah", "var_track", "bios", "arith"), counts)),
                     "seed": args.seed, "n_people": args.n_people, "bio_seed": BIO_SEED, "eval_seed_from": EVAL_SEED}
    tmp = meta_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=2))
    os.replace(tmp, meta_path)  # meta.json indexes the whole dataset: never leave it half-written
    print("SYNTH DONE", meta["synth"])


if __name__ == "__main__":
    main()
