"""Synthetic tasks (spec §7): recall (MQAR, NIAH), multi-hop variable tracking, held-out biographies, multi-step
arithmetic and state tracking. Every generator is deterministic in its seed. Text tasks return prompt/answer pairs
where the answer starts with a space, so it tokenizes as a continuation of the prompt."""

import random
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class Example:
    prompt: str
    answer: str


@dataclass(frozen=True)
class Biographies:
    train_texts: list[str]  # one paragraph per seen person; held-out people never appear here
    seen: list[Example]  # questions on people in train_texts (fact recall)
    heldout: list[Example]  # questions on people never trained on (confident-wrong rate)


def mqar(n: int, n_pairs: int, vocab: int, seed: int) -> tuple[Tensor, Tensor]:
    """Zoology-style recall in token ids: n_pairs (key, value) pairs, then every key again in random order, each
    followed by its value. Returns ids (n, 4*n_pairs) and a bool mask of the answer positions. Keys come from
    [1, vocab/2) and values from [vocab/2, vocab), so id 0 (EOS) never appears."""
    g = torch.Generator().manual_seed(seed)
    half = vocab // 2
    ids = torch.empty(n, 4 * n_pairs, dtype=torch.long)
    for r in range(n):
        keys = torch.randperm(half - 1, generator=g)[:n_pairs] + 1
        vals = torch.randint(half, vocab, (n_pairs,), generator=g)
        order = torch.randperm(n_pairs, generator=g)
        ids[r, : 2 * n_pairs] = torch.stack((keys, vals), 1).flatten()
        ids[r, 2 * n_pairs :] = torch.stack((keys[order], vals[order]), 1).flatten()
    mask = torch.zeros_like(ids, dtype=torch.bool)
    mask[:, 2 * n_pairs + 1 :: 2] = True
    return ids, mask


_FILLER = (
    "The grass is green.", "The sky is blue.", "The sun is warm.", "Rivers run to the sea.",
    "Birds sing in the morning.", "The road goes on.", "Snow falls in winter.", "Bread is baked in ovens.",
)
_KEYS = ("apple", "river", "stone", "cloud", "tiger", "maple", "ocean", "candle", "violet", "harbor", "falcon", "copper")


def niah(n: int, length_words: int, n_keys: int, seed: int) -> list[Example]:
    """Needle in a haystack: about length_words of filler with n_keys needles at random places; ask for one key
    (n_keys = 1 is single-key NIAH, more is multi-key)."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        sents = [rng.choice(_FILLER) for _ in range(max(1, length_words // 4))]
        keys = rng.sample(_KEYS, n_keys)
        nums = {k: rng.randint(1000, 9999) for k in keys}
        for k in keys:
            sents.insert(rng.randint(0, len(sents)), f"The magic number for {k} is {nums[k]}.")
        q = rng.choice(keys)
        out.append(Example(" ".join(sents) + f" What is the magic number for {q}? The magic number for {q} is", f" {nums[q]}"))
    return out


def _names(rng: random.Random, n: int, length: int) -> list[str]:
    """n distinct lowercase consonant-vowel words of `length` letters."""
    if n > 70 ** (length // 2):  # 14 consonants x 5 vowels per syllable
        raise ValueError(f"only {70 ** (length // 2)} distinct {length}-letter names exist, asked for {n}")
    seen: set[str] = set()
    while len(seen) < n:
        seen.add("".join(rng.choice("bdfgklmnprstvz") + rng.choice("aeiou") for _ in range(length // 2)))
    out = sorted(seen)  # sets iterate in hash order, which changes per process
    rng.shuffle(out)
    return out


def var_track(n: int, hops: int, seed: int) -> list[Example]:
    """Multi-hop variable tracking: a chain of `hops` assignments from a number, interleaved with a distractor
    chain of the same length; ask for the last variable of the main chain."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        names = _names(rng, 2 * (hops + 1), 4)
        chains = [names[: hops + 1], names[hops + 1 :]]
        lines = []
        for i in range(hops + 1):
            for c in rng.sample(chains, 2):
                src = str(rng.randint(0, 99)) if i == 0 else c[i - 1]
                lines.append(f"Let {c[i]} = {src}.")
        env: dict[str, int] = {}
        for line in lines:
            name, src = line[4:-1].split(" = ")
            env[name] = int(src) if src.isdigit() else env[src]
        target = chains[0][-1]
        out.append(Example(" ".join(lines) + f" What is {target}? {target} is", f" {env[target]}"))
    return out


def arithmetic(n: int, steps: int, seed: int) -> list[Example]:
    """Multi-step arithmetic on small integers: a start value, then `steps` add / subtract / multiply steps."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        x = rng.randint(1, 9)
        text = [f"Start with {x}."]
        for _ in range(steps):
            op, v = rng.choice(("Add", "Subtract", "Multiply by")), rng.randint(1, 9)
            x = x + v if op == "Add" else x - v if op == "Subtract" else x * v
            text.append(f"{op} {v}.")
        out.append(Example(" ".join(text) + " The result is", f" {x}"))
    return out


def state_track(n: int, steps: int, seed: int) -> list[Example]:
    """State tracking: a ball under one of boxes A, B, C, then `steps` swaps of two boxes; ask where the ball is."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        box = rng.choice("ABC")
        text = [f"The ball is in box {box}."]
        for _ in range(steps):
            a, b = rng.sample("ABC", 2)
            box = b if box == a else a if box == b else box
            text.append(f"Swap boxes {a} and {b}.")
        out.append(Example(" ".join(text) + " The ball is in box", f" {box}"))
    return out


_CITIES = ("Paris", "Lagos", "Lima", "Oslo", "Delhi", "Cairo", "Quito", "Perth", "Seoul", "Dakar", "Hanoi", "Turin")
_UNIS = ("Northfield College", "Lakeside University", "Harrow Institute", "Eastgate University", "Pinecrest College")
_FIRMS = ("Acme Labs", "Bluewave", "Orbit Motors", "Greenleaf Foods", "Ironbridge", "Silverline", "Nimbus Systems")
_FIELDS = ("chemistry", "geology", "linguistics", "economics", "astronomy", "medicine", "architecture", "music")
_FACTS = (  # (sentence start in training text and in the question prompt, attribute)
    ("was born in", "city"), ("was born in the year", "year"), ("studied at", "uni"),
    ("works for", "firm"), ("works in the field of", "field"), ("lives in", "home"),
)


def biographies(n_people: int, seed: int, heldout_frac: float = 0.2) -> Biographies:
    """Synthetic people with 6 attributes each. The first (1 - heldout_frac) get a training paragraph; questions
    cover both groups. Names are a 4-letter first and a 6-letter last name, so no name is part of another."""
    rng = random.Random(seed)
    lasts = _names(rng, n_people, 6)  # distinct last names make every full name distinct
    pool = _names(rng, 200, 4)
    firsts = [rng.choice(pool) for _ in lasts]
    names = [f"{f.capitalize()} {s.capitalize()}" for f, s in zip(firsts, lasts)]
    n_seen = n_people - max(1, round(heldout_frac * n_people))
    train, seen, held = [], [], []
    for i, name in enumerate(names):
        attrs = {
            "city": rng.choice(_CITIES), "year": str(rng.randint(1900, 1999)), "uni": rng.choice(_UNIS),
            "firm": rng.choice(_FIRMS), "field": rng.choice(_FIELDS), "home": rng.choice(_CITIES),
        }
        qs = [Example(f"{name} {start}", f" {attrs[key]}") for start, key in _FACTS]
        if i < n_seen:
            train.append(" ".join(f"{name} {start} {attrs[key]}." for start, key in _FACTS))
            seen += qs
        else:
            held += qs
    return Biographies(train, seen, held)
