import re

import torch

from skimmer.synthetic import arithmetic, biographies, mqar, niah, state_track, var_track

TEXT_GENS = {
    "niah": lambda seed: niah(5, 200, 3, seed),
    "var_track": lambda seed: var_track(5, 4, seed),
    "arithmetic": lambda seed: arithmetic(5, 4, seed),
    "state_track": lambda seed: state_track(5, 5, seed),
}


def test_generators_deterministic():
    for name, gen in TEXT_GENS.items():
        assert gen(1) == gen(1), name
        assert gen(1) != gen(2), name
    a, b = mqar(4, 8, 256, 1), mqar(4, 8, 256, 1)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert biographies(20, 1) == biographies(20, 1)


def test_mqar_answers_are_the_paired_values():
    ids, mask = mqar(6, 8, 256, 0)
    assert ids.shape == mask.shape == (6, 32) and (ids > 0).all() and (ids < 256).all()
    for row, m in zip(ids.tolist(), mask.tolist()):
        pairs = dict(zip(row[0:16:2], row[1:16:2]))
        assert len(pairs) == 8  # distinct keys
        answers = [i for i, on in enumerate(m) if on]
        assert len(answers) == 8 and all(i >= 17 for i in answers)
        for i in answers:
            assert row[i] == pairs[row[i - 1]]  # the token after a queried key is its value


def test_niah_answer_is_the_queried_needle():
    for ex in niah(10, 300, 3, 0):
        key = re.search(r"What is the magic number for (\w+)\?", ex.prompt).group(1)
        needles = dict(re.findall(r"The magic number for (\w+) is (\d+)\.", ex.prompt))
        assert len(needles) == 3 and ex.answer == f" {needles[key]}"


def test_var_track_follows_the_chain():
    for ex in var_track(10, 4, 0):
        env = {}
        for name, val in re.findall(r"Let (\w+) = (\w+)\.", ex.prompt):
            env[name] = int(val) if val.isdigit() else env[val]
        target = re.search(r"What is (\w+)\?", ex.prompt).group(1)
        assert ex.answer == f" {env[target]}"


def test_arithmetic_result():
    ops = {"Add": lambda a, b: a + b, "Subtract": lambda a, b: a - b, "Multiply by": lambda a, b: a * b}
    for ex in arithmetic(10, 4, 0):
        x = int(re.match(r"Start with (-?\d+)\.", ex.prompt).group(1))
        for op, v in re.findall(r"(Add|Subtract|Multiply by) (\d+)\.", ex.prompt):
            x = ops[op](x, int(v))
        assert ex.answer == f" {x}"


def test_state_track_final_box():
    for ex in state_track(10, 5, 0):
        box = re.match(r"The ball is in box (\w)\.", ex.prompt).group(1)
        for a, b in re.findall(r"Swap boxes (\w) and (\w)\.", ex.prompt):
            box = b if box == a else a if box == b else box
        assert ex.answer == f" {box}"


def test_biographies_heldout_people_absent_from_training_text():
    bio = biographies(50, 0)
    train = " ".join(bio.train_texts)
    assert bio.heldout and bio.seen
    for q in bio.heldout:
        name = re.search(r"([A-Z]\w+ [A-Z]\w+)", q.prompt).group(1)
        assert name not in train
    for q in bio.seen:
        name = re.search(r"([A-Z]\w+ [A-Z]\w+)", q.prompt).group(1)
        assert name in train and q.answer.strip() in train


def test_same_data_across_processes():
    """String hashing differs per process (PYTHONHASHSEED); the data must not."""
    import os
    import subprocess
    import sys

    code = "from skimmer.synthetic import biographies, var_track; print(biographies(30, 0), var_track(3, 3, 0))"
    outs = {
        subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                       env={**os.environ, "PYTHONHASHSEED": h}).stdout
        for h in ("1", "2", "3")
    }
    assert len(outs) == 1


def test_biographies_at_full_scale():
    """The make_synth default (5000 people) is more than the 4900 distinct 4-letter first names."""
    bio = biographies(5000, 0)
    names = {q.prompt.rsplit(" ", 3)[0] for q in bio.seen + bio.heldout if q.prompt.endswith("was born in")}
    assert len(names) == 5000


def test_names_rejects_impossible_counts():
    import random

    import pytest

    from skimmer.synthetic import _names

    with pytest.raises(ValueError):
        _names(random.Random(0), 4901, 4)
