from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from skimmer.config import preset
from skimmer.evaluate import answer_logprobs, pack, score_examples
from skimmer.model import SkimmerLM
from skimmer.synthetic import Example


def byte_encode(s):
    return list(s.encode())


def oracle(wrong_on=None):
    """A fake model that predicts the next input token with certainty, except it says 'y' where the truth is
    `wrong_on`."""

    def run(ids, **_):
        nxt = torch.cat((ids[:, 1:], ids[:, :1]), 1)
        if wrong_on is not None:
            nxt = torch.where(nxt == ord(wrong_on), ord("y"), nxt)
        return SimpleNamespace(logits=F.one_hot(nxt, 256).float() * 50)

    return run


def test_answer_logprobs_match_manual():
    torch.manual_seed(0)
    model = SkimmerLM(preset("TINY", "L0")).eval()
    ids, mask = pack([([5, 6, 7], [8, 9]), ([1, 2], [3])])
    lp, right, top = answer_logprobs(model, ids, mask)
    logits = model(ids).logits.log_softmax(-1)
    for b, n_prompt, n_ans in ((0, 3, 2), (1, 2, 1)):
        want = sum(logits[b, t - 1, ids[b, t]] for t in range(n_prompt, n_prompt + n_ans))
        assert torch.allclose(lp[b], want, atol=1e-5)
        argmax_ok = all(logits[b, t - 1].argmax() == ids[b, t] for t in range(n_prompt, n_prompt + n_ans))
        assert bool(right[b]) == argmax_ok
        assert 0 < top[b] <= 1


def test_batch_padding_does_not_change_scores():
    torch.manual_seed(0)
    model = SkimmerLM(preset("TINY", "L0")).eval()
    pairs = [([5, 6, 7, 8, 9, 10], [11, 12]), ([1, 2], [3])]
    both = answer_logprobs(model, *pack(pairs))[0]
    alone = torch.cat([answer_logprobs(model, *pack([p]))[0] for p in pairs])
    assert torch.allclose(both, alone, atol=1e-5)


def test_accuracy_needs_every_answer_token():
    ids, mask = pack([(byte_encode("Q:"), byte_encode(" ab")), (byte_encode("Q:"), byte_encode(" xb"))])
    _, right, top = answer_logprobs(oracle("x"), ids, mask)
    assert right.tolist() == [True, False]  # one wrong token makes the whole answer wrong
    assert (top > 0.99).all()


def test_score_examples_counts_confident_wrong():
    exs = [Example("Q:", " ab"), Example("Q:", " xb"), Example("R:", " cd")]
    out = score_examples(oracle("x"), byte_encode, exs, batch_size=2)
    assert out == {"accuracy": 2 / 3, "confident_wrong": 1 / 3, "n": 3}


def test_empty_inputs_rejected():
    with pytest.raises(ValueError):
        score_examples(oracle(), byte_encode, [])
    with pytest.raises(ValueError):
        pack([([1], [])])
