from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("lm_eval")
from lm_eval.api.instance import Instance

from skimmer.config import preset
from skimmer.evaluate import answer_logprobs, pack
from skimmer.lm_eval_adapter import SkimmerEvalLM
from skimmer.model import SkimmerLM

UNIGRAM = torch.randn(256, generator=torch.Generator().manual_seed(0)).log_softmax(-1)


def unigram(ids, **_):
    """A fake model that ignores context: every position gives the same distribution."""
    seen.append(ids.shape[1])
    return SimpleNamespace(logits=UNIGRAM.expand(*ids.shape, 256))


seen: list[int] = []


def enc(s):
    return list(s.encode())


def req(kind, *args):
    return Instance(request_type=kind, doc={}, arguments=args, idx=0)


def test_adapter_loglikelihood_matches_scorer():
    torch.manual_seed(0)
    model = SkimmerLM(preset("TINY", "L4")).eval()
    lm = SkimmerEvalLM(model, enc, max_len=512, batch_size=2)
    got = lm.loglikelihood([req("loglikelihood", "Q: ab", " cd"), req("loglikelihood", "Q: ab ", "cd")])
    lp, right, _ = answer_logprobs(model, *pack([(enc("Q: ab"), enc(" cd"))]))
    assert got[0][0] == pytest.approx(float(lp[0]), abs=1e-4) and got[0][1] == bool(right[0])
    assert got[1][0] == pytest.approx(got[0][0], abs=1e-4)  # a trailing context space moves to the continuation


def test_rolling_counts_every_token_once():
    lm = SkimmerEvalLM(unigram, enc, max_len=16, batch_size=3)
    text = "a long text that needs several sixteen token windows to cover."
    seen.clear()
    (got,) = lm.loglikelihood_rolling([req("loglikelihood_rolling", text)])
    assert got == pytest.approx(float(UNIGRAM[enc(text)].sum()), abs=1e-4)
    assert max(seen) <= 16  # never feeds more than max_len tokens


def test_long_context_is_truncated_from_the_left():
    lm = SkimmerEvalLM(unigram, enc, max_len=16)
    seen.clear()
    ((lp, _),) = lm.loglikelihood([req("loglikelihood", "x" * 100, " end")])
    assert lp == pytest.approx(float(UNIGRAM[enc(" end")].sum()), abs=1e-4) and seen == [16]


def test_generation_not_supported():
    with pytest.raises(NotImplementedError):
        SkimmerEvalLM(unigram, enc, max_len=16).generate_until([req("generate_until", "Q", {})])
