"""Answer scoring for every model (spec §7): one parallel forward, scored on the answer tokens only.

Works for L0–L4 and every rival: extra keyword arguments (modes, plan) go to the model's forward unchanged."""

from collections.abc import Callable, Sequence

import torch
from torch import Tensor

from skimmer.synthetic import Example

CONFIDENT = 0.5  # a wrong answer counts as confident when its mean answer-token top probability is above this


def pack(pairs: Sequence[tuple[list[int], list[int]]], pad: int = 0) -> tuple[Tensor, Tensor]:
    """(prompt ids, answer ids) pairs -> right-padded ids (B, T) and a bool mask of the answer positions."""
    if not pairs or any(not p or not a for p, a in pairs):
        raise ValueError("every pair needs a non-empty prompt and a non-empty answer")
    T = max(len(p) + len(a) for p, a in pairs)
    ids = torch.full((len(pairs), T), pad, dtype=torch.long)
    mask = torch.zeros(len(pairs), T, dtype=torch.bool)
    for b, (p, a) in enumerate(pairs):
        ids[b, : len(p) + len(a)] = torch.tensor(p + a)
        mask[b, len(p) : len(p) + len(a)] = True
    return ids, mask


@torch.no_grad()
def answer_logprobs(model: Callable, ids: Tensor, answer_mask: Tensor, **fwd) -> tuple[Tensor, Tensor, Tensor]:
    """Per row: summed log p of the answer tokens, whether every answer token is the argmax, and the mean top
    probability over the answer positions. The logits at t - 1 score the token at t, so the last token is never fed."""
    logp = model(ids[:, :-1], **fwd).logits.float().log_softmax(-1)
    tgt, m = ids[:, 1:], answer_mask[:, 1:]
    tok_lp = logp.gather(-1, tgt[..., None]).squeeze(-1)
    top_lp, top = logp.max(-1)
    n = m.sum(1)
    return (
        (tok_lp * m).sum(1),
        ((top == tgt) | ~m).all(1),
        (top_lp.exp() * m).sum(1) / n,
    )


def score_examples(
    model: Callable, encode: Callable[[str], list[int]], examples: Sequence[Example], batch_size: int = 16, **fwd
) -> dict:
    """Accuracy (every answer token is the argmax) and confident-wrong rate over text examples."""
    if not examples:
        raise ValueError("no examples to score")
    right = confident_wrong = 0
    for i in range(0, len(examples), batch_size):
        chunk = examples[i : i + batch_size]
        ids, mask = pack([(encode(e.prompt), encode(e.answer)) for e in chunk])
        _, ok, top = answer_logprobs(model, ids, mask, **fwd)
        right += int(ok.sum())
        confident_wrong += int((~ok & (top > CONFIDENT)).sum())
    n = len(examples)
    return {"accuracy": right / n, "confident_wrong": confident_wrong / n, "n": n}
