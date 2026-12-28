"""lm-evaluation-harness adapter (spec §7 zero-shot benchmarks: HellaSwag, PIQA, ARC-e, LAMBADA, WinoGrande).

Every model and rival goes through this one class and one harness version (the `eval` extra), so the numbers are
comparable. All five tasks are loglikelihood tasks; generation is not supported.

    lm = SkimmerEvalLM(model.eval(), lambda s: tok.encode(s).ids, max_len=model.cfg.max_seq_len)
    lm_eval.simple_evaluate(model=lm, tasks=["hellaswag", "piqa", "arc_easy", "lambada_openai", "winogrande"])
"""

from collections.abc import Callable

from lm_eval.api.model import LM
from lm_eval.utils import get_rolling_token_windows, make_disjoint_window

from skimmer.evaluate import answer_logprobs, pack


class SkimmerEvalLM(LM):
    def __init__(
        self, model: Callable, encode: Callable[[str], list[int]], max_len: int, eot_id: int = 0, batch_size: int = 16,
        **fwd,
    ):
        """`fwd` (modes, plan) is passed to every forward, as in skimmer.evaluate."""
        super().__init__()
        self.model, self.encode, self.max_len, self.eot_id, self.batch_size, self.fwd = (
            model, encode, max_len, eot_id, batch_size, fwd,
        )

    def _pair(self, context: str, continuation: str) -> tuple[list[int], list[int]]:
        """Encode as the HF harness model does: trailing context spaces move to the continuation, the continuation is
        the tail of the joint encoding, and an empty context becomes the end-of-text token."""
        n = len(context) - len(context.rstrip())
        if n:
            context, continuation = context[:-n], context[-n:] + continuation
        ctx = self.encode(context) if context else []
        return ctx or [self.eot_id], self.encode(context + continuation)[len(ctx) :]

    def _score(self, pairs: list[tuple[list[int], list[int]]]) -> list[tuple[float, bool]]:
        out = []
        for i in range(0, len(pairs), self.batch_size):
            chunk = []
            for ctx, cont in pairs[i : i + self.batch_size]:
                keep = self.max_len + 1 - len(cont)  # the last token is never fed, so max_len + 1 tokens fit
                if keep < 1:
                    raise ValueError(f"continuation of {len(cont)} tokens does not fit max_len {self.max_len}")
                chunk.append((ctx[-keep:], cont))
            lp, right, _ = answer_logprobs(self.model, *pack(chunk), **self.fwd)
            out += [(float(a), bool(b)) for a, b in zip(lp, right)]
        return out

    def loglikelihood(self, requests) -> list[tuple[float, bool]]:
        return self._score([self._pair(*r.args) for r in requests])

    def loglikelihood_rolling(self, requests) -> list[float]:
        out = []
        for r in requests:
            windows = get_rolling_token_windows(self.encode(r.args[0]), self.eot_id, self.max_len, 1)
            out.append(sum(lp for lp, _ in self._score([make_disjoint_window(w) for w in windows])))
        return out

    def generate_until(self, requests) -> list[str]:
        raise NotImplementedError("Skimmer is scored on loglikelihood tasks only (spec §7)")
