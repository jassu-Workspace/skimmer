"""Product-key memory (spec C5, after Lample et al. 2019 and arXiv 2412.09764): a large shared key-value table
read sparsely. The query is split in two halves; each half scores its own sub-keys; the best `topk` of the
k x k candidate pairs are read from an EmbeddingBag with softmax weights."""

import torch
from torch import Tensor, nn


class ProductKeyMemory(nn.Module):
    is_pkm = True  # count_params excludes memory-table parameters by default (reported separately)

    def __init__(self, d: int, n_sub_keys: int = 256, topk: int = 32):
        super().__init__()
        if d % 2:
            raise ValueError(f"d must be even, got {d}")
        half = d // 2
        self.n_sub, self.topk = n_sub_keys, topk
        self.query = nn.Linear(d, d, bias=False)
        self.keys1 = nn.Parameter(torch.randn(n_sub_keys, half) * half**-0.5)
        self.keys2 = nn.Parameter(torch.randn(n_sub_keys, half) * half**-0.5)
        self.values = nn.EmbeddingBag(n_sub_keys**2, d, mode="sum")
        nn.init.normal_(self.values.weight, std=d**-0.5)

    def select(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Slot ids (N, topk) and their scores (N, topk) for tokens x (N, d). Exact top-k over all n_sub^2 slots."""
        q1, q2 = self.query(x).chunk(2, dim=-1)
        k = min(self.topk, self.n_sub)
        s1, i1 = (q1 @ self.keys1.T).topk(k, dim=-1)
        s2, i2 = (q2 @ self.keys2.T).topk(k, dim=-1)
        scores, flat = (s1[:, :, None] + s2[:, None, :]).flatten(1).topk(self.topk, dim=-1)
        idx = i1.gather(1, flat // k) * self.n_sub + i2.gather(1, flat % k)
        return idx, scores

    def forward(self, x: Tensor) -> Tensor:
        flat = x.reshape(-1, x.shape[-1])
        idx, scores = self.select(flat)
        out = self.values(idx, per_sample_weights=scores.softmax(-1).to(self.values.weight.dtype))  # autocast-safe
        return out.reshape(x.shape)
