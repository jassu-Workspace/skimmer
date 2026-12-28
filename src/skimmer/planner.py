"""Segment index and Scope Planner (spec §6.2)."""

import torch
from torch import Tensor, nn


def closed_segments(t: int, G: int) -> int:
    """Segments fully at or before position t (0-indexed): how many summaries position t may read."""
    return (t + 1) // G


class SegmentIndex(nn.Module):
    """One attention-pooled summary key and value per head for every closed segment of G tokens."""

    def __init__(self, n_kv_heads: int, head_dim: int, G: int):
        super().__init__()
        self.G, self.d = G, head_dim
        self.query = nn.Parameter(torch.randn(n_kv_heads, head_dim) * head_dim**-0.5)

    def forward(self, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        """k, v: (B, Hkv, T, D) -> summaries (B, Hkv, S, D) with S = T // G. The open last segment is excluded."""
        B, H, T, D = k.shape
        S = T // self.G
        ks = k[:, :, : S * self.G].reshape(B, H, S, self.G, D)
        vs = v[:, :, : S * self.G].reshape(B, H, S, self.G, D)
        a = torch.einsum("bhsgd,hd->bhsg", ks, self.query).div(D**0.5).softmax(-1)
        return torch.einsum("bhsg,bhsgd->bhsd", a, ks), torch.einsum("bhsg,bhsgd->bhsd", a, vs)
