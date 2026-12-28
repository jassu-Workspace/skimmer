"""Skip-MoE (spec C3): top-k over E SwiGLU experts plus E zero-compute slots, with a Switch balance loss."""

import torch
from torch import Tensor, nn

from skimmer.layers.basic import SwiGLU


class SkipMoE(nn.Module):
    def __init__(
        self, d: int, n_experts: int, expert_d_ff: int, top_k: int = 2, balance_w: float = 0.01, n_routers: int = 1
    ):
        super().__init__()
        self.n_experts, self.top_k, self.balance_w = n_experts, top_k, balance_w
        # slots [0, E) are experts, [E, 2E) are zero slots; one router per loop pass, experts shared
        self.routers = nn.ModuleList(nn.Linear(d, 2 * n_experts, bias=False) for _ in range(n_routers))
        self.experts = nn.ModuleList(SwiGLU(d, expert_d_ff) for _ in range(n_experts))

    @property
    def router(self) -> nn.Linear:
        return self.routers[0]

    def _route(self, x: Tensor, pass_idx: int = 0) -> tuple[Tensor, Tensor, Tensor]:
        probs = self.routers[pass_idx](x).softmax(-1)  # (N, 2E)
        w, idx = probs.topk(self.top_k, dim=-1)
        return probs, idx, w / w.sum(-1, keepdim=True)

    def route(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Slot ids (N, k) and their renormalized weights (N, k) for tokens x (N, d)."""
        _, idx, w = self._route(x)
        return idx, w

    def forward(self, x: Tensor, pass_idx: int = 0) -> tuple[Tensor, Tensor, dict]:
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        probs, idx, w = self._route(flat, pass_idx)
        out = torch.zeros_like(flat)
        real = 0
        for e, expert in enumerate(self.experts):  # zero slots are never visited: no matmul, no output
            tok, slot = (idx == e).nonzero(as_tuple=True)
            if tok.numel():
                out.index_add_(0, tok, (expert(flat[tok]) * w[tok, slot, None]).to(out.dtype))  # autocast: bf16/fp16 in
                real += tok.numel()
        n_slots = probs.shape[-1]
        frac = torch.bincount(idx.flatten(), minlength=n_slots).to(probs.dtype) / idx.numel()
        aux = self.balance_w * n_slots * (frac * probs.mean(0)).sum()
        return out.reshape(shape), aux, {"real_tokens": real}
