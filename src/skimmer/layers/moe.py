"""Skip-MoE (spec C3): top-k over E SwiGLU experts plus E zero-compute slots, with a Switch balance loss."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class SkipMoE(nn.Module):
    def __init__(
        self, d: int, n_experts: int, expert_d_ff: int, top_k: int = 2, balance_w: float = 0.01, n_routers: int = 1
    ):
        super().__init__()
        self.n_experts, self.top_k, self.balance_w = n_experts, top_k, balance_w
        # slots [0, E) are experts, [E, 2E) are zero slots; one router per loop pass, experts shared
        self.routers = nn.ModuleList(nn.Linear(d, 2 * n_experts, bias=False) for _ in range(n_routers))
        # E SwiGLU experts as stacked weights, so decode can gather the chosen ones by slot id with no host sync
        self.w_gate = nn.Parameter(torch.empty(n_experts, expert_d_ff, d))
        self.w_up = nn.Parameter(torch.empty(n_experts, expert_d_ff, d))
        self.w_down = nn.Parameter(torch.empty(n_experts, d, expert_d_ff))
        for w in (self.w_gate, self.w_up, self.w_down):
            for e in range(n_experts):
                nn.init.kaiming_uniform_(w.data[e], a=math.sqrt(5))  # as nn.Linear initializes each expert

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

    def _expert(self, e: int, x: Tensor) -> Tensor:
        return F.linear(F.silu(F.linear(x, self.w_gate[e])) * F.linear(x, self.w_up[e]), self.w_down[e])

    def step(self, x: Tensor, pass_idx: int = 0) -> Tensor:
        """Decode a few tokens: gather the k chosen experts by slot id. Zero slots are clamped and weighted 0."""
        flat = x.reshape(-1, x.shape[-1])
        _, idx, w = self._route(flat, pass_idx)
        e = idx.clamp(max=self.n_experts - 1)
        h = F.silu(torch.einsum("nd,nkfd->nkf", flat, self.w_gate[e])) * torch.einsum("nd,nkfd->nkf", flat, self.w_up[e])
        y = torch.einsum("nkf,nkdf->nkd", h, self.w_down[e])
        return (y * (w * (idx < self.n_experts))[..., None].to(y.dtype)).sum(1).reshape(x.shape)

    def forward(self, x: Tensor, pass_idx: int = 0) -> tuple[Tensor, Tensor, dict]:
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        probs, idx, w = self._route(flat, pass_idx)
        out = torch.zeros_like(flat)
        real = 0
        for e in range(self.n_experts):  # zero slots are never visited: no matmul, no output
            tok, slot = (idx == e).nonzero(as_tuple=True)
            if tok.numel():
                out.index_add_(0, tok, (self._expert(e, flat[tok]) * w[tok, slot, None]).to(out.dtype))  # autocast: bf16/fp16 in
                real += tok.numel()
        n_slots = probs.shape[-1]
        frac = torch.bincount(idx.flatten(), minlength=n_slots).to(probs.dtype) / idx.numel()
        aux = self.balance_w * n_slots * (frac * probs.mean(0)).sum()
        return out.reshape(shape), aux, {"real_tokens": real}
