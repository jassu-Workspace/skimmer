"""Causal attention with a KV cache. Planned (mode-aware) masks and gather are added in Task 12."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from skimmer.config import ModelConfig
from skimmer.layers.basic import apply_rope


@dataclass
class KVCache:
    k: Tensor  # (B, Hkv, Tmax, D)
    v: Tensor
    length: int = 0

    @classmethod
    def empty(cls, batch: int, cfg: ModelConfig, max_len: int, device=None, dtype=torch.float32) -> "KVCache":
        shape = (batch, cfg.n_kv_heads, max_len, cfg.head_dim)
        return cls(torch.zeros(shape, device=device, dtype=dtype), torch.zeros(shape, device=device, dtype=dtype))

    def append(self, k_t: Tensor, v_t: Tensor) -> None:
        if self.length >= self.k.shape[2]:
            raise ValueError(f"KV cache full ({self.k.shape[2]} positions)")
        self.k[:, :, self.length] = k_t[:, :, 0]
        self.v[:, :, self.length] = v_t[:, :, 0]
        self.length += 1


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, use_rope: bool):
        super().__init__()
        self.h, self.hkv, self.d = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.use_rope = use_rope
        self.q = nn.Linear(cfg.d_model, self.h * self.d, bias=False)
        self.k = nn.Linear(cfg.d_model, self.hkv * self.d, bias=False)
        self.v = nn.Linear(cfg.d_model, self.hkv * self.d, bias=False)
        self.o = nn.Linear(self.h * self.d, cfg.d_model, bias=False)

    def _qkv(self, x: Tensor, pos: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.h, self.d).transpose(1, 2)
        k = self.k(x).view(B, T, self.hkv, self.d).transpose(1, 2)
        v = self.v(x).view(B, T, self.hkv, self.d).transpose(1, 2)
        if self.use_rope:
            q, k = apply_rope(q, pos), apply_rope(k, pos)
        return q, k, v

    def _out(self, y: Tensor) -> Tensor:
        B, _, T, _ = y.shape
        return self.o(y.transpose(1, 2).reshape(B, T, self.h * self.d))

    def forward(self, x: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        q, k, v = self._qkv(x, torch.arange(x.shape[1], device=x.device))
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=attn_mask is None, enable_gqa=self.hkv != self.h
        )
        return self._out(y)

    def step(self, x_t: Tensor, cache: KVCache, kv_index: Tensor | None = None, bias: Tensor | None = None) -> Tensor:
        """Decode one token. kv_index (B, n) selects cache positions to read; bias (B, n) is added to their scores."""
        q, k_t, v_t = self._qkv(x_t, torch.tensor([cache.length], device=x_t.device))
        cache.append(k_t, v_t)
        k, v = cache.k[:, :, : cache.length], cache.v[:, :, : cache.length]
        if kv_index is not None:
            idx = kv_index[:, None, :, None].expand(-1, self.hkv, -1, self.d)
            k, v = k.gather(2, idx), v.gather(2, idx)
        mask = None if bias is None else bias[:, None, None, :].to(q.dtype)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=self.hkv != self.h)
        return self._out(y)
