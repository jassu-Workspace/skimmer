"""Causal attention with a KV cache, and Scope-Planner masks for the LOCAL / FOCUS / GLOBAL / FULL modes."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from skimmer.config import FOCUS, FULL, GLOBAL, LOCAL, ModelConfig
from skimmer.layers.basic import apply_rope
from skimmer.planner import SegmentIndex


@dataclass
class KVCache:
    k: Tensor  # (B, Hkv, Tmax, D)
    v: Tensor
    length: int = 0
    sk: Tensor | None = None  # (B, Hkv, Tmax // G, D): summaries of closed segments, filled by planned layers
    sv: Tensor | None = None
    n_sum: int = 0

    @classmethod
    def empty(cls, batch: int, cfg: ModelConfig, max_len: int, device=None, dtype=torch.float32) -> "KVCache":
        def z(n: int) -> Tensor:
            return torch.zeros(batch, cfg.n_kv_heads, n, cfg.head_dim, device=device, dtype=dtype)

        return cls(z(max_len), z(max_len), sk=z(max_len // cfg.segment), sv=z(max_len // cfg.segment))

    def add_summary(self, sk_t: Tensor, sv_t: Tensor) -> None:
        self.sk[:, :, self.n_sum] = sk_t[:, :, 0]
        self.sv[:, :, self.n_sum] = sv_t[:, :, 0]
        self.n_sum += 1

    def append(self, k_t: Tensor, v_t: Tensor) -> None:
        if self.length >= self.k.shape[2]:
            raise ValueError(f"KV cache full ({self.k.shape[2]} positions)")
        self.k[:, :, self.length] = k_t[:, :, 0]
        self.v[:, :, self.length] = v_t[:, :, 0]
        self.length += 1


def build_planned_mask(
    q_pos: Tensor,
    n_keys: int,
    modes: Tensor,
    focus_idx: Tensor,
    focus_logp: Tensor,
    n_seg: int,
    cfg: ModelConfig,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    """Additive attention mask for planned attention, and the KV entries each query reads.

    q_pos (Tq,) query positions; keys are token positions [0, n_keys) then n_seg segment summaries.
    modes (B, Tq); focus_idx (B, Tq, k) segment ids with -1 padding; focus_logp (B, Tq, k).
    Returns mask (B, 1, Tq, n_keys + n_seg) and kv_count (B, Tq) matching counters.kv_tokens.
    """
    t = q_pos[:, None]
    s = torch.arange(n_keys, device=q_pos.device)[None, :]
    causal = s <= t
    window = causal & ((s < cfg.sinks) | (s > t - cfg.local))
    closed = (t + 1) // cfg.segment  # (Tq, 1) closed segments at each query
    used = focus_idx >= 0
    if (used & (focus_idx >= closed[None])).any():
        raise ValueError("FOCUS may only read closed segments")
    # Per-segment tables (B, Tq, n_key_segments + 1), gathered by each key's segment; the last slot takes padding.
    n_kseg = -(-n_keys // cfg.segment)
    slot = torch.where(used, focus_idx, n_kseg)
    logp_tab = focus_logp.new_zeros(*slot.shape[:2], n_kseg + 1).scatter_add(2, slot, focus_logp.masked_fill(~used, 0.0))
    hits_tab = slot.new_zeros(*slot.shape[:2], n_kseg + 1).scatter_add(2, slot, used.long())
    key_seg = s[0] // cfg.segment
    chosen = hits_tab.index_select(2, key_seg) > 0  # (B, Tq, n_keys)
    m = modes[..., None]
    is_focus, is_global = m == FOCUS, m == GLOBAL
    tokens = torch.where(m == FULL, causal, torch.where(is_focus | is_global, window | (is_focus & chosen), s == t))
    bias = torch.where(is_focus & chosen & ~window, logp_tab.index_select(2, key_seg), 0.0)
    summaries = is_global & (torch.arange(n_seg, device=q_pos.device)[None, :] < closed)
    allowed = torch.cat((tokens, summaries), dim=-1)
    bias = torch.cat((bias, bias.new_zeros(*bias.shape[:2], n_seg)), dim=-1)
    mask = torch.where(allowed, bias, torch.finfo(dtype).min).to(dtype)[:, None]
    kv_count = torch.where(modes == LOCAL, 0, allowed.sum(-1))
    return mask, kv_count


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, use_rope: bool, planned: bool = False):
        super().__init__()
        self.h, self.hkv, self.d = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.use_rope = use_rope
        self.q = nn.Linear(cfg.d_model, self.h * self.d, bias=False)
        self.k = nn.Linear(cfg.d_model, self.hkv * self.d, bias=False)
        self.v = nn.Linear(cfg.d_model, self.hkv * self.d, bias=False)
        self.o = nn.Linear(self.h * self.d, cfg.d_model, bias=False)
        self.seg_index = SegmentIndex(cfg.n_kv_heads, cfg.head_dim, cfg.segment) if planned else None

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

    def _with_summaries(self, k: Tensor, v: Tensor, attn_mask: Tensor | None) -> tuple[Tensor, Tensor]:
        """Append segment summaries when the mask has more columns than there are token keys (GLOBAL)."""
        if attn_mask is None or attn_mask.shape[-1] == k.shape[2]:
            return k, v
        sk, sv = self.seg_index(k, v)
        if k.shape[2] + sk.shape[2] != attn_mask.shape[-1]:
            raise ValueError(f"mask has {attn_mask.shape[-1]} keys, expected {k.shape[2]} tokens + {sk.shape[2]} summaries")
        return torch.cat((k, sk), dim=2), torch.cat((v, sv), dim=2)

    def _zero_local(self, y: Tensor, local_rows: Tensor | None) -> Tensor:
        return y if local_rows is None else y.masked_fill(local_rows[..., None], 0.0)

    def forward(self, x: Tensor, attn_mask: Tensor | None = None, local_rows: Tensor | None = None) -> Tensor:
        q, k, v = self._qkv(x, torch.arange(x.shape[1], device=x.device))
        k, v = self._with_summaries(k, v, attn_mask)
        mask = None if attn_mask is None else attn_mask.to(q.dtype)  # autocast: q is fp16/bf16, the mask fp32
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None, enable_gqa=self.hkv != self.h)
        return self._zero_local(self._out(y), local_rows)

    def step(
        self,
        x_t: Tensor,
        cache: KVCache,
        attn_mask: Tensor | None = None,
        local_rows: Tensor | None = None,
        skip: bool = False,
    ) -> Tensor:
        """Decode one token. The new K/V always enter the cache. skip=True (every row LOCAL) runs no attention.
        attn_mask (B, 1, 1, L [+ S]) is a planned mask from build_planned_mask over the cache (and its summaries)."""
        return self.attend(self.cache_step(x_t, cache), cache, attn_mask, local_rows, skip)

    def cache_step(self, x_t: Tensor, cache: KVCache) -> Tensor:
        """Append the new token's K/V (and, when a segment closes, its summary). Returns the token's q."""
        q, k_t, v_t = self._qkv(x_t, torch.tensor([cache.length], device=x_t.device))
        cache.append(k_t, v_t)
        G = self.seg_index.G if self.seg_index is not None else 0
        if G and cache.length % G == 0:
            L = cache.length
            cache.add_summary(*self.seg_index(cache.k[:, :, L - G : L], cache.v[:, :, L - G : L]))
        return q

    def attend(
        self, q: Tensor, cache: KVCache, attn_mask: Tensor | None = None, local_rows: Tensor | None = None,
        skip: bool = False,
    ) -> Tensor:
        if skip:
            return q.new_zeros(q.shape[0], 1, self.o.out_features)
        k, v = cache.k[:, :, : cache.length], cache.v[:, :, : cache.length]
        if attn_mask is not None and attn_mask.shape[-1] != k.shape[2]:  # GLOBAL: summary columns follow the tokens
            if attn_mask.shape[-1] - k.shape[2] != cache.n_sum:
                raise ValueError(f"mask has {attn_mask.shape[-1]} keys, cache has {k.shape[2]} + {cache.n_sum} summaries")
            k = torch.cat((k, cache.sk[:, :, : cache.n_sum]), dim=2)
            v = torch.cat((v, cache.sv[:, :, : cache.n_sum]), dim=2)
        mask = None if attn_mask is None else attn_mask.to(q.dtype)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=self.hkv != self.h)
        return self._zero_local(self._out(y), None if local_rows is None else local_rows[:, None])
