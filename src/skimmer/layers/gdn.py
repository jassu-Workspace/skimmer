"""Gated DeltaNet (spec C1). Pure PyTorch, mirroring flash-linear-attention v0.6.2 (MIT) so its Triton kernels
can replace `gdn_chunked` in Phase 2 without changing weights.

Rule: S_t = a_t S_{t-1} (I - b_t k_t k_t^T) + b_t v_t k_t^T,  o_t = S_t q_t / sqrt(K),  with a_t = exp(g_t).
Tensors are (B, H, T, D); the state is stored as h = S^T with shape (B, H, K, V), as in fla.
"""

import functools
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from skimmer.config import ModelConfig
from skimmer.layers.basic import RMSNorm


@functools.lru_cache(maxsize=1)
def _kernels():
    """fla's (chunk, fused_recurrent) gated delta rule kernels, or None when fla is not installed."""
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
    except ImportError:
        return None
    return chunk_gated_delta_rule, fused_recurrent_gated_delta_rule


def _use_kernels(x: Tensor) -> bool:
    return x.is_cuda and _kernels() is not None


def _bthd(x: Tensor, dtype: torch.dtype) -> Tensor:
    """(B, H, T, ...) -> fla's (B, T, H, ...) layout."""
    return x.transpose(1, 2).to(dtype).contiguous()


def gdn_recurrent(q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor, initial_state: Tensor | None = None):
    """Exact token-by-token reference. g is the log decay. Returns (o (B,H,T,V), final state (B,H,K,V))."""
    B, H, T, K = q.shape
    h = q.new_zeros(B, H, K, v.shape[-1]) if initial_state is None else initial_state
    q = q * K**-0.5
    outs = []
    for t in range(T):
        h = h * g[:, :, t].exp()[..., None, None]
        k_t = k[:, :, t]
        v_t = (v[:, :, t] - (h * k_t[..., None]).sum(-2)) * beta[:, :, t, None]
        h = h + k_t[..., None] * v_t[..., None, :]
        outs.append(torch.einsum("bhk,bhkv->bhv", q[:, :, t], h))
    return torch.stack(outs, dim=2), h


def gdn_chunked(
    q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor, chunk: int = 64, initial_state: Tensor | None = None
):
    """Chunked (WY) form, ported from fla's naive_chunk_gated_delta_rule. Same outputs as gdn_recurrent."""
    B, H, T, K = q.shape
    V = v.shape[-1]
    pad = (-T) % chunk  # padded steps have g=0 and beta=0, so they change nothing
    if pad:
        q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
        g, beta = F.pad(g, (0, pad)), F.pad(beta, (0, pad))
    n = (T + pad) // chunk
    q = q * K**-0.5
    k_beta = k * beta[..., None]
    v = v * beta[..., None]
    q, k, v, k_beta = (x.reshape(B, H, n, chunk, x.shape[-1]) for x in (q, k, v, k_beta))
    g = g.reshape(B, H, n, chunk).cumsum(-1)
    decay = (g[..., :, None] - g[..., None, :]).tril().exp().tril()
    eye = torch.eye(chunk, dtype=q.dtype, device=q.device)
    upper_incl = torch.triu(torch.ones(chunk, chunk, dtype=torch.bool, device=q.device), diagonal=0)
    attn = -((k_beta @ k.transpose(-1, -2)) * decay).masked_fill(upper_incl, 0)
    for i in range(1, chunk):
        attn[..., i, :i] = attn[..., i, :i].clone() + (attn[..., i, :i, None].clone() * attn[..., :i, :i].clone()).sum(-2)
    attn = attn + eye
    u = attn @ v
    w = attn @ (k_beta * g.exp()[..., None])
    h = q.new_zeros(B, H, K, V) if initial_state is None else initial_state
    upper = torch.triu(torch.ones(chunk, chunk, dtype=torch.bool, device=q.device), diagonal=1)
    out = []
    for i in range(n):
        q_i, k_i, g_i = q[:, :, i], k[:, :, i], g[:, :, i]
        a = (q_i @ k_i.transpose(-1, -2) * decay[:, :, i]).masked_fill(upper, 0)
        v_new = u[:, :, i] - w[:, :, i] @ h
        out.append((q_i * g_i[..., None].exp()) @ h + a @ v_new)
        h = h * g_i[..., -1, None, None].exp() + (k_i * (g_i[..., -1, None] - g_i).exp()[..., None]).transpose(-1, -2) @ v_new
    o = torch.stack(out, dim=2).reshape(B, H, n * chunk, V)[:, :, :T]
    return o, h


@dataclass
class GDNState:
    S: Tensor  # (B, H, K, V)
    conv: tuple[Tensor, Tensor, Tensor]  # last (kernel-1) pre-conv inputs for q, k, v: (B, kernel-1, C)


class GatedDeltaNet(nn.Module):
    def __init__(self, cfg: ModelConfig, conv_size: int = 4, norm_eps: float = 1e-6):
        super().__init__()
        d, self.h, self.dk = cfg.d_model, cfg.n_heads, cfg.head_dim
        self.dv = self.dk  # expand_v = 1
        key_dim, value_dim = self.h * self.dk, self.h * self.dv
        self.conv_size = conv_size
        self.q_proj = nn.Linear(d, key_dim, bias=False)
        self.k_proj = nn.Linear(d, key_dim, bias=False)
        self.v_proj = nn.Linear(d, value_dim, bias=False)
        self.a_proj = nn.Linear(d, self.h, bias=False)
        self.b_proj = nn.Linear(d, self.h, bias=False)
        self.A_log = nn.Parameter(torch.log(torch.empty(self.h).uniform_(0, 16)))
        dt = torch.exp(torch.rand(self.h) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # inverse softplus
        self.q_conv1d = nn.Conv1d(key_dim, key_dim, conv_size, groups=key_dim, bias=False)
        self.k_conv1d = nn.Conv1d(key_dim, key_dim, conv_size, groups=key_dim, bias=False)
        self.v_conv1d = nn.Conv1d(value_dim, value_dim, conv_size, groups=value_dim, bias=False)
        self.g_proj = nn.Linear(d, value_dim, bias=False)
        self.o_norm = RMSNorm(self.dv, norm_eps)  # gated: rms_norm(o) * silu(g_proj(x)), as fla's FusedRMSNormGated
        self.o_proj = nn.Linear(value_dim, d, bias=False)

    def _conv(self, conv: nn.Conv1d, x: Tensor) -> Tensor:
        """Causal depthwise conv + SiLU over time. x: (B, T, C), already left-padded with history if any."""
        y = F.conv1d(x.transpose(1, 2), conv.weight, groups=conv.groups)
        return F.silu(y).transpose(1, 2)

    def _heads(self, x: Tensor, d: int) -> Tensor:
        B, T, _ = x.shape
        return x.view(B, T, -1, d).transpose(1, 2)

    def _gates(self, x: Tensor) -> tuple[Tensor, Tensor]:
        beta = self.b_proj(x).sigmoid().transpose(1, 2)  # (B, H, T)
        g = -self.A_log.exp() * F.softplus(self.a_proj(x) + self.dt_bias)
        return g.transpose(1, 2), beta

    def _out(self, o: Tensor, x: Tensor) -> Tensor:
        B, H, T, _ = o.shape
        o = self.o_norm(o.transpose(1, 2))  # (B, T, H, dv)
        o = o * F.silu(self.g_proj(x).view(B, T, H, self.dv))
        return self.o_proj(o.reshape(B, T, H * self.dv))

    def forward(self, x: Tensor, mode: str = "chunk") -> Tensor:
        pad = (self.conv_size - 1, 0)
        q = self._conv(self.q_conv1d, F.pad(self.q_proj(x), (0, 0, *pad)))
        k = self._conv(self.k_conv1d, F.pad(self.k_proj(x), (0, 0, *pad)))
        v = self._conv(self.v_conv1d, F.pad(self.v_proj(x), (0, 0, *pad)))
        q, k = F.normalize(self._heads(q, self.dk), dim=-1), F.normalize(self._heads(k, self.dk), dim=-1)
        v = self._heads(v, self.dv)
        g, beta = self._gates(x)
        if mode == "chunk" and _use_kernels(x):
            chunk, _ = _kernels()
            qkv = (_bthd(t, q.dtype) for t in (q, k, v))
            o, _ = chunk(*qkv, _bthd(g, torch.float32), _bthd(beta, q.dtype))  # g in fp32, as fla's own layer
            o = o.transpose(1, 2)
        else:
            fn = gdn_chunked if mode == "chunk" else gdn_recurrent
            o, _ = fn(q, k, v, g, beta)
        return self._out(o, x)

    def step(self, x_t: Tensor, state: GDNState | None) -> tuple[Tensor, GDNState]:
        B = x_t.shape[0]
        raw = (self.q_proj(x_t), self.k_proj(x_t), self.v_proj(x_t))
        if state is None:
            tails = tuple(r.new_zeros(B, self.conv_size - 1, r.shape[-1]) for r in raw)
            S = x_t.new_zeros(B, self.h, self.dk, self.dv)
        else:
            tails, S = state.conv, state.S
        windows = [torch.cat((tail, r), dim=1) for tail, r in zip(tails, raw)]
        convs = (self.q_conv1d, self.k_conv1d, self.v_conv1d)
        q, k, v = (self._conv(c, w) for c, w in zip(convs, windows))
        q, k = F.normalize(self._heads(q, self.dk), dim=-1), F.normalize(self._heads(k, self.dk), dim=-1)
        v = self._heads(v, self.dv)
        g, beta = self._gates(x_t)
        if _use_kernels(x_t):  # fp32: the fp16 recurrent kernel gives non-finite output on the T4
            _, rec = _kernels()
            f32 = torch.float32
            # beta by name: fused_recurrent's 5th positional argument is gk (fla 0.6.2)
            o, S = rec(*(_bthd(t, f32) for t in (q, k, v, g)), beta=_bthd(beta, f32), initial_state=S.float(),
                       output_final_state=True)
            o = o.transpose(1, 2).to(q.dtype)
        else:
            o, S = gdn_recurrent(q, k, v, g, beta, initial_state=S)
        new_tails = tuple(w[:, 1:] for w in windows)
        return self._out(o, x_t), GDNState(S, new_tails)  # type: ignore[arg-type]
