"""Segment index and Scope Planner (spec §6.2)."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from skimmer.config import FOCUS, FULL, GLOBAL, LOCAL, ModelConfig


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


@dataclass
class PlannerOut:
    mode_logits: Tensor  # (B, T, 4) over LOCAL, FOCUS, GLOBAL, FULL
    query: Tensor  # (B, T, n_kv_heads * head_dim), scored against segment summary keys
    replan_logit: Tensor  # (B, T)


@dataclass
class Plan:
    modes: Tensor  # (B, T)
    focus_idx: Tensor  # (B, T, focus_k), -1 padded
    focus_logp: Tensor  # (B, T, focus_k), log p_seg of each chosen segment (0 where padded)


class ScopePlanner(nn.Module):
    """Shared 2-layer MLP on concat(h_pre, E(x_t)); h_pre is the input of the first attention layer (spec §6.2)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.q_dim = cfg.n_kv_heads * cfg.head_dim
        self.mlp = nn.Sequential(
            nn.Linear(2 * cfg.d_model, cfg.d_model, bias=False),
            nn.SiLU(),
            nn.Linear(cfg.d_model, 4 + self.q_dim + 1, bias=False),
        )

    def forward(self, h_pre: Tensor, emb: Tensor) -> PlannerOut:
        out = self.mlp(torch.cat((h_pre, emb), dim=-1))
        return PlannerOut(out[..., :4], out[..., 4 : 4 + self.q_dim], out[..., -1])


def segment_logp(query: Tensor, seg_keys: Tensor, G: int) -> Tensor:
    """log p_seg (B, T, S): log-softmax of query . key over the segments closed at each t.

    Unclosed segments, and every entry of a row with no closed segment, hold the dtype minimum (never used)."""
    T, S = query.shape[1], seg_keys.shape[1]
    scores = query @ seg_keys.transpose(1, 2) / math.sqrt(query.shape[-1])
    closed = (torch.arange(T, device=query.device) + 1) // G
    valid = torch.arange(S, device=query.device)[None, :] < closed[:, None]
    low = torch.finfo(scores.dtype).min
    return scores.masked_fill(~valid, low).log_softmax(-1).masked_fill(~valid, low)


def kl_segment_loss(q: Tensor, k: Tensor, seg_logp: Tensor, G: int, rows: Tensor) -> Tensor:
    """KL ablation (spec §7): KL(target || p_seg) at query rows `rows`, where target is the full causal attention
    mass of (q, k) summed per closed segment, heads averaged, renormalized and detached. q (B, H, T, D), k (B, Hkv,
    T, D). Rows with no closed segment are skipped. Only `rows` are scored, so memory is O(rows * T)."""
    rows = rows[(rows + 1) // G > 0]
    if rows.numel() == 0:
        return q.new_zeros(())
    B, H, T, D = q.shape
    S = seg_logp.shape[-1]
    k = k.repeat_interleave(H // k.shape[1], dim=1)
    scores = torch.einsum("bhrd,bhtd->bhrt", q[:, :, rows], k) / math.sqrt(D)
    scores = scores.masked_fill(torch.arange(T, device=q.device)[None, :] > rows[:, None], float("-inf"))
    attn = scores.float().softmax(-1).mean(1)  # (B, R, T)
    closed = ((rows + 1) // G)[:, None]  # (R, 1)
    valid = torch.arange(S, device=q.device)[None, :] < closed
    mass = attn[..., : S * G].reshape(B, len(rows), S, G).sum(-1).masked_fill(~valid, 0.0)
    target = (mass / mass.sum(-1, keepdim=True)).detach()
    logp = seg_logp[:, rows].float().masked_fill(~valid, 0.0)
    return (torch.xlogy(target, target) - target * logp).sum(-1).mean()


def _span_starts(B: int, T: int, cfg: ModelConfig, replan_prob: Tensor | None, device) -> Tensor:
    if replan_prob is None:
        return (torch.arange(T, device=device) // cfg.hold * cfg.hold).expand(B, T).contiguous()
    starts = torch.zeros(B, T, dtype=torch.long, device=device)
    rp = replan_prob.detach().cpu()
    for b in range(B):
        s = 0
        for t in range(T):
            if t - s >= cfg.hold or (t > s and rp[b, t] > cfg.replan_theta):
                s = t
            starts[b, t] = s
    return starts


def hold_plan(
    mode: Tensor,
    seg_logp: Tensor,
    cfg: ModelConfig,
    replan_prob: Tensor | None = None,
    gen: torch.Generator | None = None,
    explore: bool = False,
) -> Plan:
    """Hold each span's plan, set at its start, for cfg.hold tokens or until replan_prob > theta.

    FOCUS takes the top-k closed segments by seg_logp at the span start. With explore (Stage A), one slot is swapped
    for a random closed non-top-k segment with probability cfg.explore_eps per FOCUS span."""
    B, T = mode.shape
    k = cfg.focus_k
    starts = _span_starts(B, T, cfg, replan_prob, mode.device)
    idx_at = torch.full((B, T, k), -1, dtype=torch.long, device=mode.device)
    logp_cpu = seg_logp.detach().cpu()
    for b, t in (starts == torch.arange(T, device=mode.device)).nonzero().tolist():
        n = (t + 1) // cfg.segment
        if mode[b, t] != FOCUS or n == 0:
            continue
        kk = min(k, n)
        top = logp_cpu[b, t, :n].topk(kk).indices
        if explore and n > kk and torch.rand(1, generator=gen).item() < cfg.explore_eps:
            rest = torch.tensor([j for j in range(n) if j not in set(top.tolist())])
            top = top.clone()
            top[torch.randint(kk, (1,), generator=gen)] = rest[torch.randint(len(rest), (1,), generator=gen)]
        idx_at[b, t, :kk] = top.to(mode.device)
    focus_idx = idx_at.gather(1, starts[..., None].expand(-1, -1, k))
    logp_at = seg_logp.gather(1, starts[..., None].expand(-1, -1, seg_logp.shape[-1]))
    logp_at = torch.cat((logp_at, logp_at.new_zeros(B, T, 1)), dim=-1)  # padded slots (and T < G) read this zero
    focus_logp = logp_at.gather(2, focus_idx.clamp(min=0)).masked_fill(focus_idx < 0, 0.0)
    return Plan(mode.gather(1, starts), focus_idx, focus_logp)


def sample_stage_a_modes(B: int, T: int, cfg: ModelConfig, step_frac: float, gen: torch.Generator | None = None) -> Tensor:
    """Stage A: one random mode per span. Mix FULL 0.4, GLOBAL 0.2, FOCUS 0.2, LOCAL 0.2; no FOCUS in the first 5%
    of steps (its share goes to GLOBAL) so segment summaries learn first."""
    probs = torch.zeros(4)
    probs[LOCAL], probs[FOCUS], probs[GLOBAL], probs[FULL] = 0.2, 0.2, 0.2, 0.4
    if step_frac < 0.05:
        probs[GLOBAL], probs[FOCUS] = 0.4, 0.0
    n = math.ceil(T / cfg.hold)
    spans = torch.multinomial(probs, B * n, replacement=True, generator=gen).view(B, n)
    return spans.repeat_interleave(cfg.hold, dim=1)[:, :T]

