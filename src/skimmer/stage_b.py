"""Stage B: train the planner's mode and replan heads on a frozen backbone (spec §6.2).

Targets follow On-Demand Attention (2609.20734 §2.2): per token, the gain of each mode over LOCAL is
g_m = NLL_LOCAL - NLL_m; the head regresses y_m = sign(d) log(1 + |d|) with d = g_m - lam * cost_m, by Huber loss
(transition point 1). y_LOCAL = 0. Labels come from whole-sequence passes, one per mode (author's choice
2026-12-28): this errs toward reading more, which protects quality.
"""

import torch
import torch.nn.functional as F
from torch import Tensor

from skimmer.config import FOCUS, FULL, GLOBAL, LOCAL, ModelConfig


def signed_log(x: Tensor) -> Tensor:
    return x.sign() * x.abs().log1p()


def mode_cost(T: int, cfg: ModelConfig, device=None) -> Tensor:
    """(T, 4) KV read per position as a share of FULL's t+1, as skimmer.counters.kv_tokens counts it.
    FOCUS takes its upper bound: the window plus min(k, closed) whole segments."""
    t = torch.arange(T, device=device, dtype=torch.float32)
    sinks = torch.clamp(t + 1, max=cfg.sinks)
    win = sinks + (t + 1 - torch.maximum(sinks, torch.clamp(t - cfg.local + 1, min=0)))  # sinks ∪ local window
    n = torch.div(t + 1, cfg.segment, rounding_mode="floor")
    cost = torch.zeros(T, 4, device=device)
    cost[:, FOCUS] = torch.minimum(t + 1, win + torch.clamp(n, max=cfg.focus_k) * cfg.segment)
    cost[:, GLOBAL] = win + n
    cost[:, FULL] = t + 1
    return cost / (t + 1)[:, None]


def _nll(logits: Tensor, targets: Tensor) -> Tensor:
    return F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), reduction="none").view(targets.shape)


def gain_targets(model, idx: Tensor, targets: Tensor, lam: float):
    """y (B, T, 4) float32 with no gradient, and the FOCUS pass's ModelOut (the one pass with gradients: the
    LM loss trains the segment query through the FOCUS bias). `model` may be wrapped in DDP."""
    raw = getattr(model, "module", model)
    B, T = idx.shape
    nll = torch.zeros(B, T, 4, device=idx.device)
    with torch.no_grad():
        for m in (LOCAL, GLOBAL, FULL):
            nll[..., m] = _nll(model(idx, modes=torch.full((B, T), m, device=idx.device)).logits, targets)
    focus = model(idx, modes=torch.full((B, T), FOCUS, device=idx.device))
    nll[..., FOCUS] = _nll(focus.logits, targets).detach()
    d = nll[..., LOCAL : LOCAL + 1] - nll - lam * mode_cost(T, raw.cfg, idx.device)
    return signed_log(d), focus


def stage_b_loss(model, idx: Tensor, targets: Tensor, lam: float) -> tuple[Tensor, dict]:
    """Huber on the mode logits + BCE on the replan logit (fire where the best mode changes) + the FOCUS LM loss."""
    y, focus = gain_targets(model, idx, targets, lam)
    out = focus.stats["planner"]
    huber = F.huber_loss(out.mode_logits.float(), y, delta=1.0)
    best = y.argmax(-1)
    change = torch.zeros_like(y[..., 0])
    change[:, 1:] = (best[:, 1:] != best[:, :-1]).float()
    replan = F.binary_cross_entropy_with_logits(out.replan_logit.float(), change)
    ce = _nll(focus.logits, targets).mean()
    stats = {"huber": huber.detach(), "replan_bce": replan.detach(), "ce_focus": ce.detach(),
             "best_hist": torch.bincount(best.flatten(), minlength=4)}
    return huber + replan + ce, stats
