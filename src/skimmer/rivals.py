"""Planner rivals and the two-mode ablation (spec §7). Each builds a Plan on the same L4 backbone.

B1 per-token FULL/LOCAL gate, recomputed every token (On-Demand Attention). B2 FOCUS everywhere, top-k segments
refreshed every 32 tokens (Quest-style). B3 always FULL / always LOCAL (bounds). B4 local window always, FULL for
the top b4_budget share of tokens by the gate (LoGo-style). two_mode: FULL/LOCAL with held spans and replan.
"""

from dataclasses import replace

import torch
from torch import Tensor

from skimmer.config import FOCUS, FULL, LOCAL, ModelConfig
from skimmer.planner import Plan, PlannerOut, hold_plan

B2_REFRESH = 32


def fixed_plan(modes: Tensor, cfg: ModelConfig) -> Plan:
    """A plan with no chosen segments. FOCUS rows then read only the sinks + local window."""
    B, T = modes.shape
    return Plan(modes, modes.new_full((B, T, cfg.focus_k), -1), torch.zeros(B, T, cfg.focus_k, device=modes.device))


def make_plan(out: PlannerOut, seg_logp: Tensor, cfg: ModelConfig) -> Plan:
    B, T = out.mode_logits.shape[:2]
    dev = out.mode_logits.device
    full = lambda mode: torch.full((B, T), mode, dtype=torch.long, device=dev)
    gate = out.mode_logits[..., FULL] - out.mode_logits[..., LOCAL]
    two = torch.where(gate > 0, FULL, LOCAL)
    if cfg.planner == "b3_full":
        return fixed_plan(full(FULL), cfg)
    if cfg.planner == "b3_local":
        return fixed_plan(full(LOCAL), cfg)
    if cfg.planner == "b2":
        return hold_plan(full(FOCUS), seg_logp, replace(cfg, hold=B2_REFRESH))
    if cfg.planner == "b1":
        return fixed_plan(two, cfg)
    if cfg.planner == "two_mode":
        return hold_plan(two, seg_logp, cfg, replan_prob=out.replan_logit.sigmoid())
    if cfg.planner == "b4":
        modes = full(FOCUS)
        n = round(cfg.b4_budget * T)
        if n:
            modes.scatter_(1, gate.topk(n, dim=1).indices, FULL)
        return fixed_plan(modes, cfg)
    raise ValueError(f"no rival plan for planner {cfg.planner!r}")
