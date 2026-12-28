import math
from dataclasses import replace

import torch
import torch.nn.functional as F

from skimmer.config import FOCUS, FULL, GLOBAL, LOCAL, preset
from skimmer.counters import kv_tokens
from skimmer.model import SkimmerLM
from skimmer.stage_b import gain_targets, mode_cost, signed_log, stage_b_loss

CFG = replace(preset("TINY", "L4"), segment=16, local=8, sinks=2, hold=8, focus_k=2)
T = 60


def batch(seed=0, B=2):
    g = torch.Generator().manual_seed(seed)
    xy = torch.randint(0, CFG.vocab_size, (B, T + 1), generator=g)
    return xy[:, :-1], xy[:, 1:]


def test_signed_log():
    assert torch.allclose(signed_log(torch.tensor([-2.0, 0.0, 3.0])), torch.tensor([-math.log(3), 0.0, math.log(4)]))


def test_mode_cost_matches_counters():
    G, k = CFG.segment, CFG.focus_k
    cost = mode_cost(600, CFG)
    for t in range(600):
        n = (t + 1) // G
        for m in (LOCAL, GLOBAL, FULL):
            assert round(cost[t, m].item() * (t + 1)) == kv_tokens(m, t, n, [], CFG), (t, m)
        win = kv_tokens(GLOBAL, t, 0, [], CFG)
        assert round(cost[t, FOCUS].item() * (t + 1)) == min(t + 1, win + min(k, n) * G), t
        recent = list(range(max(0, n - k), n))
        assert cost[t, FOCUS] * (t + 1) >= kv_tokens(FOCUS, t, n, recent, CFG) - 1e-3, t


def test_targets_match_forced_passes():
    torch.manual_seed(0)
    model = SkimmerLM(CFG).eval()
    idx, tgt = batch()
    y, _ = gain_targets(model, idx, tgt, lam=0.0)

    def nll(m):
        with torch.no_grad():
            logits = model(idx, modes=torch.full(idx.shape, m)).logits
        return F.cross_entropy(logits.flatten(0, 1), tgt.flatten(), reduction="none").view(idx.shape)

    assert torch.equal(y[..., LOCAL], torch.zeros_like(y[..., LOCAL]))
    assert torch.allclose(y[..., FULL], signed_log(nll(LOCAL) - nll(FULL)), atol=1e-5)
    assert torch.allclose(y[..., FOCUS], signed_log(nll(LOCAL) - nll(FOCUS)), atol=1e-5)


def test_targets_are_fp32_under_autocast():
    torch.manual_seed(0)
    model = SkimmerLM(CFG).eval()
    idx, tgt = batch()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y, _ = gain_targets(model, idx, tgt, lam=0.02)
    assert y.dtype == torch.float32 and y.isfinite().all()


def test_stage_b_grads_reach_only_planner():
    torch.manual_seed(0)
    model = SkimmerLM(CFG)
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith("planner."))
    loss, stats = stage_b_loss(model, *batch(), lam=0.02)
    loss.backward()
    for name, p in model.named_parameters():
        if not name.startswith("planner."):
            assert p.grad is None, name
    g = model.planner.mlp[0].weight.grad
    assert g.isfinite().all() and g.abs().sum() > 0
    assert set(stats) == {"huber", "replan_bce", "ce_focus", "best_hist"} and stats["best_hist"].sum() == 2 * T


def test_lambda_moves_best_toward_cheap():
    torch.manual_seed(0)
    model = SkimmerLM(CFG).eval()
    idx, tgt = batch(seed=3)
    share = [(gain_targets(model, idx, tgt, lam)[0].argmax(-1) == FULL).float().mean().item() for lam in (0.0, 0.5)]
    assert share[0] >= share[1]
