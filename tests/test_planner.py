from dataclasses import replace

import torch

from skimmer.config import FOCUS, FULL, GLOBAL, LOCAL, preset
from skimmer.planner import ScopePlanner, closed_segments, hold_plan, sample_stage_a_modes, segment_logp

CFG = replace(preset("TINY", "L4"), segment=16, focus_k=2)
G, MIN = CFG.segment, torch.finfo(torch.float32).min


def test_planner_outputs():
    p = ScopePlanner(CFG)
    out = p(torch.randn(2, 9, CFG.d_model), torch.randn(2, 9, CFG.d_model))
    assert out.mode_logits.shape == (2, 9, 4)
    assert out.query.shape == (2, 9, CFG.n_kv_heads * CFG.head_dim)
    assert out.replan_logit.shape == (2, 9)


def test_logp_normalized_over_closed():
    torch.manual_seed(0)
    T, Q = 80, 8
    logp = segment_logp(torch.randn(1, T, Q), torch.randn(1, T // G, Q), G)
    for t in range(T):
        n = closed_segments(t, G)
        if n:
            assert abs(logp[0, t, :n].exp().sum().item() - 1) < 1e-5
        assert (logp[0, t, n:] == MIN).all()


def test_grad_reaches_unchosen():
    torch.manual_seed(0)
    q = torch.randn(1, 80, 8, requires_grad=True)
    keys = torch.randn(1, 5, 8, requires_grad=True)
    logp = segment_logp(q, keys, G)
    t = 79
    best = logp[0, t].argmax()
    logp[0, t, best].backward()  # the loss only "sees" the chosen segment's bias
    others = [j for j in range(5) if j != best]
    assert keys.grad[0, others].abs().sum() > 0  # normalization over all segments reaches unchosen ones


def _plan(modes, seed=0, **kw):
    B, T = modes.shape
    g = torch.Generator().manual_seed(seed)
    logp = segment_logp(torch.randn(B, T, 8, generator=g), torch.randn(B, T // G, 8, generator=g), G)
    return hold_plan(modes, logp, CFG, gen=g, **kw), logp


def test_hold_spans():
    torch.manual_seed(0)
    modes = torch.randint(0, 4, (2, 200))
    plan, _ = _plan(modes)
    for start in range(0, 200, CFG.hold):
        span = plan.modes[:, start : start + CFG.hold]
        assert (span == modes[:, start : start + 1]).all()


def test_replan_breaks_span():
    modes = torch.randint(0, 4, (1, 120), generator=torch.Generator().manual_seed(1))
    replan = torch.zeros(1, 120)
    replan[0, 10] = 1.0
    plan, _ = _plan(modes, replan_prob=replan)
    assert (plan.modes[0, :10] == modes[0, 0]).all()
    assert (plan.modes[0, 10 : 10 + CFG.hold] == modes[0, 10]).all()


def test_focus_takes_topk_of_closed_and_holds_logp():
    modes = torch.full((1, 200), FOCUS)
    plan, logp = _plan(modes)
    start = 128
    n = closed_segments(start, G)
    top = logp[0, start, :n].topk(CFG.focus_k).indices
    for t in range(start, start + CFG.hold):
        assert set(plan.focus_idx[0, t].tolist()) == set(top.tolist())
        assert torch.allclose(plan.focus_logp[0, t].sort().values, logp[0, start, top].sort().values)
    assert (plan.focus_idx[0, :16] == -1).all()  # no closed segment before t=15


def test_explore_rate():
    B, T = 2000, 640
    modes = torch.full((B, T), FOCUS)
    plan, logp = _plan(modes, seed=2, explore=True)
    swapped = eligible = 0
    for b in range(B):
        for start in range(CFG.hold, T, CFG.hold):  # every start after 0 has >= 4 closed segments
            n = closed_segments(start, G)
            top = set(logp[b, start, :n].topk(CFG.focus_k).indices.tolist())
            eligible += 1
            swapped += set(plan.focus_idx[b, start].tolist()) != top
    assert abs(swapped / eligible - CFG.explore_eps) <= 0.01


def test_stage_a_mix():
    g = torch.Generator().manual_seed(0)
    modes = sample_stage_a_modes(5000, 640, CFG, step_frac=0.5, gen=g)
    share = [(modes == m).float().mean().item() for m in (FULL, GLOBAL, FOCUS, LOCAL)]
    for got, want in zip(share, (0.4, 0.2, 0.2, 0.2)):
        assert abs(got - want) <= 0.01
    early = sample_stage_a_modes(500, 640, CFG, step_frac=0.01, gen=g)
    assert (early == FOCUS).sum() == 0 and abs((early == GLOBAL).float().mean().item() - 0.4) <= 0.02
    starts = modes[:, :: CFG.hold]
    assert (modes == starts.repeat_interleave(CFG.hold, dim=1)[:, :640]).all()  # one mode per span


def test_hold_plan_shorter_than_one_segment():
    modes = torch.full((2, G - 1), FOCUS)  # no segment closes, so there is nothing to focus on
    plan, _ = _plan(modes, explore=True)
    assert (plan.focus_idx == -1).all() and (plan.focus_logp == 0).all()
