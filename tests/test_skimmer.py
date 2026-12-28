from dataclasses import replace

import pytest
import torch

from skimmer.config import FOCUS, FULL, GLOBAL, LOCAL, preset
from skimmer.model import SkimmerLM
from skimmer.planner import Plan, closed_segments, sample_stage_a_modes

CFG = replace(preset("TINY", "L4"), segment=16, local=8, sinks=2, hold=8, focus_k=2)
G, T = CFG.segment, 60


def random_plan(B, seed=0):
    g = torch.Generator().manual_seed(seed)
    modes = torch.randint(0, 4, (B, T), generator=g)
    idx = torch.full((B, T, CFG.focus_k), -1, dtype=torch.long)
    for b in range(B):
        for t in range(T):
            n = closed_segments(t, G)
            if modes[b, t] == FOCUS and n:
                k = min(CFG.focus_k, n)
                idx[b, t, :k] = torch.randperm(n, generator=g)[:k]
    return Plan(modes, idx, -torch.rand(B, T, CFG.focus_k, generator=g))


@pytest.mark.parametrize("mode", [LOCAL, FOCUS, GLOBAL, FULL, None])
def test_no_future_leak_all_modes(mode):
    torch.manual_seed(0)
    model = SkimmerLM(CFG).eval()
    idx = torch.randint(0, 256, (2, T))
    idx2 = idx.clone()
    idx2[:, 41:] = torch.randint(0, 256, (2, T - 41))
    modes = None if mode is None else torch.full((2, T), mode)
    a, b = model(idx, modes=modes).logits, model(idx2, modes=modes).logits
    assert torch.allclose(a[:, :41], b[:, :41], atol=1e-5)


def test_decode_equals_parallel_fixed_plan():
    torch.manual_seed(0)
    model = SkimmerLM(CFG).eval()
    idx = torch.randint(0, 256, (2, T))
    plan = random_plan(2)
    full = model(idx, plan=plan).logits
    state = model.init_state(2, max_len=T)
    steps = []
    for t in range(T):
        logits, state = model.step(idx[:, t], state, plan=plan)
        steps.append(logits)
    assert torch.allclose(torch.stack(steps, dim=1), full, atol=1e-4)


def test_mixed_modes_per_row():
    torch.manual_seed(0)
    model = SkimmerLM(CFG).eval()
    idx = torch.randint(0, 256, (2, T))
    plan = random_plan(2, seed=5)
    both = model(idx, plan=plan).logits
    for b in range(2):
        row = Plan(plan.modes[b : b + 1], plan.focus_idx[b : b + 1], plan.focus_logp[b : b + 1])
        assert torch.allclose(model(idx[b : b + 1], plan=row).logits, both[b : b + 1], atol=1e-5)


def test_planner_input_is_pre_attention():
    torch.manual_seed(0)
    model = SkimmerLM(CFG).eval()
    idx = torch.randint(0, 256, (1, T))
    before = model.planner_out(idx)
    with torch.no_grad():
        for g in model.groups:
            for blk in g:
                if blk.kind != "gdn":
                    for p in blk.mixer.parameters():
                        p.add_(torch.randn_like(p))
    after = model.planner_out(idx)
    for a, b in ((before.mode_logits, after.mode_logits), (before.query, after.query)):
        assert torch.equal(a, b)


def test_stats_report_kv_and_modes():
    torch.manual_seed(0)
    model = SkimmerLM(CFG).eval()
    out = model(torch.randint(0, 256, (2, T)), modes=torch.full((2, T), LOCAL))
    assert out.stats["kv_count"].sum() == 0
    assert out.stats["mode_hist"].tolist() == [2 * T, 0, 0, 0]


def test_loss_falls_stage_a():
    torch.manual_seed(0)
    model = SkimmerLM(CFG)
    g = torch.Generator().manual_seed(0)
    idx = torch.randint(0, 256, (2, 65))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    for step in range(60):
        modes = sample_stage_a_modes(2, 64, CFG, step_frac=step / 60, gen=g)
        loss = model.loss(idx[:, :-1], idx[:, 1:], modes=modes, explore=True)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] <= 0.5 * losses[0]


def test_forward_returns_the_plan_it_used():
    torch.manual_seed(0)
    model = SkimmerLM(CFG).eval()
    idx = torch.randint(0, 256, (2, T))
    out = model(idx)
    plan = out.stats["plan"]
    assert plan.modes.shape == (2, T)
    assert torch.allclose(model(idx, plan=plan).logits, out.logits, atol=1e-5)


def test_decode_gather_path_equals_parallel(monkeypatch):
    torch.manual_seed(0)
    model = SkimmerLM(CFG).eval()
    idx = torch.randint(0, 256, (2, T))
    p = random_plan(2, seed=7)
    plan = Plan(p.modes.clamp(max=GLOBAL), p.focus_idx, p.focus_logp)  # no FULL
    full = model(idx, plan=plan).logits

    def no_mask(*a, **k):
        raise AssertionError("mask path used without a FULL row")

    monkeypatch.setattr("skimmer.model.build_planned_mask", no_mask)
    state = model.init_state(2, max_len=T)
    steps = [model.step(idx[:, t], state, plan=plan)[0] for t in range(T)]
    assert torch.allclose(torch.stack(steps, dim=1), full, atol=1e-4)


def test_online_decode_equals_parallel():
    torch.manual_seed(0)
    # float64: PKM and MoE top-k picks sit ~1e-5 from a tie, which float32 rounding flips on some CI CPUs
    model = SkimmerLM(CFG).double().eval()
    with torch.no_grad():
        model.planner.mlp[2].weight.mul_(20)  # spread mode and replan logits so several modes occur
    idx = torch.randint(0, 256, (2, T))
    with torch.no_grad():
        out = model(idx)
    plan = out.stats["plan"]
    assert plan.modes.unique().numel() >= 2
    state = model.init_state(2, max_len=T)
    steps = []
    for t in range(T):
        logits, state = model.step(idx[:, t], state)
        assert torch.equal(state.mode, plan.modes[:, t]), t
        assert torch.equal(state.focus_idx, plan.focus_idx[:, t]), t
        steps.append(logits)
    diff = (torch.stack(steps, dim=1) - out.logits).abs().amax((0, 2))  # per position, so a CI failure says where
    assert diff.max() < 1e-4, (diff.max().item(), int(diff.argmax()))
