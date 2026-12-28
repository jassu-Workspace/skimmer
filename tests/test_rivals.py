from dataclasses import replace

import pytest
import torch

from skimmer.config import FOCUS, FULL, GLOBAL, LOCAL, preset
from skimmer.model import SkimmerLM
from skimmer.planner import PlannerOut, segment_logp
from skimmer.rivals import make_plan

BASE = replace(preset("TINY", "L4"), segment=16, local=8, sinks=2, focus_k=2)
G = BASE.segment


def model_for(planner, **kw):
    torch.manual_seed(0)
    return SkimmerLM(replace(BASE, planner=planner, **kw)).eval()


def planner_out(B, T, gate, seed=0):
    """Planner outputs whose FULL-vs-LOCAL gate is `gate` (B, T); other logits are low."""
    g = torch.Generator().manual_seed(seed)
    logits = torch.full((B, T, 4), -5.0)
    logits[..., FULL], logits[..., LOCAL] = gate, 0.0
    return PlannerOut(logits, torch.randn(B, T, 8, generator=g), torch.full((B, T), -5.0))


def seg_logp(B, T, seed=0):
    g = torch.Generator().manual_seed(seed)
    return segment_logp(torch.randn(B, T, 8, generator=g), torch.randn(B, T // G, 8, generator=g), G)


def window_count(t):
    return min(t + 1, BASE.sinks + BASE.local)


def test_unknown_planner_rejected():
    with pytest.raises(ValueError, match="planner"):
        replace(BASE, planner="x")


def test_b3_full_reads_every_causal_key():
    m = model_for("b3_full")
    idx = torch.randint(0, 256, (2, 50))
    out = m(idx)
    assert torch.equal(out.stats["kv_count"], torch.arange(1, 51).expand(2, -1))
    forced = m(idx, modes=torch.full((2, 50), FULL)).logits
    assert torch.allclose(out.logits, forced, atol=1e-5)


def test_b3_local_reads_nothing():
    out = model_for("b3_local")(torch.randint(0, 256, (2, 50)))
    assert (out.stats["kv_count"] == 0).all()
    assert out.stats["mode_hist"].tolist() == [100, 0, 0, 0]


def test_b2_refreshes_every_32():
    B, T = 2, 600
    lp = seg_logp(B, T)
    plan = make_plan(planner_out(B, T, torch.zeros(B, T)), lp, replace(BASE, planner="b2"))
    assert (plan.modes == FOCUS).all()
    for t in range(T):
        start = 32 * (t // 32)
        assert torch.equal(plan.focus_idx[:, t], plan.focus_idx[:, start])
        n = (start + 1) // G
        for b in range(B):
            want = set(lp[b, start, :n].topk(min(BASE.focus_k, n)).indices.tolist()) if n else set()
            assert set(plan.focus_idx[b, t].tolist()) - {-1} == want


def test_b2_before_first_segment_is_window_only():
    out = model_for("b2")(torch.randint(0, 256, (1, 40)))
    assert out.stats["kv_count"][0, :G].tolist() == [window_count(t) for t in range(G)]


@pytest.mark.parametrize("name", ["b1", "two_mode"])
def test_two_mode_uses_only_local_and_full(name):
    out = model_for(name)(torch.randint(0, 256, (2, 70)))
    hist = out.stats["mode_hist"].tolist()
    assert hist[FOCUS] == hist[GLOBAL] == 0 and sum(hist) == 140


def test_b1_can_switch_every_token():
    B, T = 1, 128
    gate = torch.tensor([1.0, -1.0]).repeat(T // 2)[None]
    out = planner_out(B, T, gate)
    lp = seg_logp(B, T)
    b1 = make_plan(out, lp, replace(BASE, planner="b1")).modes[0]
    assert b1.tolist() == [FULL, LOCAL] * (T // 2)
    held = make_plan(out, lp, replace(BASE, planner="two_mode")).modes[0]
    assert (held == FULL).all()  # each 64-token span keeps the mode chosen at its start (t = 0, 64: FULL)


@pytest.mark.parametrize("budget", [0.0, 0.25, 1.0])
def test_b4_meets_budget(budget):
    B, T = 3, 80
    gate = torch.randn(B, T, generator=torch.Generator().manual_seed(1))
    plan = make_plan(planner_out(B, T, gate), seg_logp(B, T), replace(BASE, planner="b4", b4_budget=budget))
    assert ((plan.modes == FULL).sum(1) == round(budget * T)).all()
    assert ((plan.modes == FULL) | (plan.modes == FOCUS)).all() and (plan.focus_idx == -1).all()


def test_b4_window_rows_read_sinks_and_local():
    out = model_for("b4", b4_budget=0.25)(torch.randint(0, 256, (2, 60)))
    kv, t = out.stats["kv_count"], torch.arange(60)
    window = torch.tensor([window_count(i) for i in range(60)])
    assert ((kv == window) | (kv == t + 1)).all()  # window-only, or FULL
    assert (((kv == t + 1) & (t >= BASE.sinks + BASE.local)).sum(1) >= 5).all()  # 15 FULL rows, most past the window


def _attention_target(q, k, rows):
    """Full causal attention mass per closed segment, heads averaged, by an explicit loop."""
    B, D = q.shape[0], q.shape[-1]
    out = []
    for r in rows.tolist():
        s = torch.einsum("bhd,bhtd->bht", q[:, :, r], k[:, :, : r + 1]) / D**0.5
        a = s.softmax(-1).mean(1)  # (B, r+1)
        n = (r + 1) // G
        mass = a[:, : n * G].reshape(B, n, G).sum(-1)
        out.append(mass / mass.sum(-1, keepdim=True))
    return out


def test_kl_zero_when_scores_match_target():
    from skimmer.planner import kl_segment_loss

    torch.manual_seed(0)
    B, H, T, D = 2, 2, 70, 8
    q, k = torch.randn(B, H, T, D), torch.randn(B, H, T, D)
    rows = torch.tensor([G - 1, 40, 69])
    lp = torch.full((B, T, T // G), torch.finfo(torch.float32).min)
    for r, tgt in zip(rows.tolist(), _attention_target(q, k, rows)):
        lp[:, r, : tgt.shape[1]] = tgt.log()
    assert kl_segment_loss(q, k, lp, G, rows).abs() < 1e-5
    lp[:, 40, 0] -= 1.0  # any other scores give a positive KL
    assert kl_segment_loss(q, k, lp, G, rows) > 1e-3


def test_kl_ablation_bias_off_keys_still_learn():
    m = model_for("skimmer", seg_kl=True, hold=8).train()  # rows 15, 23, ... with up to 4 closed segments
    idx = torch.randint(0, 256, (2, 70))
    base = model_for("skimmer", hold=8).train()
    base.load_state_dict(m.state_dict())
    out = m(idx, modes=torch.full((2, 70), FOCUS))
    assert out.aux_loss > base(idx, modes=torch.full((2, 70), FOCUS)).aux_loss  # the KL term is added
    out.aux_loss.backward()
    assert m.planner.mlp[-1].weight.grad.abs().sum() > 0  # KL reaches the planner query
    m.zero_grad()
    ce = torch.nn.functional.cross_entropy(m(idx, modes=torch.full((2, 70), FOCUS)).logits.flatten(0, 1), idx.flatten())
    ce.backward()
    g = m.planner.mlp[-1].weight.grad  # bias off: the LM loss has no path to the segment query
    assert g is None or g[4 : 4 + m.planner.q_dim].abs().sum() == 0
