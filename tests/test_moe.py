import torch
from torch.utils.flop_counter import FlopCounterMode

from skimmer.layers.moe import SkipMoE

D, E, DFF = 16, 4, 64


def _tokens(n_each=32):
    a, b = torch.zeros(D), torch.zeros(D)
    a[0], b[1] = 1.0, 1.0
    return torch.cat([a.expand(n_each, D), b.expand(n_each, D)])[None]  # (1, 2n, D)


def _forced(moe, rows):
    with torch.no_grad():
        moe.router.weight.zero_()
        for slot, vec in rows.items():
            moe.router.weight[slot] = vec


def _flops(moe, x):
    with FlopCounterMode(display=False) as fc:
        moe(x)
    return fc.get_total_flops()


def test_zero_slots_skip_compute():
    torch.manual_seed(0)
    moe = SkipMoE(D, E, DFF)
    x = _tokens()
    e0, e1 = torch.eye(D)[0], torch.eye(D)[1]
    # zero slots are 4..7. Type A picks (zero, zero); type B picks (zero, real) -> 25% of choices are real.
    _forced(moe, {4: 10 * (e0 + e1), 5: 9 * e0, 0: 9 * e1})
    _, _, stats = moe(x)
    assert stats["real_tokens"] == 32
    skip = _flops(moe, x)
    _forced(moe, {1: 10 * (e0 + e1), 2: 9 * e0, 0: 9 * e1})  # same pattern, all real experts
    _, _, stats_all = moe(x)
    assert stats_all["real_tokens"] == 128
    assert abs(skip / _flops(moe, x) - 0.25) <= 0.05


def test_balance_loss_uniform_equals_weight():
    moe = SkipMoE(D, E, DFF, balance_w=0.01)
    with torch.no_grad():
        moe.router.weight.zero_()  # every slot equally likely
    _, aux, _ = moe(torch.randn(1, 64, D))
    assert abs(aux.item() - 0.01) < 1e-6


def test_balance_loss_skewed_is_larger():
    moe = SkipMoE(D, E, DFF, balance_w=0.01)
    e0 = torch.eye(D)[0]
    _forced(moe, {0: 5 * e0, 1: 4 * e0})
    x = torch.zeros(1, 64, D)
    x[..., 0] = 1.0
    _, aux, _ = moe(x)
    assert aux.item() > 0.01 * 1.5


def test_top2_weights_sum():
    torch.manual_seed(0)
    moe = SkipMoE(D, E, DFF)
    idx, w = moe.route(torch.randn(50, D))
    assert idx.shape == (50, 2) and w.shape == (50, 2)
    assert torch.allclose(w.sum(-1), torch.ones(50), atol=1e-6)


def test_output_shape_and_grad():
    torch.manual_seed(0)
    moe = SkipMoE(D, E, DFF)
    x = torch.randn(2, 9, D, requires_grad=True)
    y, aux, _ = moe(x)
    assert y.shape == x.shape
    (y.sum() + aux).backward()
    assert x.grad is not None and moe.router.weight.grad is not None


def test_forward_under_autocast():
    moe = SkipMoE(D, E, DFF)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y, aux, _ = moe(torch.randn(1, 8, D))
    assert y.float().isfinite().all() and aux.isfinite()


def test_step_equals_forward():
    torch.manual_seed(0)
    moe = SkipMoE(D, E, DFF)
    x = torch.randn(3, D)
    with torch.no_grad():
        y, _, _ = moe(x[None])
        assert torch.allclose(moe.step(x), y[0], atol=1e-5)


def test_step_runs_no_nonzero():
    from torch.profiler import profile

    moe = SkipMoE(D, E, DFF)
    with torch.no_grad(), profile() as p:
        moe.step(torch.randn(1, D))
    assert not [e.name for e in p.events() if "nonzero" in e.name]


def test_parameter_count_unchanged():
    moe = SkipMoE(D, E, DFF)
    assert sum(t.numel() for t in moe.parameters()) == E * 3 * D * DFF + 2 * E * D
