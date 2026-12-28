import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from skimmer.config import count_params, preset
from skimmer.counters import flops_forward
from skimmer.model import SkimmerLM

ARCHS = ["L0", "L1"]


@pytest.mark.parametrize("arch", ARCHS)
def test_no_future_leak(arch):
    torch.manual_seed(0)
    model = SkimmerLM(preset("TINY", arch)).eval()
    idx = torch.randint(0, 256, (2, 40))
    idx2 = idx.clone()
    idx2[:, 25:] = torch.randint(0, 256, (2, 15))
    assert torch.allclose(model(idx).logits[:, :25], model(idx2).logits[:, :25], atol=1e-5)


@pytest.mark.parametrize("arch", ARCHS)
def test_decode_equals_parallel(arch):
    torch.manual_seed(0)
    model = SkimmerLM(preset("TINY", arch)).eval()
    idx = torch.randint(0, 256, (2, 30))
    full = model(idx).logits
    state = model.init_state(2, max_len=64)
    steps = []
    for t in range(30):
        logits, state = model.step(idx[:, t], state)
        steps.append(logits)
    assert torch.allclose(torch.stack(steps, dim=1), full, atol=1e-4)


def test_tied_embeddings():
    model = SkimmerLM(preset("TINY", "L1"))
    assert model.lm_head.weight is model.embed.weight


@pytest.mark.parametrize("arch", ARCHS)
def test_loss_falls(arch):
    torch.manual_seed(0)
    model = SkimmerLM(preset("TINY", arch))
    idx = torch.randint(0, 256, (2, 65))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(60):
        loss = model.loss(idx[:, :-1], idx[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] <= 0.5 * losses[0]


def test_s_is_about_40m():
    assert 36e6 <= count_params(SkimmerLM(preset("S", "L0"))) <= 44e6


def test_xs_is_about_5m():
    assert 4e6 <= count_params(SkimmerLM(preset("XS", "L0"))) <= 6.5e6


def test_flops_match_counter():
    cfg = preset("TINY", "L0")
    model = SkimmerLM(cfg).eval()
    idx = torch.randint(0, 256, (1, 32))
    with FlopCounterMode(display=False) as fc:
        model(idx)
    measured = fc.get_total_flops()
    assert abs(flops_forward(cfg, 32) - measured) <= 0.05 * measured
