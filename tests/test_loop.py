from dataclasses import replace

import pytest
import torch

from skimmer.config import preset, run_order
from skimmer.model import SkimmerLM

CFG = replace(preset("TINY", "L2"), n_groups=3)  # physical groups [0, 1]; order [0, 1, 1]


def test_loop_physical_groups_and_order():
    model = SkimmerLM(CFG)
    assert len(model.groups) == CFG.n_groups - 1
    assert run_order(CFG) == [0, 1, 1]
    assert model.schedule() == [(0, 0), (1, 0), (1, 1)]


def test_loop_shares_weights():
    model = SkimmerLM(CFG)
    looped = model.groups[1]
    for blk in looped:
        assert len(blk.norms1) == 2  # the same block object serves both passes, so mixer and experts are shared


def test_loop_per_pass_norms_and_routers_distinct():
    model = SkimmerLM(CFG)
    blk = model.groups[1][0]
    assert blk.norms1[0] is not blk.norms1[1] and blk.norms2[0] is not blk.norms2[1]
    assert blk.ffn.routers[0] is not blk.ffn.routers[1]
    assert len(model.groups[0][0].norms1) == 1  # unlooped groups have one pass


def test_beta_init():
    assert abs(SkimmerLM(CFG).loop_beta.item() - 0.1) < 1e-7


def test_moe_aux_loss_reported():
    torch.manual_seed(0)
    out = SkimmerLM(CFG)(torch.randint(0, 256, (2, 16)))
    assert out.aux_loss.item() > 0


def test_no_future_leak():
    torch.manual_seed(0)
    model = SkimmerLM(CFG).eval()
    idx = torch.randint(0, 256, (2, 40))
    idx2 = idx.clone()
    idx2[:, 25:] = torch.randint(0, 256, (2, 15))
    assert torch.allclose(model(idx).logits[:, :25], model(idx2).logits[:, :25], atol=1e-5)


def test_decode_equals_parallel():
    torch.manual_seed(0)
    model = SkimmerLM(CFG).eval()
    idx = torch.randint(0, 256, (2, 30))
    full = model(idx).logits
    state = model.init_state(2, max_len=64)
    steps = []
    for t in range(30):
        logits, state = model.step(idx[:, t], state)
        steps.append(logits)
    assert torch.allclose(torch.stack(steps, dim=1), full, atol=1e-4)


@pytest.mark.parametrize("arch", ["L2"])
def test_loss_falls(arch):
    torch.manual_seed(0)
    model = SkimmerLM(CFG)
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
