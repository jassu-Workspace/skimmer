import torch

from skimmer.config import preset
from skimmer.layers.pkm import ProductKeyMemory
from skimmer.model import SkimmerLM


def test_topk_exact():
    torch.manual_seed(0)
    mem = ProductKeyMemory(16, n_sub_keys=8, topk=32)  # 64 slots
    x = torch.randn(5, 16)
    idx, scores = mem.select(x)
    q1, q2 = mem.query(x).chunk(2, dim=-1)
    full = (q1 @ mem.keys1.T)[:, :, None] + (q2 @ mem.keys2.T)[:, None, :]  # (5, 8, 8) score of every slot
    brute = full.reshape(5, 64).topk(32, dim=-1)
    assert torch.equal(idx.sort(-1).values, brute.indices.sort(-1).values)
    assert torch.allclose(scores.sort(-1).values, brute.values.sort(-1).values, atol=1e-5)


def test_output_shape():
    mem = ProductKeyMemory(16, n_sub_keys=8, topk=4)
    assert mem(torch.randn(2, 3, 16)).shape == (2, 3, 16)


def test_sparse_grad():
    torch.manual_seed(0)
    mem = ProductKeyMemory(16, n_sub_keys=8, topk=4)
    mem(torch.randn(1, 1, 16)).sum().backward()
    touched = (mem.values.weight.grad.abs().sum(-1) > 0).sum().item()
    assert touched == 4


def test_shared_table():
    cfg = preset("TINY", "L3")
    model = SkimmerLM(cfg)
    blocks = [blk for g in model.groups for blk in g]
    mems = [blocks[i].ffn for i in cfg.pkm_blocks]
    assert all(m is model.pkm for m in mems) and model.pkm.is_pkm


def test_no_future_leak_and_decode():
    torch.manual_seed(0)
    model = SkimmerLM(preset("TINY", "L3")).eval()
    idx = torch.randint(0, 256, (2, 30))
    idx2 = idx.clone()
    idx2[:, 20:] = torch.randint(0, 256, (2, 10))
    full = model(idx).logits
    assert torch.allclose(full[:, :20], model(idx2).logits[:, :20], atol=1e-5)
    state = model.init_state(2, max_len=64)
    steps = []
    for t in range(30):
        logits, state = model.step(idx[:, t], state)
        steps.append(logits)
    assert torch.allclose(torch.stack(steps, dim=1), full, atol=1e-4)


def test_loss_falls():
    torch.manual_seed(0)
    model = SkimmerLM(preset("TINY", "L3"))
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


def test_forward_under_autocast():
    pkm = ProductKeyMemory(16, n_sub_keys=8, topk=4)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = pkm(torch.randn(2, 5, 16))
    assert y.float().isfinite().all()
