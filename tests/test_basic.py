import torch

from skimmer.layers.basic import RMSNorm, SwiGLU, apply_rope


def test_rmsnorm_unit_rms():
    x = torch.randn(3, 5, 32) * 7 + 2
    y = RMSNorm(32)(x)
    rms = y.pow(2).mean(-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-4)


def test_rope_relative():
    torch.manual_seed(0)
    q, k = torch.randn(1, 1, 1, 16), torch.randn(1, 1, 1, 16)

    def score(i, j):
        qi = apply_rope(q, torch.tensor([i]))
        kj = apply_rope(k, torch.tensor([j]))
        return (qi * kj).sum().item()

    assert abs(score(3, 1) - score(10, 8)) < 1e-4  # same offset, same score
    assert abs(score(3, 1) - score(3, 2)) > 1e-4  # different offset, different score


def test_rope_keeps_norm():
    x = torch.randn(2, 4, 9, 16)
    y = apply_rope(x, torch.arange(9))
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-4)


def test_swiglu_shape_nobias():
    m = SwiGLU(32, 96)
    assert m(torch.randn(2, 7, 32)).shape == (2, 7, 32)
    assert not any("bias" in n for n, _ in m.named_parameters())
