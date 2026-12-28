import pytest
import torch

from skimmer.config import preset
from skimmer.layers.attention import Attention, KVCache

CFG = preset("TINY", "L1")


@pytest.mark.parametrize("use_rope", [True, False])
def test_no_future_leak(use_rope):
    torch.manual_seed(0)
    attn = Attention(CFG, use_rope=use_rope)
    x = torch.randn(2, 20, CFG.d_model)
    x2 = x.clone()
    x2[:, 11:] = torch.randn_like(x2[:, 11:])
    assert torch.allclose(attn(x)[:, :11], attn(x2)[:, :11], atol=1e-5)


@pytest.mark.parametrize("use_rope", [True, False])
def test_decode_equals_parallel(use_rope):
    torch.manual_seed(0)
    attn = Attention(CFG, use_rope=use_rope)
    x = torch.randn(2, 17, CFG.d_model)
    full = attn(x)
    cache = KVCache.empty(2, CFG, max_len=32)
    steps = [attn.step(x[:, t : t + 1], cache) for t in range(17)]
    assert torch.allclose(torch.cat(steps, dim=1), full, atol=1e-4)
    assert cache.length == 17


def test_gqa_shapes():
    cfg = preset("S", "L0")  # 8 query heads, 4 kv heads
    attn = Attention(cfg, use_rope=True)
    assert attn(torch.randn(1, 5, cfg.d_model)).shape == (1, 5, cfg.d_model)
    assert attn.k.out_features == cfg.n_kv_heads * cfg.head_dim
