import torch

from skimmer.planner import SegmentIndex, closed_segments


def test_partial_segment_excluded():
    torch.manual_seed(0)
    idx = SegmentIndex(n_kv_heads=2, head_dim=8, G=256)
    k, v = torch.randn(1, 2, 600, 8), torch.randn(1, 2, 600, 8)
    sk, sv = idx(k, v)
    assert sk.shape == (1, 2, 2, 8) and sv.shape == (1, 2, 2, 8)
    k2, v2 = k.clone(), v.clone()
    k2[:, :, 512:], v2[:, :, 512:] = torch.randn(1, 2, 88, 8), torch.randn(1, 2, 88, 8)
    sk2, sv2 = idx(k2, v2)
    assert torch.equal(sk, sk2) and torch.equal(sv, sv2)


def test_summary_is_pooled_definition():
    torch.manual_seed(0)
    G, D = 4, 8
    idx = SegmentIndex(n_kv_heads=2, head_dim=D, G=G)
    k, v = torch.randn(1, 2, 12, D), torch.randn(1, 2, 12, D)
    sk, sv = idx(k, v)
    for h in range(2):
        for j in range(3):
            ks, vs = k[0, h, j * G : (j + 1) * G], v[0, h, j * G : (j + 1) * G]
            a = torch.softmax(ks @ idx.query[h] / D**0.5, dim=0)
            assert torch.allclose(sk[0, h, j], a @ ks, atol=1e-6)
            assert torch.allclose(sv[0, h, j], a @ vs, atol=1e-6)


def test_closed_segments_rule():
    assert closed_segments(254, 256) == 0
    assert closed_segments(255, 256) == 1
    assert closed_segments(511, 256) == 2
