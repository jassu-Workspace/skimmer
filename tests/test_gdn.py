import pytest
import torch
import torch.nn.functional as F

from skimmer.config import preset
from skimmer.layers import gdn
from skimmer.layers.gdn import GatedDeltaNet, gdn_chunked, gdn_recurrent

CFG = preset("TINY", "L1")


def _inputs(B=2, H=3, T=50, K=8, V=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, H, T, K, generator=g)
    k = F.normalize(torch.randn(B, H, T, K, generator=g), dim=-1)
    v = torch.randn(B, H, T, V, generator=g)
    gate = F.logsigmoid(torch.randn(B, H, T, generator=g))
    beta = torch.rand(B, H, T, generator=g)
    return q, k, v, gate, beta


@pytest.mark.parametrize("T", [1, 63, 64, 65, 200])
def test_chunk_equals_recurrent(T):
    q, k, v, gate, beta = _inputs(T=T)
    o_r, s_r = gdn_recurrent(q, k, v, gate, beta)
    o_c, s_c = gdn_chunked(q, k, v, gate, beta, chunk=64)
    assert o_c.shape == o_r.shape
    assert torch.allclose(o_c, o_r, atol=1e-4)
    assert torch.allclose(s_c, s_r, atol=1e-4)


def test_recurrent_matches_delta_rule_definition():
    # S_t = a_t S_{t-1} (I - b_t k_t k_t^T) + b_t v_t k_t^T,  o_t = S_t q_t / sqrt(K)   (S is V x K here)
    q, k, v, gate, beta = _inputs(B=1, H=1, T=6, K=4, V=3)
    S = torch.zeros(3, 4)
    expected = []
    for t in range(6):
        a, b, kt = gate[0, 0, t].exp(), beta[0, 0, t], k[0, 0, t]
        S = a * S @ (torch.eye(4) - b * torch.outer(kt, kt)) + b * torch.outer(v[0, 0, t], kt)
        expected.append(S @ q[0, 0, t] / 2.0)
    o, _ = gdn_recurrent(q, k, v, gate, beta)
    assert torch.allclose(o[0, 0], torch.stack(expected), atol=1e-5)


def test_layer_no_future_leak():
    torch.manual_seed(0)
    layer = GatedDeltaNet(CFG)
    x = torch.randn(2, 30, CFG.d_model)
    x2 = x.clone()
    x2[:, 17:] = torch.randn_like(x2[:, 17:])
    assert torch.allclose(layer(x)[:, :17], layer(x2)[:, :17], atol=1e-5)


def test_layer_step_equals_parallel():
    torch.manual_seed(0)
    layer = GatedDeltaNet(CFG)
    x = torch.randn(2, 70, CFG.d_model)
    full = layer(x)
    state, ys = None, []
    for t in range(70):
        y, state = layer.step(x[:, t : t + 1], state)
        ys.append(y)
    assert torch.allclose(torch.cat(ys, dim=1), full, atol=1e-4)


def test_layer_chunk_equals_recurrent_mode():
    torch.manual_seed(0)
    layer = GatedDeltaNet(CFG)
    x = torch.randn(1, 90, CFG.d_model)
    assert torch.allclose(layer(x, mode="chunk"), layer(x, mode="recurrent"), atol=1e-4)


def test_state_size_constant():
    torch.manual_seed(0)
    layer = GatedDeltaNet(CFG)
    shapes = set()
    state = None
    for t in range(40):
        _, state = layer.step(torch.randn(1, 1, CFG.d_model), state)
        shapes.add(tuple(state.S.shape))
    assert len(shapes) == 1


def _bthd(x):
    return x.transpose(1, 2)


def _fakes(calls):
    """fla-layout (B, T, H, D) kernels built from our reference: prove the transposes and argument order."""

    def chunk(q, k, v, g, beta, initial_state=None, output_final_state=False):
        calls.append("chunk")
        o, s = gdn_chunked(_bthd(q), _bthd(k), _bthd(v), g.transpose(1, 2), beta.transpose(1, 2), initial_state=initial_state)
        return _bthd(o), (s if output_final_state else None)

    def rec(q, k, v, g=None, gk=None, gv=None, beta=None, initial_state=None, output_final_state=False):
        # fla 0.6.2 fused_recurrent order: a 5th positional argument lands in gk, the per-channel gate
        assert gk is None and gv is None and beta is not None
        calls.append("rec")
        assert q.dtype == g.dtype == initial_state.dtype == torch.float32
        o, s = gdn_recurrent(_bthd(q), _bthd(k), _bthd(v), g.transpose(1, 2), beta.transpose(1, 2), initial_state)
        return _bthd(o), s

    return chunk, rec


def test_kernel_path_matches_reference(monkeypatch):
    torch.manual_seed(0)
    layer = GatedDeltaNet(CFG).eval()
    x = torch.randn(2, 40, CFG.d_model)
    with torch.no_grad():
        ref = layer(x)
        st, ref_steps = None, []
        for t in range(40):
            y, st = layer.step(x[:, t : t + 1], st)
            ref_steps.append(y)
        calls = []
        monkeypatch.setattr(gdn, "_kernels", lambda: _fakes(calls))
        monkeypatch.setattr(gdn, "_use_kernels", lambda x: True)
        assert torch.allclose(layer(x), ref, atol=1e-5)
        st, steps = None, []
        for t in range(40):
            y, st = layer.step(x[:, t : t + 1], st)
            steps.append(y)
    assert torch.allclose(torch.cat(steps, 1), torch.cat(ref_steps, 1), atol=1e-5)
    assert calls.count("chunk") == 1 and calls.count("rec") == 40


def test_no_kernels_on_cpu():
    assert not gdn._use_kernels(torch.zeros(1))


def test_kernel_chunk_keeps_gate_fp32_under_autocast(monkeypatch):
    seen = {}

    def chunk(q, k, v, g, beta, initial_state=None, output_final_state=False):
        seen.update(q=q.dtype, g=g.dtype)
        return torch.zeros_like(v), None

    monkeypatch.setattr(gdn, "_kernels", lambda: (chunk, None))
    monkeypatch.setattr(gdn, "_use_kernels", lambda x: True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        GatedDeltaNet(CFG)(torch.randn(1, 8, CFG.d_model))
    assert seen == {"q": torch.bfloat16, "g": torch.float32}  # the T4 needs g in fp32
