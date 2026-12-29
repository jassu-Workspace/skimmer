from dataclasses import replace

import torch

import skimmer.layers.attention as attn_mod
from skimmer.config import FOCUS, FULL, GLOBAL, LOCAL, preset
from skimmer.counters import kv_tokens
from skimmer.layers.attention import Attention, KVCache, build_planned_mask, planned_keys
from skimmer.planner import closed_segments

CFG = replace(preset("TINY", "L4"), segment=16, local=8, sinks=2, focus_k=2)
G = CFG.segment


def random_plan(B, T, seed=0, modes=None):
    g = torch.Generator().manual_seed(seed)
    if modes is None:
        modes = torch.randint(0, 4, (B, T), generator=g)
    focus_idx = torch.full((B, T, CFG.focus_k), -1, dtype=torch.long)
    for b in range(B):
        for t in range(T):
            n = closed_segments(t, G)
            k = min(CFG.focus_k, n)
            if k and modes[b, t] == FOCUS:
                focus_idx[b, t, :k] = torch.randperm(n, generator=g)[:k]
    focus_logp = -torch.rand(B, T, CFG.focus_k, generator=g) * 3
    return modes, focus_idx, focus_logp


def parallel_mask(T, modes, focus_idx, focus_logp, dtype=torch.float32):
    return build_planned_mask(torch.arange(T), T, modes, focus_idx, focus_logp, T // G, CFG, dtype)


def run(attn, x, modes, focus_idx, focus_logp):
    mask, _ = parallel_mask(x.shape[1], modes, focus_idx, focus_logp, x.dtype)
    return attn(x, attn_mask=mask, local_rows=modes == LOCAL)


def test_counts_match_counters():
    B, T = 2, 70
    modes, fi, fl = random_plan(B, T)
    _, count = parallel_mask(T, modes, fi, fl)
    for b in range(B):
        for t in range(T):
            segs = [j for j in fi[b, t].tolist() if j >= 0]
            expected = kv_tokens(int(modes[b, t]), t, closed_segments(t, G), segs, CFG)
            assert count[b, t].item() == expected, (b, t)


def test_focus_reads_only_planned_parallel():
    torch.manual_seed(0)
    attn = Attention(CFG, use_rope=False, planned=True)
    B, T, t = 1, 70, 60
    modes = torch.full((B, T), FULL)
    modes[0, t] = FOCUS
    _, fi, fl = random_plan(B, T, modes=modes)
    fi[0, t] = torch.tensor([1, -1])  # read only segment 1 (positions 16..31) besides sinks and the local window
    x = torch.randn(B, T, CFG.d_model)
    allowed = set(range(CFG.sinks)) | set(range(t - CFG.local + 1, t + 1)) | set(range(16, 32))
    x2 = x.clone()
    for s in range(t):
        if s not in allowed:
            x2[0, s] = torch.randn(CFG.d_model)
    assert torch.allclose(run(attn, x, modes, fi, fl)[0, t], run(attn, x2, modes, fi, fl)[0, t], atol=1e-5)


def test_local_launches_no_attention(monkeypatch):
    attn = Attention(CFG, use_rope=False, planned=True)
    calls = []
    real = attn_mod.F.scaled_dot_product_attention
    monkeypatch.setattr(attn_mod.F, "scaled_dot_product_attention", lambda *a, **k: calls.append(1) or real(*a, **k))
    cache = KVCache.empty(1, CFG, max_len=8)
    y = attn.step(torch.randn(1, 1, CFG.d_model), cache, skip=True)
    assert calls == [] and cache.length == 1 and torch.count_nonzero(y) == 0


def test_no_closed_segments():
    torch.manual_seed(0)
    attn = Attention(CFG, use_rope=False, planned=True)
    T = 15  # no segment of 16 is closed yet
    for mode in (FOCUS, GLOBAL):
        modes = torch.full((1, T), mode)
        _, fi, fl = random_plan(1, T, modes=modes)
        _, count = parallel_mask(T, modes, fi, fl)
        window = [len(set(range(min(CFG.sinks, t + 1))) | set(range(max(0, t - CFG.local + 1), t + 1))) for t in range(T)]
        assert count[0].tolist() == window
        assert run(attn, torch.randn(1, T, CFG.d_model), modes, fi, fl).isfinite().all()


def test_bf16_no_nan():
    torch.manual_seed(0)
    attn = Attention(CFG, use_rope=False, planned=True).to(torch.bfloat16)
    B, T = 2, 70
    modes, fi, fl = random_plan(B, T)
    mask, _ = parallel_mask(T, modes, fi, fl, torch.bfloat16)
    assert (mask > torch.finfo(torch.bfloat16).min).any(-1).all()  # every row has an allowed key
    x = torch.randn(B, T, CFG.d_model, dtype=torch.bfloat16)
    assert run(attn, x, modes, fi, fl).isfinite().all()


def test_short_sequence_equivalence():
    torch.manual_seed(0)
    cfg = replace(CFG, local=128, sinks=4, segment=256)  # T < 132 and no closed segment: window covers all
    attn = Attention(cfg, use_rope=False, planned=True)
    T = 40
    x = torch.randn(1, T, cfg.d_model)
    outs = []
    for mode in (FOCUS, GLOBAL, FULL):
        modes = torch.full((1, T), mode)
        fi = torch.full((1, T, cfg.focus_k), -1)
        mask, _ = build_planned_mask(
            torch.arange(T), T, modes, fi, torch.zeros(1, T, cfg.focus_k), T // cfg.segment, cfg, x.dtype
        )
        outs.append(attn(x, attn_mask=mask, local_rows=modes == LOCAL))
    assert torch.allclose(outs[0], outs[2], atol=1e-5) and torch.allclose(outs[1], outs[2], atol=1e-5)


def test_bias_applied():
    torch.manual_seed(0)
    attn = Attention(CFG, use_rope=False, planned=True)
    B, T, t = 1, 50, 45
    modes = torch.full((B, T), FULL)
    modes[0, t] = FOCUS
    fi = torch.full((B, T, CFG.focus_k), -1)
    fi[0, t] = torch.tensor([0, -1])
    fl = torch.zeros(B, T, CFG.focus_k)
    fl[0, t, 0] = -1.5
    x = torch.randn(B, T, CFG.d_model)
    y = run(attn, x, modes, fi, fl)[0, t]
    q, k, v = attn._qkv(x, torch.arange(T))
    window = set(range(CFG.sinks)) | set(range(t - CFG.local + 1, t + 1))
    keys = sorted(window | set(range(16)))
    bias = torch.tensor([0.0 if s in window else -1.5 for s in keys])
    rep = attn.h // attn.hkv
    heads = []
    for h in range(attn.h):
        kh, vh = k[0, h // rep, keys], v[0, h // rep, keys]
        w = torch.softmax(q[0, h, t] @ kh.T / attn.d**0.5 + bias, dim=-1)
        heads.append(w @ vh)
    expected = attn.o(torch.cat(heads))
    assert torch.allclose(y, expected, atol=1e-5)


def test_decode_step_matches_parallel_with_plan():
    torch.manual_seed(0)
    attn = Attention(CFG, use_rope=False, planned=True)
    B, T = 2, 70
    modes, fi, fl = random_plan(B, T, seed=3)
    x = torch.randn(B, T, CFG.d_model)
    full = run(attn, x, modes, fi, fl)
    cache = KVCache.empty(B, CFG, max_len=T)
    for t in range(T):
        mask, _ = build_planned_mask(torch.tensor([t]), t + 1, modes[:, t : t + 1], fi[:, t : t + 1], fl[:, t : t + 1],
                                     (t + 1) // G, CFG, x.dtype)
        y = attn.step(x[:, t : t + 1], cache, attn_mask=mask, local_rows=modes[:, t] == LOCAL)
        assert torch.allclose(y[:, 0], full[:, t], atol=1e-4), t


def _old_mask(T, modes, focus_idx, focus_logp):
    """The first version of build_planned_mask (dense (B, Tq, k, n_keys) hit tensor), kept as the reference."""
    t = torch.arange(T)[:, None]
    s = torch.arange(T)[None, :]
    causal = s <= t
    window = causal & ((s < CFG.sinks) | (s > t - CFG.local))
    closed = (t + 1) // G
    used = focus_idx >= 0
    hit = (focus_idx[..., None] == (s // G)[:, None]) & used[..., None]
    chosen = hit.any(2)
    m = modes[..., None]
    is_focus, is_global = m == FOCUS, m == GLOBAL
    tokens = torch.where(m == FULL, causal, torch.where(is_focus | is_global, window | (is_focus & chosen), s == t))
    bias = torch.where(is_focus & chosen & ~window, (hit * focus_logp[..., None]).sum(2), 0.0)
    summaries = is_global & (torch.arange(T // G)[None, :] < closed)
    allowed = torch.cat((tokens, summaries), dim=-1)
    bias = torch.cat((bias, bias.new_zeros(*bias.shape[:2], T // G)), dim=-1)
    mask = torch.where(allowed, bias, torch.finfo(torch.float32).min)[:, None]
    return mask, torch.where(modes == LOCAL, 0, allowed.sum(-1))


def test_mask_matches_dense_reference():
    B, T = 3, 75
    modes, focus_idx, focus_logp = random_plan(B, T, seed=7)
    focus_logp = focus_logp.masked_fill(focus_idx < 0, 0.0).requires_grad_()
    mask, count = parallel_mask(T, modes, focus_idx, focus_logp)
    ref_mask, ref_count = _old_mask(T, modes, focus_idx, focus_logp.detach())
    assert torch.equal(count, ref_count)
    assert torch.allclose(mask, ref_mask)
    mask.clamp(min=-10).sum().backward()  # the LM loss trains p_seg through this bias
    assert focus_logp.grad is not None and focus_logp.grad.abs().sum() > 0


def test_mask_follows_query_dtype_under_autocast(monkeypatch):
    from skimmer.model import SkimmerLM

    seen = []
    real = torch.nn.functional.scaled_dot_product_attention

    def spy(q, k, v, attn_mask=None, **kw):
        seen.append((q.dtype, None if attn_mask is None else attn_mask.dtype))
        return real(q, k, v, attn_mask=attn_mask, **kw)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", spy)
    model = SkimmerLM(replace(preset("TINY", "L4"), segment=16, local=8, sinks=2, hold=8, focus_k=2)).eval()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(torch.randint(0, 256, (1, 40)))
    assert seen and all(m is None or m == q for q, m in seen)
    assert out.logits.float().isfinite().all()


def test_cached_summaries_match_index():
    torch.manual_seed(0)
    attn = Attention(CFG, use_rope=False, planned=True)
    cache = KVCache.empty(2, CFG, max_len=70)
    x = torch.randn(2, 70, CFG.d_model)
    with torch.no_grad():
        for t in range(70):
            attn.step(x[:, t : t + 1], cache, skip=True)
        sk, sv = attn.seg_index(cache.k[:, :, :70], cache.v[:, :, :70])
    assert cache.n_sum == 70 // G
    assert torch.allclose(cache.sk[:, :, : cache.n_sum], sk, atol=1e-6)
    assert torch.allclose(cache.sv[:, :, : cache.n_sum], sv, atol=1e-6)


def test_planned_keys_match_mask():
    B, T = 2, 70
    modes, fi, fl = random_plan(B, T, seed=4)
    modes = modes.clamp(max=GLOBAL)  # no FULL rows
    low = torch.finfo(torch.float32).min
    for t in range(T):
        n_sum = (t + 1) // G
        mask, _ = build_planned_mask(torch.tensor([t]), t + 1, modes[:, t : t + 1], fi[:, t : t + 1],
                                     fl[:, t : t + 1], n_sum, CFG, torch.float32)
        pos, bias = planned_keys(t, modes[:, t], fi[:, t], fl[:, t], n_sum, CFG)
        dense = torch.full((B, t + 1 + n_sum), low)
        tok = bias[:, : pos.shape[1]]
        for b in range(B):
            ok = tok[b] > low
            dense[b, pos[b, ok]] = tok[b, ok]
            dense[b, t + 1 :] = bias[b, pos.shape[1] :]
        assert torch.equal(dense, mask[:, 0, 0]), t


def test_bias_only_grad_gives_sdpa_a_grad_query(monkeypatch):
    """Stage B: only the FOCUS bias needs a gradient. PyTorch's efficient CUDA SDPA keeps its LSE only when q, k or v
    need one, and its bias backward then fails ("LSE is not correctly aligned"), so q must need one too."""
    seen, real = [], torch.nn.functional.scaled_dot_product_attention

    def spy(q, k, v, **kw):
        seen.append(q.requires_grad)
        return real(q, k, v, **kw)

    monkeypatch.setattr(attn_mod.F, "scaled_dot_product_attention", spy)
    cfg = preset("TINY", "L4")
    layer = Attention(cfg, use_rope=False, planned=True).requires_grad_(False)
    x = torch.randn(1, 16, cfg.d_model)
    bias = torch.zeros(1, 1, 16, 16, requires_grad=True)
    mask = torch.where(torch.ones(16, 16, dtype=torch.bool).tril(), bias, torch.finfo(torch.float32).min)
    layer(x, attn_mask=mask).sum().backward()
    assert seen == [True] and bias.grad is not None
