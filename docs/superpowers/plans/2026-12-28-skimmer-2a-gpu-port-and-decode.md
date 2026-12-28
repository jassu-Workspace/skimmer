# Skimmer Phase 2a: GPU port and fast decode — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Skimmer train on the T4 with fla kernels under fp16, and make decode read only the planned KV with no per-expert host syncs, with the planner running inside `step`.

**Architecture:** Five CPU-testable code changes (autocast mask dtype, fla dispatch in GDN, sync-free Skip-MoE decode, cached segment summaries plus gathered planned attention, online planning in `step`), one profiler tool, and one Kaggle GPU notebook the author runs. Phase 2b (Stage B/C planner training and the XS go/no-go gate) is a separate plan written after this one lands.

**Tech Stack:** Python 3.12 (Kaggle 3.13), torch 2.11, flash-linear-attention + fla-core 0.6.2 (`--no-deps`), pytest, ruff.

**Spec:** [docs/specs/2026-12-28-hybrid-architecture-design.md](../../specs/2026-12-28-hybrid-architecture-design.md) §6.2 "Decoding"; master plan Phase 2 items 1, 2, 5.

## Global Constraints

- Mode ids: LOCAL=0, FOCUS=1, GLOBAL=2, FULL=3 (`skimmer.config`).
- fla needs `flash-linear-attention==0.6.2` and `fla-core==0.6.2`, both `--no-deps`. Kernels take `(q, k, v, g, beta)` in (B, T, H, D) layout; ours is (B, H, T, D).
- On the T4, the recurrent (decode) kernel runs in fp32: fp16 recurrent output is non-finite. The chunk kernel runs in the activation dtype (fp16 passed on the T4).
- Decode must match the parallel forward pass: every new decode path has an equality test against `model(idx)` within `atol=1e-4` (fp32, CPU).
- Weights keep fla's GDN names (`q_proj`, `k_proj`, `v_proj`, ...). No projection fusion (see ruling below).
- No new dependencies. No paper numbers come from this plan; the GPU notebook logs only checks and Phase 2 schedule inputs.
- Don't over-engineer: CUDA graphs are **not** in this plan (see ruling).

**Rulings made while planning** (copied to the ledger at execution start):
- Ruling: GDN q/k/v/g/a/b projection fusion is dropped — it breaks fla's weight names, which the risk table uses to check against fla-hub checkpoints; on the GPU the fused recurrent kernel removes most GDN ops — cost if wrong: CPU decode stays GDN-heavy (CPU speed is not a paper number).
- Ruling: CUDA graph capture moves to Phase 6 prep and is applied to L0 and L4 alike — a graph only for Skimmer would make the speed comparison unfair — cost if wrong: Phase 2 decode numbers include launch overhead for both models.
- Ruling: one host sync per decode step is allowed (reading the B mode/replan flags to pick the attention path) — removing it needs CUDA graphs over dynamic shapes — cost if wrong: ~tens of µs per token on the GPU, equal for every L4 variant.

## Review Focus

1. A batch whose rows hold different modes in one step (a FULL row next to a FOCUS row): the step must fall back to the mask path and still match the parallel pass per row. Pinned by the existing `test_decode_equals_parallel_fixed_plan` (random modes include FULL) and `test_mixed_modes_per_row`.
2. Early positions, before the sinks and the local window stop overlapping (t < sinks + local): gathered keys must not count a position twice. Pinned in Task 5 by `test_planned_keys_match_mask` over every t < 70 with sinks=2, local=8.
3. A FOCUS segment that overlaps the local window or the sinks: the overlap must be read once, with bias 0 (window), as the mask path does. Same test.
4. Online FOCUS before any segment has closed (t < G-1): no segment is read, only the window. Pinned in Task 6 by `test_online_decode_equals_parallel` (T=60, G=16).
5. Decode under fp16 autocast on the GPU: `finfo(float32).min` becomes `-inf` in fp16; every row keeps at least its own token, so softmax stays finite. Pinned by Task 1's dtype test plus the existing `test_bf16_no_nan`; GPU fp16 is checked in Task 8.

---

### Task 1: Planned masks follow the query dtype

The planned mask is built in the residual dtype (fp32) while SDPA under autocast sees fp16/bf16 q (ledger 1c note).

**Files:**
- Modify: `src/skimmer/layers/attention.py` (`Attention.forward`, `Attention.step`)
- Test: `tests/test_planned_attention.py`

**Interfaces:**
- Produces: `Attention.forward` and `Attention.step` pass `attn_mask.to(q.dtype)` to `F.scaled_dot_product_attention` (None stays None).

- [ ] **Step 1: Write the failing test**

```python
def test_mask_follows_query_dtype_under_autocast(monkeypatch):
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
```

- [ ] **Step 2: Run it to verify it fails**

Run: `.venv/bin/pytest -q tests/test_planned_attention.py::test_mask_follows_query_dtype_under_autocast`
Expected: FAIL — the recorded mask dtype is float32 while q is bfloat16 (or an SDPA dtype error).

- [ ] **Step 3: Cast the mask to `q.dtype` in both methods** — one line each, right before the SDPA call.

- [ ] **Step 4: Run the file**

Run: `.venv/bin/pytest -q tests/test_planned_attention.py tests/test_skimmer.py`
Expected: PASS.

- [ ] **Step 5: Commit** — `git commit -m "attention: planned mask follows the query dtype under autocast"`

---

### Task 2: fla kernels in GDN on CUDA

**Files:**
- Modify: `src/skimmer/layers/gdn.py`
- Test: `tests/test_gdn.py`

**Interfaces:**
- Produces: `_kernels() -> tuple[Callable, Callable] | None` (cached; `(chunk_gated_delta_rule, fused_recurrent_gated_delta_rule)` from `fla.ops.gated_delta_rule`, None on ImportError) and `_use_kernels(x: Tensor) -> bool` (`x.is_cuda and _kernels() is not None`).
- `GatedDeltaNet.forward(x, mode="chunk")`: when `_use_kernels(x)`, calls `chunk(q, k, v, g, beta)` with all five transposed to (B, T, H, ·) in q's dtype, and transposes the output back. `mode="recurrent"` always uses `gdn_recurrent`.
- `GatedDeltaNet.step`: when `_use_kernels(x_t)`, calls `fused_recurrent(q, k, v, g, beta, initial_state=S, output_final_state=True)` with all inputs and S in fp32, output cast back to x_t's dtype. State S stays (B, H, K, V) fp32.

- [ ] **Step 1: Write the failing test** — fake kernels in fla layout, built from our reference, prove the transposes and argument order.

```python
def _bthd(x):
    return x.transpose(1, 2)

def _fakes(calls):
    def chunk(q, k, v, g, beta, initial_state=None, output_final_state=False):
        calls.append("chunk")
        o, s = gdn_chunked(_bthd(q), _bthd(k), _bthd(v), g.transpose(1, 2), beta.transpose(1, 2), initial_state=initial_state)
        return _bthd(o), (s if output_final_state else None)
    def rec(q, k, v, g, beta, initial_state=None, output_final_state=False):
        calls.append("rec")
        assert q.dtype == g.dtype == initial_state.dtype == torch.float32
        o, s = gdn_recurrent(_bthd(q), _bthd(k), _bthd(v), g.transpose(1, 2), beta.transpose(1, 2), initial_state)
        return _bthd(o), s
    return chunk, rec

def test_kernel_path_matches_reference(monkeypatch):
    torch.manual_seed(0)
    layer = GatedDeltaNet(CFG).eval()
    x = torch.randn(2, 40, CFG.d_model)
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
```

(`CFG` is the file's existing config; import `skimmer.layers.gdn as gdn`.)

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/bin/pytest -q tests/test_gdn.py -k "kernel"`
Expected: FAIL — `module 'skimmer.layers.gdn' has no attribute '_kernels'`.

- [ ] **Step 3: Implement `_kernels`, `_use_kernels` and the two dispatches.** `functools.lru_cache` for `_kernels`; the step needs an fp32 zero state when `state is None`, as today.

- [ ] **Step 4: Run**

Run: `.venv/bin/pytest -q tests/test_gdn.py tests/test_model_l0_l1.py`
Expected: PASS.

- [ ] **Step 5: Commit** — `git commit -m "gdn: dispatch to fla chunk / fused recurrent kernels on CUDA"`

---

### Task 3: Skip-MoE with stacked experts and a sync-free decode step

Today one decode token runs 48 `nonzero` host syncs, one per expert per MoE layer.

**Files:**
- Modify: `src/skimmer/layers/moe.py`, `src/skimmer/model.py` (`Block.step` only)
- Test: `tests/test_moe.py`

**Interfaces:**
- Produces: `SkipMoE` holds `w_gate: Parameter (E, d_ff, d)`, `w_up: Parameter (E, d_ff, d)`, `w_down: Parameter (E, d, d_ff)` instead of `experts: ModuleList`. Each expert slice is initialized as `nn.Linear` would (`kaiming_uniform_(slice, a=math.sqrt(5))` per 2-D slice). Same parameter count as before.
- `SkipMoE.forward(x, pass_idx=0) -> (y, aux, stats)`: unchanged contract; the expert loop uses the slices.
- New `SkipMoE.step(x: Tensor, pass_idx: int = 0) -> Tensor`: x (..., d) with few tokens. Routes, gathers the k chosen slices by slot id (zero slots: clamp the id, then weight 0), and returns the weighted sum. No `nonzero`, no `.item()`.
- `Block.step` calls `self.ffn.step(h, p)` when the FFN is a `SkipMoE`.

- [ ] **Step 1: Write the failing tests**

```python
def test_step_equals_forward():
    torch.manual_seed(0)
    moe = SkipMoE(D, E, DFF)
    x = torch.randn(3, D)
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
```

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/pytest -q tests/test_moe.py`
Expected: FAIL — `'SkipMoE' object has no attribute 'step'`.

- [ ] **Step 3: Implement the stacked weights, `step`, and the `Block.step` call.**

- [ ] **Step 4: Run**

Run: `.venv/bin/pytest -q tests/test_moe.py tests/test_ladder.py tests/test_loop.py tests/test_skimmer.py`
Expected: PASS (ladder parameter matching is unchanged because the parameter count is unchanged).

- [ ] **Step 5: Commit** — `git commit -m "moe: stacked expert weights; sync-free decode step"`

---

### Task 4: Segment summaries cached during decode

**Files:**
- Modify: `src/skimmer/layers/attention.py` (`KVCache`, `Attention`)
- Test: `tests/test_planned_attention.py`

**Interfaces:**
- Produces: `KVCache` gains `sk: Tensor | None`, `sv: Tensor | None` (B, Hkv, max_len // cfg.segment, D) allocated by `KVCache.empty`, and `n_sum: int = 0`; method `add_summary(sk_t, sv_t)` with sk_t (B, Hkv, 1, D).
- `Attention.cache_step(x_t, cache) -> Tensor` (q of the new token): projects, appends K/V; for a planned layer, when `cache.length % G == 0`, summarizes the last G keys with `self.seg_index` and calls `add_summary`.
- `Attention.attend(q, cache, attn_mask=None, local_rows=None, skip=False, keys=None) -> Tensor`: today's attention part of `step`; extra mask columns read `cache.sk[:, :, :cache.n_sum]` instead of recomputing summaries. `keys` is added in Task 5.
- `Attention.step(...)` = `attend(cache_step(...), ...)`, same signature as today.

- [ ] **Step 1: Write the failing test**

```python
def test_cached_summaries_match_index():
    torch.manual_seed(0)
    attn = Attention(CFG, use_rope=False, planned=True)
    cache = KVCache.empty(2, CFG, max_len=70)
    x = torch.randn(2, 70, CFG.d_model)
    for t in range(70):
        attn.step(x[:, t : t + 1], cache, skip=True)
    sk, sv = attn.seg_index(cache.k[:, :, :70], cache.v[:, :, :70])
    assert cache.n_sum == 70 // G
    assert torch.allclose(cache.sk[:, :, : cache.n_sum], sk, atol=1e-6)
    assert torch.allclose(cache.sv[:, :, : cache.n_sum], sv, atol=1e-6)
```

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/bin/pytest -q tests/test_planned_attention.py::test_cached_summaries_match_index`
Expected: FAIL — `KVCache` has no attribute `n_sum`.

- [ ] **Step 3: Implement the summary buffers, `cache_step`, `attend` and the new `step`.**

- [ ] **Step 4: Run**

Run: `.venv/bin/pytest -q tests/test_planned_attention.py tests/test_attention.py tests/test_skimmer.py`
Expected: PASS (`test_decode_step_matches_parallel_with_plan` now reads cached summaries).

- [ ] **Step 5: Commit** — `git commit -m "attention: cache segment summaries during decode; split step into cache_step and attend"`

---

### Task 5: Gathered attention for planned decode

**Files:**
- Modify: `src/skimmer/layers/attention.py`, `src/skimmer/model.py` (`SkimmerLM.step`)
- Test: `tests/test_planned_attention.py`, `tests/test_skimmer.py`

**Interfaces:**
- Consumes: Task 4's `cache.sk`, `cache.n_sum`, `Attention.attend`.
- Produces: `planned_keys(t: int, modes: Tensor, focus_idx: Tensor, focus_logp: Tensor, n_sum: int, cfg: ModelConfig) -> tuple[Tensor, Tensor]`.
  - modes (B,), focus_idx and focus_logp (B, k); rows must not be FULL (the caller routes FULL rows to the mask path).
  - Returns `pos` (B, n_sel) long in [0, t] and `bias` (B, n_sel + n_sum) float32, with n_sel = sinks + local + k·G.
  - Column order: sinks [0, sinks), window (t - local, t], then each focus slot's G tokens, then the n_sum summaries.
  - A column is allowed (bias 0, or focus log p for chosen tokens) by the same rule as `build_planned_mask`: every row reads the causal sinks and window; FOCUS adds its chosen segments outside the window, with bias = that segment's `focus_logp`; GLOBAL adds the closed summaries. A position already counted earlier in the row, a negative or future position, and a padded slot (-1) get `finfo(float32).min`.
- `Attention.attend(..., keys=(pos, bias))`: gathers K/V at `pos`, appends `cache.sk/sv[:, :, :n_sum]`, runs SDPA with `bias.to(q.dtype)[:, None, None, :]`.
- `SkimmerLM.step` (plan given): reads `plan.modes[:, t].tolist()` once; all LOCAL → `skip`; any FULL → today's `build_planned_mask` path; else → `keys=planned_keys(...)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_planned_keys_match_mask():
    B, T = 2, 70
    modes, fi, fl = random_plan(B, T, seed=4)
    modes = modes.clamp(max=GLOBAL)  # no FULL rows
    for t in range(T):
        n_sum = (t + 1) // G
        mask, _ = build_planned_mask(torch.tensor([t]), t + 1, modes[:, t : t + 1], fi[:, t : t + 1],
                                     fl[:, t : t + 1], n_sum, CFG, torch.float32)
        pos, bias = planned_keys(t, modes[:, t], fi[:, t], fl[:, t], n_sum, CFG)
        low = torch.finfo(torch.float32).min
        dense = torch.full((B, t + 1 + n_sum), low)
        tok = bias[:, : pos.shape[1]]
        for b in range(B):
            ok = tok[b] > low
            dense[b, pos[b, ok]] = tok[b, ok]
            dense[b, t + 1 :] = bias[b, pos.shape[1] :]
        assert torch.equal(dense, mask[:, 0, 0]), t
```

```python
def test_decode_gather_path_equals_parallel(monkeypatch):
    torch.manual_seed(0)
    model = SkimmerLM(CFG).eval()
    idx = torch.randint(0, 256, (2, T))
    p = random_plan(2, seed=7)
    plan = Plan(p.modes.clamp(max=GLOBAL), p.focus_idx, p.focus_logp)  # no FULL
    full = model(idx, plan=plan).logits
    def no_mask(*a, **k):
        raise AssertionError("mask path used without a FULL row")
    monkeypatch.setattr("skimmer.model.build_planned_mask", no_mask)
    state = model.init_state(2, max_len=T)
    steps = [model.step(idx[:, t], state, plan=plan)[0] for t in range(T)]
    assert torch.allclose(torch.stack(steps, dim=1), full, atol=1e-4)
```

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/pytest -q tests/test_planned_attention.py::test_planned_keys_match_mask tests/test_skimmer.py::test_decode_gather_path_equals_parallel`
Expected: FAIL — `cannot import name 'planned_keys'`.

- [ ] **Step 3: Implement `planned_keys`, the `keys` path in `attend`, and the three-way choice in `SkimmerLM.step`.**

- [ ] **Step 4: Run**

Run: `.venv/bin/pytest -q tests/test_planned_attention.py tests/test_skimmer.py tests/test_bench.py`
Expected: PASS, including the mixed-mode tests from Review Focus 1.

- [ ] **Step 5: Commit** — `git commit -m "decode: gather only planned keys when no row is FULL"`

---

### Task 6: Online planning inside `step`

**Files:**
- Modify: `src/skimmer/model.py` (`DecodeState`, `Block.step`, `SkimmerLM.step`)
- Test: `tests/test_skimmer.py`

**Interfaces:**
- Consumes: Task 4's `cache_step` / `attend` and cached summaries; Task 5's `planned_keys` and path choice.
- Produces: `DecodeState` gains `span_start: list[int] | None`, `mode: Tensor | None` (B,), `focus_idx: Tensor | None` (B, k), `focus_logp: Tensor | None` (B, k).
- `Block.step(x_t, st, p=0, plan_fn=None, **attn)`: for attention blocks, `q = mixer.cache_step(h, st)`; if `plan_fn`, `attn = plan_fn(st)`; then `mixer.attend(q, st, **attn)`.
- `SkimmerLM.step(idx_t, state, plan=None)`: for L4 with `plan=None`, the first attention block plans after its cache append, from `self.planner(x_in, emb_t)` (x_in = that block's input):
  - span rule, per row, as `_span_starts`: restart when t == 0, or t - s ≥ hold, or (t > s and sigmoid(replan_logit) > replan_theta);
  - on restart: mode = argmax(mode_logits); FOCUS with n = (t+1)//G > 0 takes top-min(k, n) of log_softmax over the first attention layer's cached summary keys (permuted as in `_first_attention`, scaled by 1/sqrt(q_dim)), storing those ids and their log p; else ids -1, log p 0;
  - mode and restart flags are read with one `.tolist()` per step; the resulting attention kwargs are reused by every later attention layer in that step.
- The `ValueError("L4 decode needs a plan ...")` goes away.

- [ ] **Step 1: Write the failing test**

```python
def test_online_decode_equals_parallel():
    torch.manual_seed(0)
    model = SkimmerLM(CFG).eval()
    with torch.no_grad():
        model.planner.mlp[2].weight.mul_(20)  # spread mode and replan logits so several modes occur
    idx = torch.randint(0, 256, (2, T))
    out = model(idx)
    plan = out.stats["plan"]
    assert plan.modes.unique().numel() >= 2
    state = model.init_state(2, max_len=T)
    steps = []
    for t in range(T):
        logits, state = model.step(idx[:, t], state)
        assert torch.equal(state.mode, plan.modes[:, t]), t
        steps.append(logits)
    assert torch.allclose(torch.stack(steps, dim=1), out.logits, atol=1e-4)
```

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/bin/pytest -q tests/test_skimmer.py::test_online_decode_equals_parallel`
Expected: FAIL — `ValueError: L4 decode needs a plan`.

- [ ] **Step 3: Implement the state fields, `plan_fn`, and online planning.**

- [ ] **Step 4: Run**

Run: `.venv/bin/pytest -q tests/test_skimmer.py tests/test_planner.py tests/test_rivals.py tests/test_lm_eval_adapter.py`
Expected: PASS.

- [ ] **Step 5: Commit** — `git commit -m "decode: L4 plans online inside step"`

---

### Task 7: Per-part decode profiler

Promotes the 2026-12-28 scratch profiler, so every speed fix is measured the same way.

**Files:**
- Create: `tools/profile_step.py`
- Test: `tests/test_profile_step.py`

**Interfaces:**
- Produces: `profile(size: str, arch: str, length: int, steps: int = 64, device: str = "cpu") -> dict` — ms per token for GDN layers, attention layers, Skip-MoE, PK memory, dense FFN, planner mask build, output head, "other", and "TOTAL".
  - CPU uses `torch.set_num_threads(1)`; CUDA synchronizes around each timed call.
  - It wraps the class methods only inside `try/finally` and restores them.
  - L4 decodes online (Task 6).
- CLI: `python tools/profile_step.py --size TINY --archs L0 L4 --length 2000 [--device cuda]` prints one JSON line per arch.

- [ ] **Step 1: Write the failing test**

```python
def test_profile_reports_parts_and_restores_methods():
    from skimmer.layers.gdn import GatedDeltaNet
    orig = GatedDeltaNet.step
    row = profile("TINY", "L4", 40, steps=4)
    assert row["TOTAL"] > 0 and row["GDN layers"] > 0
    assert sum(v for k, v in row.items() if k not in ("TOTAL", "other")) <= row["TOTAL"] * 1.05
    assert GatedDeltaNet.step is orig
```

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/bin/pytest -q tests/test_profile_step.py`
Expected: FAIL — `No module named 'profile_step'` (import it the way `tests/test_bench.py` imports `tools/bench.py`).

- [ ] **Step 3: Implement `tools/profile_step.py`.**

- [ ] **Step 4: Run, then log the new CPU numbers**

Run: `.venv/bin/pytest -q tests/test_profile_step.py && .venv/bin/python tools/profile_step.py --size TINY --archs L0 L4 --length 2000`
Expected: PASS, and two JSON lines. Append both lines to the ledger as the post-fix CPU baseline (seed 0), next to the 2026-12-28 numbers (L0 1.86 ms, L4 4.96 ms).

- [ ] **Step 5: Commit** — `git commit -m "tools: per-part decode profiler"`

---

### Task 8: Kaggle GPU check (the author runs it)

**Files:**
- Create: `kaggle/phase2-gpu/gpu_check.py`, `kaggle/phase2-gpu/gpu_check.ipynb`

**Interfaces:**
- Consumes: everything above; `tools/profile_step.profile`; `skimmer.train` via `torchrun`.
- Produces: printed JSON lines and one last line, `PHASE2 GPU CHECK DONE` or `PHASE2 GPU CHECK FAIL: <failed checks>` (exit 1).

The script runs these checks in order, each printing PASS or FAIL:
1. **kernels:** `GatedDeltaNet` at XS size, fp32 on CUDA. Kernel path vs reference path (`_use_kernels` patched to False): forward max abs diff < 1e-3; input-grad max abs diff < 1e-2; 64 decode steps max abs diff < 1e-3. Then fp16 autocast forward and backward, finite.
2. **illegal memory:** `chunk_gated_delta_rule` fp16, B=2, T=512, H=4, K=64, `output_final_state=True`, no `CUDA_LAUNCH_BLOCKING`, 5 repeats: finite, no exception.
3. **L4 fp16 train step:** S size, one forward/backward with `torch.autocast(float16)` and `GradScaler`: finite loss.
4. **throughput:** L0–L4 at S, seq 2048, micro-batch 8 (halve on OOM, and print the size used). Tokens/s over 10 steps after 3 warm-up steps, plus peak memory. One JSON line per arch. These are the Phase 2 schedule inputs.
5. **decode:** `profile("S", arch, 2048, device="cuda")` for L0 and L4: one JSON line each.
6. **DDP:** random uint16 shards plus `meta.json` (as `tests/test_train.py::fake_data`) in `/kaggle/working/fake`, then `torchrun --nproc_per_node 2 -m skimmer.train --size TINY --arch L4 --data /kaggle/working/fake --out /kaggle/working/ddp --seq 512 --micro_batch 2 --accum 2 --tokens 8192 --device cuda`. Exit code 0, and the JSONL log exists.

The notebook cells:
1. Set `TRITON_CACHE_DIR=/kaggle/working/triton_cache`.
2. `git clone --depth 1` the repo.
3. `pip install -q --no-deps flash-linear-attention==0.6.2 fla-core==0.6.2`.
4. `pip install -q --no-deps -e skimmer`.
5. `python kaggle/phase2-gpu/gpu_check.py`.

The markdown header says: **Accelerator: GPU T4 x2**, **Internet: On**, then **Save Version → Save & Run All (Commit)**. The last line should be `PHASE2 GPU CHECK DONE`.

- [ ] **Step 1: Write the script and the notebook.**
- [ ] **Step 2: Static check**

Run: `.venv/bin/ruff check kaggle/phase2-gpu tools src tests && .venv/bin/python -m py_compile kaggle/phase2-gpu/gpu_check.py && .venv/bin/python -c "import json; json.load(open('kaggle/phase2-gpu/gpu_check.ipynb'))"`
Expected: exit 0.
- [ ] **Step 3: Commit** — `git commit -m "kaggle: Phase 2 GPU check notebook"`
- [ ] **Step 4: Hand over.** Give the author the click steps. Read the pasted log against the six PASS lines. Record the throughput lines in the ledger, and re-estimate the Phase 3 schedule from them (master plan Phase 2 item 2).

---

## Closing checks

- [ ] `.venv/bin/ruff check src tests tools kaggle/phase2-gpu` → exit 0.
- [ ] `.venv/bin/pytest -q` → all pass (153 before this plan, plus the new tests).
- [ ] `tools/ci_wait.sh` → `CI PASS` for HEAD.
- [ ] Update `docs/STATUS.md` and the master plan Phase 2 item 5: projection fusion dropped, CUDA graphs moved to Phase 6 prep (both rulings above). Then write the Phase 2b plan (Stage B/C planner training, the XS gate).
