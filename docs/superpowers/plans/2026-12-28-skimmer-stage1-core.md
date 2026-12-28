# Skimmer Phase 1a: model core — implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (native; the author's rules forbid subagents) to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** a pure-PyTorch, CPU-tested implementation of the ladder L0–L4 (Transformer++ → Skimmer), with KV-byte and FLOP counters that every later claim depends on.

**Architecture:** one `SkimmerLM` class builds any ladder step from a `ModelConfig`. Attention, GDN, Skip-MoE, the group loop, PK memory, the segment index and the Scope Planner are separate modules. Training runs in parallel and uses additive attention masks per mode. Decoding runs step by step and gathers only the planned KV. Tests prove the two paths agree.

**Tech stack:** Python ≥ 3.11, PyTorch ≥ 2.6 (CI installs the latest CPU wheel, 2.16.0 on 2026-12-28), pytest ≥ 9. No other dependencies.

**Spec:** [../../specs/2026-12-28-hybrid-architecture-design.md](../../specs/2026-12-28-hybrid-architecture-design.md) §6 (architecture), §8 (software, CPU tests), §13 (reviewer calls). Master plan: [2026-12-28-skimmer-master-plan.md](2026-12-28-skimmer-master-plan.md), Phase 1.

**Split of Phase 1** (one plan per subsystem):
- **1a (this plan):** the model core.
- **1b:** planner baselines B1–B4 and the two ablations (two-mode, KL segment scores).
- **1c:** data pipeline, training loop (Stages A–C, fp16, DDP, 30-minute checkpoints and resume, JSONL logs), eval harness.

---

## Proposed spec change (needs the author's yes before Task 13)

**Problem:** spec §6.2 makes training circular.
- **Planner input:** the planner reads the previous token's *final* hidden state. That state depends on every attention layer's plan.
- **Segment scores:** the scores come from the *top* attention layer's segment index. Those keys also depend on the plans of lower attention layers.
- **Why it breaks:** in a parallel training pass, the first attention layer needs a plan before those values exist.

**Fix (recommended):**
- **Planner input:** the planner reads `h_pre` and `E(x_t)`. `h_pre` is the hidden state entering the *first* attention layer at position t, which is the output of the first three GDN layers.
- **Segment scores:** p_seg is scored against the *first* attention layer's segment index.
- **Why it works:** both values are causal and plan-independent, so training stays parallel. At decode, they are computed before the first attention layer of the same step, so there is still no recompute.
- **Everything else in §6.2 is unchanged.**

**Alternative:** a no-grad FULL pass first to get final states, then the planned pass. It keeps the spec as written, but costs about 1.5–2× training compute. Not recommended.

---

## Global constraints

- Python ≥ 3.11 (torch 2.16 requires it). CI runs Python 3.11 and 3.12.
- Dependencies: `torch`, `pytest` only. Pure PyTorch in this plan. The `flash-linear-attention` kernels come in Phase 2.
- Nothing runs on the author's laptop. Tests run in GitHub Actions (CPU) and in Kaggle CPU sessions.
- Shared pieces in every model: pre-norm RMSNorm, SwiGLU, tied input/output embeddings, no biases.
- Layer pattern for L1–L4: `[GDN, GDN, GDN, ATTN] × n_groups`. Attention in L1–L4 is NoPE. RoPE is used in L0 only.
- Mode ids: `LOCAL=0, FOCUS=1, GLOBAL=2, FULL=3`.
- Planner constants (spec §6.2):

  | Constant | Value |
  |---|---|
  | Segment size `G` | 256 |
  | Sink tokens | 4 |
  | Local window | 128 |
  | `focus_k` | ≤ 4 |
  | Plan hold `H` | 64 |
  | Replan threshold θ | 0.5 |
  | Exploration ε (Stage A only) | 0.1 |
  | Stage A mode mix | FULL 0.4, GLOBAL 0.2, FOCUS 0.2, LOCAL 0.2 |
  | FOCUS warm-up (Stage A) | none in the first 5% of steps; its share goes to GLOBAL |

- Skip-MoE: top-2 over E experts plus E zero slots. Switch balance-loss weight 0.01.
- PK memory: top-k = 32. One table shared by up to 3 blocks.
- Group loop: per-pass anchor β, initialized to 0.1.
- Parameter match: every ladder step is within ±2% of L0's non-embedding parameters. PK-memory parameters are excluded and reported separately.
- Masks use `torch.finfo(dtype).min`, never `-inf`. No query row may be fully masked.
- Every numeric test runs in float32 with a tolerance of 1e-4, unless the test states another.

## Review focus

These five inputs are implied by the spec but are easy to miss. Each one gets a test in the task that owns the code.
1. **Partial segments:** a sequence length that is not a multiple of G. Only closed segments are visible (Task 11).
2. **No closed segment yet** (t < G) in FOCUS or GLOBAL. Attention falls back to sinks + local, with no NaN (Task 12).
3. **Half precision:** in bf16, no row is fully masked and no NaN appears (Task 12).
4. **Mixed modes:** different modes in different batch rows and spans. Each row follows its own plan (Task 14).
5. **Short sequences:** T < 132 (sinks + local window). FOCUS and GLOBAL equal FULL exactly (Task 12).

## File structure

```
pyproject.toml                      package, deps, pytest config
.github/workflows/ci.yml            CPU tests on push, Python 3.11 + 3.12
src/skimmer/__init__.py
src/skimmer/config.py               ModelConfig, presets, param counting
src/skimmer/counters.py             analytic KV-token/byte and FLOP counts
src/skimmer/layers/basic.py         RMSNorm, SwiGLU, RoPE
src/skimmer/layers/attention.py     causal attention, KV cache, planned masks and gather
src/skimmer/layers/gdn.py           Gated DeltaNet: recurrent reference + chunked form
src/skimmer/layers/moe.py           Skip-MoE
src/skimmer/layers/pkm.py           product-key memory
src/skimmer/planner.py              SegmentIndex, ScopePlanner, plan holding, Stage A sampling
src/skimmer/model.py                SkimmerLM (L0–L4), decode step, group loop
tests/                              one test file per source file
```

---

### Task 1: package skeleton and CI

**Files:** create `pyproject.toml`, `.github/workflows/ci.yml`, `src/skimmer/__init__.py`, `tests/test_smoke.py`.

**Produces:** `import skimmer` and `skimmer.__version__ == "0.0.1"`.

- [ ] **Step 1: write the failing test.** `tests/test_smoke.py::test_import` asserts `skimmer.__version__ == "0.0.1"` and `torch.__version__ >= "2.6"`.
- [ ] **Step 2: run it.** Run `pytest -q tests/test_smoke.py`. Expected: FAIL, because there is no module yet.
- [ ] **Step 3: implement.**
  - `pyproject.toml`: setuptools, `src` layout, `requires-python = ">=3.11"`, `dependencies = ["torch>=2.6"]`, extra `test = ["pytest>=9"]`.
  - `ci.yml`: matrix Python 3.11 and 3.12. Install torch from `https://download.pytorch.org/whl/cpu`, then `pip install -e .[test]`, then `pytest -q`.
- [ ] **Step 4: verify.** Push to a branch. The GitHub Actions run is green on both Python versions.
- [ ] **Step 5: commit.** Message: "add package skeleton and CPU CI".

### Task 2: config, presets and parameter counting

**Files:** create `src/skimmer/config.py`, `tests/test_config.py`.

**Produces:**
- `@dataclass(frozen=True) class ModelConfig` with these fields:
  - `arch: Literal["L0","L1","L2","L3","L4"]`
  - `vocab_size=16384`, `d_model`, `n_heads`, `n_kv_heads`, `head_dim`, `n_groups`, `d_ff`
  - `moe_experts=0`, `moe_top_k=2`, `expert_d_ff=0`, `loop_middle=False`
  - `pkm_blocks: tuple[int,...]=()`, `pkm_sub_keys=256`, `pkm_topk=32`
  - `segment=256`, `sinks=4`, `local=128`, `focus_k=4`, `hold=64`, `replan_theta=0.5`, `explore_eps=0.1`
  - `max_seq_len`
- `def preset(size: Literal["TINY","XS","S"], arch: str) -> ModelConfig`. TINY is for unit tests: d=64, 1–2 groups.
- `def run_order(cfg) -> list[int]`: the effective order of physical groups.
- `def count_params(model, exclude_embedding=True, exclude_pkm=True) -> int`.

- [ ] **Step 1: write the failing tests.**
  - `test_presets_build`: every (size, arch) pair returns a config.
  - `test_run_order`:
    - with `loop_middle=False`, `run_order` is `list(range(n_groups))`;
    - with `loop_middle=True` and n_groups=3, it is `[0, 1, 1]`;
    - with n_groups=4, it is `[0, 1, 1, 2]`.
    - Physical groups = n_groups − 1, so effective depth is unchanged (spec §13).
  - `test_s_is_about_40m`: L0 at S has 36M–44M non-embedding parameters.
  - `test_xs_is_about_5m`: L0 at XS has 4M–6.5M non-embedding parameters.
- [ ] **Step 2: run them.** Expected: FAIL.
- [ ] **Step 3: implement.** Presets:

  | Size | d_model | Heads | KV heads | Head dim | n_groups |
  |---|---|---|---|---|---|
  | S | 512 | 8 | 4 | 64 | 3 (12 layers) |
  | XS | 224 | 7 | 7 | 32 | 2 (8 layers) |

  - `d_ff` is about 8/3·d, rounded to a multiple of 64.
  - L2–L4: E=8 experts. `expert_d_ff` is solved so that total non-embedding parameters match L0 within ±2% (Task 15 asserts it).
  - Reviewer call: 4 KV heads at S, for GQA; the author can override.
- [ ] **Step 4: run them.** Expected: PASS.
- [ ] **Step 5: commit.** Message: "add model config and presets".

### Task 3: analytic counters

**Files:** create `src/skimmer/counters.py`, `tests/test_counters.py`.

**Produces:**
- `def kv_tokens(mode: int, t: int, n_closed: int, focus_segs: Sequence[int], cfg) -> int`: the size of the set of KV entries that position t (0-indexed) reads in one attention layer.
  - LOCAL = 0.
  - FULL = t + 1.
  - FOCUS = |sinks ∪ local ∪ the tokens of the chosen closed segments|.
  - GLOBAL = |sinks ∪ local| + n_closed.
- `def kv_bytes(tokens: int, cfg, bytes_per_elem: int = 2) -> int` = tokens × n_attn_layers × 2 × n_kv_heads × head_dim × bytes_per_elem.
- `def flops_forward(cfg, seq_len: int) -> int`: analytic matmul FLOPs for one forward pass, all modes FULL.

- [ ] **Step 1: write the failing tests.**
  - `test_kv_tokens_cases`, with G=256, t=1000, n_closed=3:
    - LOCAL is 0 and FULL is 1001;
    - FOCUS with segments [0] gives 4 + 128 + 256 − overlap(sinks ⊂ segment 0) = 128 + 256 = **384**;
    - GLOBAL gives 132 + 3 = **135**.
  - `test_focus_bound`: FOCUS ≤ 132 + k·G for random inputs.
  - `test_flops_match_counter`: `flops_forward(TINY L0, 32)` is within 5% of `torch.utils.flop_counter.FlopCounterMode` on a real forward pass.
- [ ] **Step 2: run them.** Expected: FAIL.
- [ ] **Step 3: implement.** Use set arithmetic on index ranges. Do not use closed-form shortcuts that double-count overlaps.
- [ ] **Step 4: run them.** Expected: PASS.
- [ ] **Step 5: commit.** Message: "add KV and FLOP counters".

### Task 4: RMSNorm, SwiGLU, RoPE

**Files:** create `src/skimmer/layers/basic.py`, `tests/test_basic.py`.

**Produces:** `RMSNorm(d, eps=1e-6)`, `SwiGLU(d, d_ff)` (no bias), `apply_rope(x: (B,H,T,D), pos: LongTensor (T,), theta=10000.0) -> Tensor`.

- [ ] **Step 1: write the failing tests.**
  - `test_rmsnorm_unit_rms`: the output RMS is 1 ± 1e-4 with weight = 1.
  - `test_rope_relative`: ⟨rope(q, i), rope(k, j)⟩ depends only on i − j. Check by shifting both by 7.
  - `test_swiglu_shape_nobias`: the output shape is right and no parameter is named `bias`.
- [ ] **Steps 2–5:** run (FAIL), implement, run (PASS), commit "add basic layers".

### Task 5: causal attention with a KV cache (FULL only)

**Files:** create `src/skimmer/layers/attention.py`, `tests/test_attention.py`.

**Produces:**
- `class Attention(nn.Module)`, built with `__init__(cfg, use_rope: bool)`.
  - `forward(x: (B,T,d), attn_mask: Tensor|None=None) -> (B,T,d)`: parallel.
  - `step(x_t: (B,1,d), cache: KVCache, kv_index: LongTensor|None=None, bias: Tensor|None=None) -> (B,1,d)`: decode. It reads only `kv_index` entries when they are given.
- `@dataclass class KVCache`: `k, v: (B,Hkv,Tmax,D)`, `length: int`, `append(k_t, v_t)`.
- Uses `F.scaled_dot_product_attention` with `enable_gqa=True`. The float `attn_mask` is added to the scores, as documented.

- [ ] **Step 1: write the failing tests.**
  - `test_no_future_leak`: changing x[:, t+1:] leaves out[:, :t+1] unchanged.
  - `test_decode_equals_parallel`: step-by-step `step` matches `forward` for all T positions (1e-4). Run it with RoPE and with NoPE.
  - `test_gqa_shapes`: 8 query heads and 4 KV heads work.
- [ ] **Steps 2–5:** run (FAIL), implement, run (PASS), commit "add causal attention with KV cache".

### Task 6: Gated DeltaNet layer

**Files:** create `src/skimmer/layers/gdn.py`, `tests/test_gdn.py`.

**Produces:**
- `class GatedDeltaNet(nn.Module)`, built with `__init__(cfg)`.
  - `forward(x: (B,T,d), mode: Literal["chunk","recurrent"]="chunk") -> (B,T,d)`.
  - `step(x_t, state: GDNState) -> (y_t, GDNState)`.
- `def gdn_recurrent(q, k, v, alpha, beta) -> (o, S_final)`: the reference. It implements `S_t = α_t·S_{t−1}(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ`, `o_t = S_t q_t` (spec C1).
- `def gdn_chunked(q, k, v, alpha, beta, chunk=64) -> (o, S_final)`.

**Build note:**
- **Layer structure:** match the layer structure of `flash-linear-attention`'s `GatedDeltaNet`, so Phase 2 can swap kernels without changing weights:
  - q/k/v projections;
  - short causal conv;
  - L2-normalized q and k;
  - a decay gate α in (0, 1);
  - β from a sigmoid;
  - gated RMSNorm on the output.
- **Docs first:** read that layer and fla's naive chunk reference at build time (docs-first rule, spec §8) before porting the chunked form.

- [ ] **Step 1: write the failing tests.**
  - `test_chunk_equals_recurrent`: random inputs at T = 1, 63, 64, 65 and 200, with outputs and final states within 1e-4. This covers non-multiples of the chunk size.
  - `test_no_future_leak`.
  - `test_step_equals_parallel`.
  - `test_state_size_constant`: the state shape does not depend on T.
- [ ] **Steps 2–5:** run (FAIL), implement, run (PASS), commit "add Gated DeltaNet layer".

### Task 7: L0 and L1 models with a decode step

**Files:** create `src/skimmer/model.py`, `tests/test_model_l0_l1.py`.

**Produces:**
- `class SkimmerLM(nn.Module)`, built with `__init__(cfg)`.
  - `forward(idx: (B,T), modes=None, focus=None) -> ModelOut`, where `ModelOut(logits, aux_loss, stats)`.
  - `loss(idx, targets) -> Tensor`.
  - `init_state(B) -> DecodeState`.
  - `step(idx_t: (B,), state, plan=None) -> (logits (B,V), DecodeState)`.
- L0 is RoPE attention in every layer. L1 is the 3:1 GDN:ATTN pattern with NoPE. Embeddings are tied.

- [ ] **Step 1: write the failing tests.**
  - `test_no_future_leak[L0,L1]`.
  - `test_decode_equals_parallel[L0,L1]`.
  - `test_tied_embeddings`: `lm_head.weight is embed.weight`.
  - `test_loss_falls[L0,L1]`: TINY, a fixed random batch of 2×64 tokens, AdamW lr 3e-3, 60 steps. The final loss is ≤ 50% of the first loss.
- [ ] **Steps 2–5:** run (FAIL), implement, run (PASS), commit "add L0 and L1 models".

### Task 8: Skip-MoE

**Files:** create `src/skimmer/layers/moe.py`, `tests/test_moe.py`.

**Produces:**
- `class SkipMoE(nn.Module)`, built with `__init__(d, n_experts, expert_d_ff, top_k=2, balance_w=0.01)`.
- `forward(x) -> (y, aux_loss, stats)`, where `stats.real_tokens` is the count of (token, slot) pairs routed to real experts.
- Router: softmax over 2E slots (E real + E zero), top-2. Zero slots give 0 and run no matmul.
- Balance loss: Switch form over all 2E slots. This is a reviewer call.
- CPU reference dispatch: sort tokens by expert, then one matmul per expert. Grouped GEMM comes in Phase 2.

- [ ] **Step 1: write the failing tests.**
  - `test_zero_slots_skip_compute`: force the router so that 75% of choices are zero slots. `FlopCounterMode` FLOPs ≈ 25% of the all-real case (±5%).
  - `test_balance_loss_uniform_minimum`: a uniform router gives the minimum balance loss.
  - `test_top2_weights_sum`: the gate weights per token sum to 1.
- [ ] **Steps 2–5:** run (FAIL), implement, run (PASS), commit "add Skip-MoE".

### Task 9: group loop (L2)

**Files:** modify `src/skimmer/model.py`. Create `tests/test_loop.py`.

**Produces:**
- L2 = L1 with Skip-MoE in every block and `loop_middle=True`.
- Groups follow `run_order(cfg)`.
- Each pass of the looped group has its own norms, its own MoE routers, and an anchor scalar β (init 0.1). The second-pass input is the first-pass output + β·(the group's input). That interpretation is a reviewer call, from spec C4.
- Attention, GDN and expert weights are shared between passes.

- [ ] **Step 1: write the failing tests.**
  - `test_loop_shares_weights`: the GDN and attention weights of both passes are the same objects.
  - `test_loop_per_pass_norms_distinct`: each pass has its own norm parameters.
  - `test_beta_init`: β is 0.1.
  - `test_no_future_leak[L2]`, `test_decode_equals_parallel[L2]`, `test_loss_falls[L2]`.
- [ ] **Steps 2–5:** run (FAIL), implement, run (PASS), commit "add group loop".

### Task 10: product-key memory (L3)

**Files:** create `src/skimmer/layers/pkm.py`, `tests/test_pkm.py`. Modify `model.py`.

**Produces:**
- `class ProductKeyMemory(nn.Module)`, built with `__init__(d, n_sub_keys=256, topk=32)`. `forward(x) -> y`.
  - The query is split into two halves.
  - Each half takes its top-k over `n_sub_keys` sub-keys.
  - The best `topk` of the k² candidate pairs are kept.
  - Values are read with `nn.EmbeddingBag(mode="sum")` and softmax `per_sample_weights`.
- L3 = L2, where one shared memory replaces the middle FFN in `cfg.pkm_blocks`.

- [ ] **Step 1: write the failing tests.**
  - `test_topk_exact`: on a small table (n_sub_keys=8), the chosen indices equal a brute-force top-32 over all 64 slots.
  - `test_shared_table`: every block in `pkm_blocks` uses the same memory module.
  - `test_sparse_grad`: after one backward pass, only the selected value rows have non-zero gradient.
  - `test_no_future_leak[L3]`, `test_decode_equals_parallel[L3]`, `test_loss_falls[L3]`.
- [ ] **Steps 2–5:** run (FAIL), implement, run (PASS), commit "add product-key memory".

### Task 11: segment index

**Files:** create `src/skimmer/planner.py` (SegmentIndex part), `tests/test_segment_index.py`.

**Produces:**
- `class SegmentIndex(nn.Module)`, built with `__init__(n_kv_heads, head_dim, G)`.
- `forward(k: (B,Hkv,T,D), v) -> (sk, sv)`, with shape `(B,Hkv,S,D)` and `S = T // G`. Only closed segments are included.
- Each summary is attention-pooled: `softmax(w_h · k_seg / √D) @ [k_seg | v_seg]`, with one learned query `w_h` per head.
- Helper `closed_segments(t: int, G: int) -> int` = (t + 1) // G: the segments fully at or before position t. This is how many summaries position t may use.

- [ ] **Step 1: write the failing tests.**
  - `test_partial_segment_excluded` (review focus 1): with T = 600 and G = 256, S = 2, and tokens 512–599 affect no summary.
  - `test_summary_is_pooled_definition`: the output matches a hand-written loop.
  - `test_closed_segments_rule`: at t = 255 the count is 1, at t = 254 it is 0.
- [ ] **Steps 2–5:** run (FAIL), implement, run (PASS), commit "add segment index".

### Task 12: planned attention masks and gather

**Files:** modify `src/skimmer/layers/attention.py`. Create `tests/test_planned_attention.py`.

**Produces:**
- `def build_planned_mask(T, modes (B,T), focus_idx (B,T,k) with −1 padding, focus_logp (B,T,k), n_seg: int, cfg, dtype) -> (mask (B,1,T,T+n_seg), kv_count (B,T))`.
  - The key layout is [T token keys | n_seg summary keys].
  - FULL rows are causal.
  - FOCUS rows allow sinks, the local window, and the tokens of the chosen *closed* segments. Chosen-segment tokens outside sinks and local get `focus_logp` added; sink and local tokens get 0.
  - GLOBAL rows allow sinks, local, and the summaries of closed segments.
  - LOCAL rows allow only the position itself, so the row is never empty; their attention output is zeroed afterwards.
  - `kv_count` equals `counters.kv_tokens` row by row.
- `Attention.forward(x, attn_mask, local_rows: BoolTensor (B,T)) `: zeros the output on LOCAL rows.
- `Attention.step` with `kv_index` gathers only the indexed cache entries and the needed summaries.

- [ ] **Step 1: write the failing tests.**
  - `test_counts_match_counters`: for random modes, `kv_count` equals `kv_tokens` exactly.
  - `test_focus_reads_only_planned`: changing K/V outside the planned set does not change FOCUS outputs. Run it parallel and in decode.
  - `test_local_launches_no_attention`: monkeypatch `F.scaled_dot_product_attention` with a call counter. A decode step in LOCAL mode makes 0 calls.
  - `test_no_closed_segments` (review focus 2): with T = 100, FOCUS and GLOBAL give finite outputs and read only sinks + local.
  - `test_bf16_no_nan` (review focus 3): build the mask in bfloat16. Every row has at least one allowed key, and outputs are finite.
  - `test_short_sequence_equivalence` (review focus 5): with T = 100 < 132, FOCUS, GLOBAL and FULL outputs are equal.
  - `test_bias_applied`: FOCUS logits for chosen-segment keys equal the raw scores + `focus_logp`. Check through the math backend with a hand-computed softmax.
- [ ] **Steps 2–5:** run (FAIL), implement, run (PASS), commit "add planned attention masks and gather".

### Task 13: Scope Planner (needs the spec-change yes)

**Files:** modify `src/skimmer/planner.py`. Create `tests/test_planner.py`.

**Produces:**
- `class ScopePlanner(nn.Module)`, built with `__init__(cfg)`. It is a 2-layer MLP on `concat(h_pre, emb)`.
  - `forward(h_pre (B,T,d), emb (B,T,d)) -> PlannerOut(mode_logits (B,T,4), query (B,T,Hkv·D), replan_logit (B,T))`.
- `def segment_logp(query, seg_keys (B,S,Hkv·D), T) -> (B,T,S)`: a log-softmax over the segments closed at each t. Unclosed segments get the minimum value. A row with no closed segment returns all minimum and must never be used.
- `def hold_plan(mode (B,T), seg_logp, cfg, replan_prob=None, gen=None, explore=False) -> Plan(modes (B,T), focus_idx (B,T,k), focus_logp (B,T,k))`.
  - A plan is set at span starts and held for `cfg.hold` tokens, or until `replan_prob > θ` when it is given.
  - FOCUS takes the top-k by `seg_logp` at the span start.
  - With `explore=True`, the plan swaps one top-k slot for a random non-top-k closed segment with probability ε per FOCUS span.
- `def sample_stage_a_modes(B, T, cfg, step_frac: float, gen) -> (B,T)`: one mode per span from the Stage A mix. FOCUS is never chosen when `step_frac < 0.05`; its share goes to GLOBAL.

- [ ] **Step 1: write the failing tests.**
  - `test_logp_normalized_over_closed`: exp(logp) sums to 1 over the closed segments for every t with at least one closed segment.
  - `test_grad_reaches_unchosen`: the loss through the bias of the chosen segments gives a non-zero gradient on the query from unchosen segment keys, because the normalization is over all of them.
  - `test_hold_spans`: with no replan, modes are constant within each 64-token span.
  - `test_replan_breaks_span`: a replan probability > θ at t = 10 starts a new span at t = 10.
  - `test_explore_rate`: over 20,000 FOCUS spans, the swap rate is 0.1 ± 0.01.
  - `test_stage_a_mix`: the empirical mix is within ±0.01 of 0.4/0.2/0.2/0.2, and FOCUS is 0 when `step_frac` = 0.01.
- [ ] **Steps 2–5:** run (FAIL), implement, run (PASS), commit "add Scope Planner".

### Task 14: L4 Skimmer assembly

**Files:** modify `src/skimmer/model.py`. Create `tests/test_skimmer.py`.

**Produces:**
- L4 = L3 + SegmentIndex in every attention layer + one shared ScopePlanner.
- `forward(idx, modes=None, focus=None)`:
  - Forced `modes` (Stage A) are used as given, with FOCUS segments from the planner query.
  - `modes=None` uses the planner's argmax mode with `hold_plan`, as in Stages B and C.
  - `stats` holds `kv_count` per attention layer and the mode histogram.
- `step(idx_t, state, plan)` uses the same masks through gather.

- [ ] **Step 1: write the failing tests.**
  - `test_no_future_leak_all_modes`: for each forced mode and for planner mode, changing future tokens leaves the past logits unchanged.
  - `test_decode_equals_parallel_fixed_plan`: under a fixed random plan, decode equals parallel (1e-4).
  - `test_mixed_modes_per_row` (review focus 4): with rows given different mode sequences, each row equals the same row run alone.
  - `test_planner_input_is_pre_attention` (spec change): changing the weights of any attention layer leaves `PlannerOut` unchanged.
  - `test_loss_falls[L4]`, with Stage A forced modes.
- [ ] **Steps 2–5:** run (FAIL), implement, run (PASS), commit "add Skimmer L4".

### Task 15: ladder parameter match

**Files:** create `tests/test_ladder.py`.

- [ ] **Step 1: write the failing tests.**
  - `test_param_match[XS,S]`: L1–L4 are each within ±2% of L0 non-embedding parameters, with PK memory excluded.
  - `test_pkm_reported`: `count_params(exclude_pkm=False) − count_params()` equals the size of the PK table.
- [ ] **Step 2: run them.** Expected: FAIL until the `expert_d_ff` values in the presets are tuned.
- [ ] **Step 3: tune the presets** (Task 2's solver) until the tests pass. Record the final widths in the spec's §6.4.
- [ ] **Step 4: run the full suite.** Run `pytest -q`. Expected: all PASS, and CI is green.
- [ ] **Step 5: commit.** Message: "match ladder parameter counts".

---

## Phase 1a exit

- The CI badge is green on Python 3.11 and 3.12.
- `pytest -q` passes in a Kaggle CPU session from a fresh `git clone`.
- `test_loss_falls` passes for L0–L4 at TINY in CI.
- XS L0 and XS L4 train for 200 steps in a Kaggle CPU session, and the loss falls by ≥ 30%. This is spec §8's "the XS loss falls". The log is saved.
- A STATUS update records the final §6.4 widths and any spec changes.
