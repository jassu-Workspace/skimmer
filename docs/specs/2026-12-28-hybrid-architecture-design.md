# Design: Skimmer, a From-Scratch LLM Architecture

Name decided by the author on 2026-12-28. Formerly "Scope-Planned Hybrid (SPH)".

Date: 2026-12-28 · Version 2 (replaces v1, the five-part ladder) · Status: draft for review
Author of record: Jaswanth Dangeti · Working name "Skimmer"; the author may rename it.

## 1. Intent

Design and train our own LLM architecture from scratch. It must reduce three drawbacks of present LLMs while keeping quality and speed. It must be testable on low compute. Then publish the result as a research paper under the author's name. Research only.

Target drawbacks (chosen by the author):

1. **Cost and memory.** Self-attention costs O(n²·d) per layer, and every decode step reads the whole KV cache.
2. **Wasted compute per token.** Every token gets the same depth and width, easy or hard.
3. **Hallucination and reasoning.** Facts are stored poorly in dense weights, and multi-step reasoning is weak.

## 2. Core idea

Present models read everything, every step. Skimmer lets the model **plan what it reads**.

- **Recurrent backbone.** Most layers are Gated DeltaNet (GDN) layers. They carry context in a fixed-size state.
- **Planned attention.** A few attention layers stay for exact recall. A built-in **Scope Planner** decides, before each span of tokens, whether those layers:
  - skip entirely (LOCAL),
  - read one or a few chosen segments (FOCUS),
  - read a compact index of the whole context (GLOBAL).
- **Plans are held.** A plan lasts for a span until the planner asks to replan, so the decision cost is paid rarely.
- **Sparse compute.** Easy tokens skip feed-forward compute. Hard tokens get a looped block.
- **Fact store.** A shared memory table stores facts instead of dense weights.

The Scope Planner is the new invention. It moves "Declarative Attention" (arXiv 2609.02737) from prompted text tags into the architecture, trained natively. That paper names native training as future work (§8.2). The plan is predicted before the step, so there is no recompute (unlike On-Demand Attention, 2609.20734). The planner also chooses where to read, not only when.

## 3. Goals, non-goals, anti-goals

**Goals**
- G1. Skimmer beats or matches a modern Transformer of equal parameters and equal training FLOPs on quality, while cutting KV reads per decoded token, attention FLOPs and decode latency at 4K–32K context.
- G2. A ladder that isolates what each component adds.
- G3. GPU code on CUDA through PyTorch and existing kernels, benchmarked on real hardware.
- G4. A paper where every number traces to a logged run.

**Non-goals**
- Frontier scale (more than 1B parameters).
- Instruction tuning and chat use.
- Wins at short context (under 2K tokens), where weight reads dominate decode time (arXiv 2611.06133, Fig. 1).

**Anti-goals** (failure even if the code works)
- Any number without a run log and seed.
- A weak baseline. The baseline is a modern Transformer++, and the planner faces strong planner baselines (§7).
- Claims beyond the tested scale ("drastically", "solves").

## 4. Constraints

- **Cloud only (author's decision, 2026-12-28):** no builds, tests or training run on the author's laptop. The laptop is used only to write code as text and to send files.
- **Code transport (author chooses one):**
  - a public GitHub repo that each Kaggle notebook clones (default);
  - the Kaggle CLI with the author's own API key file;
  - a zip uploaded as a Kaggle dataset.
- **One Kaggle account only.** Kaggle's terms forbid one person from operating more than one account ([terms](https://www.kaggle.com/terms)). A second account may be used only by another person, who runs their own jobs and is credited.
- **Free GPU (author's decision, 2026-12-28):** used for all training.
  - **Kaggle (main):** 2× T4 16 GB, about 30 GPU-hours a week, reset Saturday 00:00 UTC, 12-hour sessions, phone verification ([Kaggle docs](https://www.kaggle.com/docs/efficient-gpu-usage)).
  - **Colab Free (backup):** 1× T4, unpublished quota, up to 12 hours, disconnects after about 90 idle minutes.
  - The author verifies accounts and starts sessions. Claude never handles logins.
- **Paid GPU (author's decision, 2026-12-28): $5 total on vast.ai.**
  - The GPU is an RTX 3090 (median ~$0.20/h, checked 2026-12-28; [pricing](https://vast.ai/pricing)).
  - It is used only for the final speed and memory tests, because the T4 lacks FA2 and its wall-clock numbers would mislead.
  - Each rental needs the author's approval, with GPU and price. The author owns the account, credit and API key.
- **Kaggle CPU sessions** (free, no GPU quota) run the correctness tests and XS runs.
- **T4 consequences:**
  - No bf16 on the T4: train in fp16 with `torch.amp.GradScaler`.
  - No FlashAttention 2 on Turing: use PyTorch SDPA (memory-efficient backend).
  - `flash-linear-attention` on sm_75 is not verified: test first, keep the pure-PyTorch chunked GDN as a fallback.
  - Kaggle's two T4s run as one job through DDP.
  - Every run saves a checkpoint every 30 minutes and resumes automatically, because a session lasts at most 12 hours.
- **Budget:** $5 in total. The size-M check and stage 3 are optional, for later, and need a new budget (§12).
- **Authorship:** the author submits. AI assistance is disclosed as the venue requires. That policy is checked before drafting.

## 5. Approaches considered

| | Approach | Trade-off | Decision |
|---|---|---|---|
| 1 | Scope Planner retrofitted onto a frozen open hybrid (Qwen3.5-2B) | Cheapest, strong long-context base. Not our own architecture. | Rejected by the author |
| 2 | **Full from-scratch architecture with a native Scope Planner** | Our own design end to end. Small models are weak at long context, so evaluation leans on synthetic long-context tasks. | **Chosen by the author** |
| 3 | v1 five-part ladder without a planner | Broad but thin novelty | Rejected |

## 6. Architecture

Shared pieces in all models: RMSNorm (pre-norm), SwiGLU, tied input and output embeddings, no biases.

### 6.1 Components

| ID | Component | Definition | Target | Evidence |
|---|---|---|---|---|
| C1 | GDN layers | `S_t = α_t·S_{t−1}(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ`, `o_t = S_t q_t` | 1 | 2507.06457 |
| C2 | Sparse attention, NoPE | 1 attention layer per 3 GDN layers; no positional encoding in attention layers | 1, recall | 2507.06457; 2606.15378 |
| C3 | Skip-MoE FFN | Top-2 over E SwiGLU experts plus E zero-compute slots; Switch balance loss 0.01 | 2 | 2612.06928; MoE++ |
| C4 | Group loop | The middle group of 4 layers (3 GDN + 1 ATTN) runs twice with shared weights, so the 3:1 pattern holds; per-pass norms, routers and scales; anchor β init 0.1 | 2, reasoning | 2612.06928 |
| C5 | Shared product-key memory | One shared key-value table replaces the middle FFN in up to 3 blocks; top-k=32 | 3, facts | 2412.09764 |
| **C6** | **Scope Planner** | §6.2 | 1 | new; builds on 2609.02737, 2609.20734 |

Rejected by evidence: per-token early exit and ACT halting. Both lose past about 30M tokens (2612.06928 §4.3).

### 6.2 Scope Planner (C6)

**Segments.** The context is split into fixed segments of G=256 tokens. When a segment closes, each attention layer stores one summary key and value per head: a learned, attention-pooled summary of the segment's keys and values. Together these form the **segment index**, of size N/G.

**Modes** (applied to all attention layers at once):

| Mode | What attention layers read | KV read per step |
|---|---|---|
| LOCAL | nothing; the attention layer is skipped and the residual passes through | 0 |
| FOCUS(k) | 4 sink tokens + the last 128 tokens + the k planner-chosen segments (k ≤ 4) | ≤ 132 + k·G |
| GLOBAL | sinks + the last 128 tokens + the whole segment index | 132 + N/G |
| FULL | the whole KV cache (fallback, and during prefill) | N |

**Planner head.**
- **Input (changed 2026-12-28, author approved):** `h_pre`, the hidden state entering the *first* attention layer at position t (the output of the first three GDN layers), plus the current token's embedding.
  - Both are causal and plan-independent, so parallel training stays non-circular.
  - At decode, both are computed before the first attention layer of the same step, so there is no recompute.
  - The earlier input, the previous token's *final* hidden state, made training circular.
- **Body:** a 2-layer MLP. It outputs three things:
  - mode logits;
  - a planner query, scored against the *first* attention layer's segment index to pick FOCUS segments;
  - a replan probability.
- **Holding the plan:** the plan stays fixed until the replan probability exceeds θ or H=64 tokens pass. Segment scoring, an O(N/G) cost, runs only at replan points.

**Segment scores are trained by the LM loss, not by an auxiliary loss.**
- **Why:** NSA (2502.11089 §6.1, Fig. 7) found that block scores trained with a separate KL loss against pooled attention scores gave a worse loss than native selection. A heuristic Quest-style selector was also worse.
- **Score:** p_seg = softmax over all closed segments of (planner query · segment summary key). Here the summary keys come from the first attention layer (changed 2026-12-28 with the planner input).
- **Selection:** FOCUS takes the top-k segments by p_seg.
- **Score in the forward pass:** in every attention layer, add log p_seg as a bias to the attention logits of each token in a chosen segment. Sink and local tokens get bias 0. The LM loss then trains p_seg directly, as in HiLS (2607.02980) and DashAttention (2605.18753).
- **No softmax over the chosen k only:** p_seg is normalized over all segments, so the gradient also reaches segments that were not chosen.
- **Exploration (Stage A only):** with probability 0.1 per FOCUS span, one of the k slots goes to a random segment that is not in the top k. Segments that are never chosen otherwise get no upward gradient. L2A (2603.17484 §3.3) fixed the same collapse with random global calls.
- **Diagnostic, not a loss:** log the segment recall@k against full-attention mass on a held-out batch every eval.

**Training (three stages, all from scratch):**
- **Stage A, backbone pretraining with mode mixing.**
  - Each training span samples a mode at random, so the backbone learns to work under every mode.
  - The mix is FULL 40%, GLOBAL 20%, FOCUS 20% and LOCAL 20%.
  - The planner's segment-query output trains jointly with the backbone through the FOCUS bias. The mode and replan outputs wait for Stage B.
  - FOCUS is not sampled in the first 5% of Stage A steps. Its share goes to GLOBAL, so the segment summaries learn first.
- **Stage B, planner training** with the backbone frozen, on the same histories:
  - **Mode head:** regresses each mode's gain over LOCAL minus a cost penalty λ·cost(mode). This uses the signed-log Huber target of 2609.20734 §2.2.
  - **Segment query:** keeps training through the FOCUS bias under the LM loss. There is no separate segment loss.
  - **Replan head:** trained to fire where the best mode changes.
- **Stage C, short joint fine-tune** (5% of tokens) with planner-chosen modes, so the backbone adapts to its own plans.
- **Knob:** λ sets the trade-off between cost and quality. We sweep it to draw a cost–quality curve.

**Decoding.** The plan is read before each step. The attention layers gather only the planned KV blocks, through paged gather and FlashAttention varlen, or SDPA on gathered KV. LOCAL steps launch no attention kernel. FOCUS steps add the same log p_seg bias as in training, so decode matches training. The bias is one value per chosen segment, held with the plan.

### 6.3 Full model layout

```
embed → [GDN, GDN, GDN, ATTN(NoPE, planned)] × B
FFN in every block = Skip-MoE; middle group of 4 layers looped ×2
middle FFN of 1–3 blocks → shared PK memory
Scope Planner reads h_pre (input of the first ATTN layer) + E(x_t), sets the mode for all ATTN layers
→ RMSNorm → tied LM head
```

### 6.4 Sizes (the builder fixes exact widths so that parameters match within ±2%)

| Size | Params (non-embedding) | Train context | Use |
|---|---|---|---|
| XS | ~5M | 1K | CPU correctness |
| S | ~40M | 4K, plus an 8K check | Full ladder, planner baselines and ablations, 3 seeds |
| M | ~125M | 16K | Optional, later: L0 vs. Skimmer plus a dense control, 1 seed each |

Memory-table parameters are reported separately.

**Final widths (Phase 1a Task 15, 2026-12-28).**
- Shapes:
  - S: d=512, 8 heads (4 KV), head 64, 3 groups (12 layers), L0 FFN 1536 → 37.76M non-embedding;
  - XS: d=224, 7 heads, head 32, 2 groups, L0 FFN 576 → 4.71M.
- Matched widths, each within ±2% of L0:
  - L1 dense FFN: S 1272, XS 512.
  - Expert width (8 experts) for L2/L3/L4: S 288/328/320, XS 176/232/224.
- PK memory (excluded from the match): S 33.9M, XS 14.8M.

## 7. Experiments

**Ladder (size S, equal training FLOPs, same data order, 3 seeds, paired t-tests):**

| Step | Model |
|---|---|
| L0 | Transformer++ (RoPE, SwiGLU, RMSNorm, SDPA) |
| L1 | GDN + attention 3:1, NoPE (C1–C2) |
| L2 | L1 + Skip-MoE + loop (C3–C4) |
| L3 | L2 + shared memory (C5) |
| L4 | L3 + Scope Planner (C6) = **Skimmer** |

**Planner baselines** on the same L3 backbone (Stage A weights shared):
- **B1:** a per-step "when" gate with recompute, as in On-Demand Attention.
- **B2:** fixed-refresh top-k pages every 32 steps, as in Quest or route reuse.
- **B3:** always FULL (upper bound) and always LOCAL (lower bound).
- **B4:** LoGo-style per-token gated global (local always + gated full, budget controller), as in arXiv 2608.29539.
- **Ablation:** a two-mode planner (LOCAL/FULL only), which isolates the value of FOCUS and GLOBAL.
- **Ablation:** KL-distilled segment scores (score bias off, KL to full-attention mass), which tests NSA's auxiliary-loss finding in our setting.

**Metrics:**

| Target | Metric |
|---|---|
| 1 | KV bytes read per decoded token; attention FLOPs; decode ms/token at 4K, 16K, 32K; peak VRAM |
| 1 | Recall: MQAR; NIAH single and multi-key at 4K–16K; multi-hop variable tracking |
| 2 | Realized FLOPs/token; validation loss at equal FLOPs |
| 3 | Fact recall and confident-wrong rate on held-out entities (synthetic biographies); multi-step arithmetic and state tracking |
| All | Validation NLL; zero-shot HellaSwag, PIQA, ARC-e at size M |

The headline result is the cost–quality curve, swept over λ: Skimmer against B1, B2 and B3.

### 7.1 Stage 3: three-model test at 0.5B (decided by the author 2026-12-28)

**Models:**

| Model | Trained by | Training text | Role |
|---|---|---|---|
| **A. Qwen2.5-0.5B** (`Qwen/Qwen2.5-0.5B`, base) | Qwen | 18T tokens, private ([report](https://arxiv.org/abs/2412.15115)) | Real-world reference. Used as released: bf16, not quantized, not fine-tuned. Licence Apache-2.0 (checked 2026-12-28). |
| **B. Qwen-design 0.5B** | us, random init | open mix, 10B tokens | Fair rival. Uses the exact Qwen2.5-0.5B config. |
| **C. Skimmer 0.5B** | us, random init | same mix, same order, same 10B tokens as B | Our architecture |

**B's config** (copied from the [Qwen2.5-0.5B config](https://huggingface.co/Qwen/Qwen2.5-0.5B/raw/main/config.json)):
- 24 layers, hidden 896, FFN 4864.
- 14 query heads and 2 KV heads (head dim 64), with QKV bias.
- RoPE θ=1e6, tied embeddings, vocabulary 151,936.
- 0.49B total parameters (0.36B non-embedding).

**C's matching rules:**
- the same tokenizer, vocabulary and width;
- attention layers use 2 KV heads (head dim 64), so the cache comparison with A and B is fair;
- total parameters within ±2% of B, with memory-table parameters reported separately.

**Shared setup for B and C:**
- **Data:** the SmolLM corpus (FineWeb-Edu dedup, Cosmopedia v2, Python-Edu), tokenized with the Qwen2.5 tokenizer.
- **Context:** train at 8K. The last 10% of tokens are at 16K.
- **Tuning:** the same learning-rate sweep budget for both (3 values on a short proxy run). Report the sweep.
- **Seeds:** 1 seed at 0.5B. Seed noise is judged from the 3 seeds at S and M.

**Comparisons:**
- **B vs C (the proof):** quality and efficiency on all tests.
- **A vs C (efficiency only):** cache bytes per token, peak VRAM, decode tok/s at 4K/16K/32K, batched throughput. Run on the same GPU, at the same lengths, in bf16. This is fair because the design, not the data, sets these numbers.
- **A vs B:** shows the gap that comes from data (expected to be large) and checks the eval harness.

**Tests (all models, one lm-evaluation-harness version and setting; published numbers are never copied):**
- the §7 metrics;
- HellaSwag, PIQA, ARC-e/c, WinoGrande, BoolQ, LAMBADA;
- recall: MQAR, NIAH/RULER at 4K–16K, SWDE, FDA, SQuAD.

**Win rules, fixed before training (C vs B):**
- validation NLL within 1%;
- a cache at least 4× smaller with the same KV heads;
- at least 5× fewer KV reads per decoded token at 16K;
- recall within 2 points.

**Expected and honest:**
- B and C will score well below A on knowledge tests (about 1,800× fewer tokens).
- A's cache is already small (12 KiB/token), so the batch-1 speed ceiling of C over A is only about 1.4× at 32K. The main gain over A is about 4× more users per GPU.

## 8. Software and CUDA

- PyTorch 2.x with CUDA, `torch.compile` where it works. Precision is chosen per device: fp16 + GradScaler on the T4, bf16 on Ampere and newer.
- **GDN:** the `flash-linear-attention` Triton kernels, plus a pure-PyTorch recurrent reference for tests.
- **Attention:** SDPA over gathered KV blocks on every GPU. The FlashAttention varlen path is used only on Ampere and newer (the RTX 3090 speed tests). A custom gather-attention kernel only if profiling shows the gather costing more than the attention itself.
- **MoE:** sorted-token dispatch with grouped GEMM; zero slots run no matmul.
- **Memory:** `EmbeddingBag` lookup.
- **Versions** are pinned after a docs check at build time. Kernel APIs are verified against the docs, not written from memory.
- **CPU correctness tests:**
  - The GDN chunked and recurrent forms agree within 1e-4.
  - No position sees future tokens.
  - Skip slots really skip compute.
  - LOCAL launches no attention.
  - FOCUS reads only the planned blocks.
  - The segment index matches its pooled definition.
  - The FLOP and byte counters match an analytic count.
  - The XS loss falls.

## 9. Phases and exit criteria

**Main plan: cloud only (free Kaggle and Colab, plus $5 vast.ai)**
1. **Reference (Kaggle CPU session).** All models build and all CPU tests pass. Nothing runs on the laptop.
2. **GPU port and go/no-go (Kaggle GPU, about 5 h).**
   - Run the GPU tests and measure throughput and memory.
   - Train XS with the planner. **Pass:** planner modes are non-trivial (no mode above 90% of steps) and LOCAL+FOCUS steps are at least 30% at matched loss.
   - On a fail, stop and rethink before spending more quota.
3. **Ladder at S, 4K context, 3 seeds (Kaggle).** Runs L0–L3.
4. **Planner at S (Kaggle, Colab backup).** Stages A–C, B1–B4, the λ sweep and the ablations.
5. **8K-context check at S (Kaggle).**
6. **Speed and memory tests (vast.ai RTX 3090, $5 cap, rental approved).**
   - L0, L1 and Skimmer: decode tok/s and peak VRAM at 4K, 16K and 32K, plus batched throughput.
   - Use bf16 with the FA2 varlen path, on one hardware type.
7. **Paper.**
   - A LaTeX draft covering method, results, cost–quality curves, limitations, related work and AI-use disclosure.
   - Tables are generated from run logs. Each speed table uses one hardware type.
   - Claims are limited to the 40M scale.

Paper exit:
- Skimmer matches L0 quality within 1% NLL;
- Skimmer cuts KV reads per decoded token by at least 50% at 16K;
- Skimmer beats B1 and B2 on the cost–quality curve, with p < 0.05 over 3 seeds.

Otherwise the paper reports the mixed result honestly.

**Optional, later (needs a new budget or more free weeks): scale check at M**

8. L0 vs. Skimmer plus a dense control at 125M. This takes about 7–11 weeks of free Kaggle, or about 100 h on a vast.ai 4090.

**Stage 3: 0.5B three-model test (optional; runs only if Skimmer meets the paper exit at M; each rental approved)**

9. Download A (Qwen2.5-0.5B, bf16) and check the eval harness on it.
10. Train B and C on 10B tokens each (§7.1).
11. Run all §7.1 tests. Add the results to the paper as a scale check.

## 10. Compute estimate (throughput not yet measured; Phase 2 replaces these numbers)

Assumption: one RTX 4090-hour ≈ 3–5 T4-hours; Kaggle's 2× T4 ≈ 1.8 T4. One Kaggle account (30 GPU-h/week).

| Work | Where | Estimate |
|---|---|---|
| Build and CPU tests at XS | Kaggle CPU sessions | ~1 week, no GPU quota |
| GPU port and go/no-go at XS | Kaggle GPU | ~5 h |
| Ladder L0–L3 at S, 4K, 3 seeds | Kaggle | ~4.5–6 weeks of quota |
| Planner stages, B1–B4, λ sweep, ablations at S | Kaggle + Colab | ~1–2 weeks |
| 8K check at S | Kaggle | ~1 week |
| Speed and memory tests | vast.ai RTX 3090 (~$0.20/h) | ~15–20 h ≈ $3–4, **cap $5** |
| **Main plan total** | | **$5, about 8–10 weeks** |
| Optional, later: size M (L0, Skimmer, dense control at 16K) | Kaggle free, or vast.ai 4090 | ~7–11 weeks free, or ~100 h ≈ $45–60 |
| Stage 3 (optional): B and C at 0.5B, 10B tokens each | vast.ai H100 (~$2.00/h median, checked 2026-12-28) | ~21 h each, ~42 h ≈ $85; **≈ $110 with 30% buffer**. Free alternative: about 3 months of Kaggle. |

The estimate can be off by 2×. Kaggle queues (reported December 2026) can cut weekly hours.

## 11. Risks

- **Small models are weak at long context.** Evaluation leans on synthetic tasks, and claims stay at that scale.
- **Planner collapse** (always LOCAL or always FULL). Mitigations: Stage A mode mixing, the λ penalty and a target call-rate band.
- **Segment-score collapse.** The planner may keep picking the same few segments, so the others never learn. Mitigations:
  - the score bias sits in the forward pass;
  - p_seg is normalized over all segments;
  - Stage A uses ε=0.1 exploration;
  - the recall@k diagnostic is logged.
  - If recall@k stays under 0.5 at the end of Stage A, run the KL ablation before Stage B.
- **Gather overhead** can eat the savings at 4K. Both FLOPs and wall-clock time get reported.
- **Novelty** is a combination of known parts. Prior art and the open gap are listed in [docs/research/2026-12-28-related-work.md](../research/2026-12-28-related-work.md). The closest rivals are LoGo, Switch Attention, L2A, NSA, Declarative Attention and On-Demand Attention.
- **My own limit:** custom kernel tuning. The design leans on existing kernels.

## 12. Open decisions (author)

1. **Compute (decided 2026-12-28):** cloud only. Free Kaggle (one account) and Colab, plus $5 vast.ai (RTX 3090) for the speed tests. No laptop compute. The size-M check is optional and later, with a new budget.
2. **Target venue.** Proposed: arXiv preprint first.
3. **Architecture name (decided 2026-12-28):** Skimmer, formerly SPH. A name check found no AI architecture of that name. Closest: Transkimmer (ACL 2022), which is cited as related work.
4. **Stage-3 budget** (~$110): decide only after Skimmer meets the paper exit at M.

## 13. Calls made by the reviewer (the author can override)

- One planner shared by all attention layers, not one per layer. This is simpler and gives one plan per span.
- LOCAL skips the attention layers entirely. The GDN layers carry local context.
- (2026-12-28, author asked for this fix) FOCUS segment scores are trained by the LM loss through a log-score bias, not KL-distilled. The cause is NSA §6.1. KL stays as an ablation. Values the builder may tune: ε=0.1, the 5% FOCUS warm-up, the recall@k gate of 0.5.
- The loop keeps effective depth equal: with G groups, G−1 physical groups exist and the middle one runs twice. Lost parameters are given back through Skip-MoE expert width, so every ladder step stays within ±2% non-embedding parameters of L0.
- Skip-MoE matches total parameters through expert count and width.
- Tokenizer: a 16K BPE trained on a FineWeb-Edu sample. Data: FineWeb-Edu plus a 10% synthetic mix (recall, facts, arithmetic).
