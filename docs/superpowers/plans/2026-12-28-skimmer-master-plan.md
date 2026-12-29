# Skimmer master plan: from here to a published paper

**Goal:** prove or disprove, honestly and reproducibly, that Skimmer gives a better cost–quality trade-off than a same-size Transformer and hybrid at 40M parameters. Publish the result under the author's name.

**Spec:** [../../specs/2026-12-28-hybrid-architecture-design.md](../../specs/2026-12-28-hybrid-architecture-design.md) (design v2 with the planner fix, cloud-only plan, $5 cap).
**Related:** [STATUS](../../STATUS.md) · [literature review](../../research/2026-12-28-literature-review.md) · [expected results](../../research/2026-12-28-expected-results.md)

**Assumption:** the author's 2026-12-28 message ("make this going to happen now") is taken as approval of design v2. The author can still change any part.

**Total:** about 16–18 weeks. $5 of paid GPU (vast.ai RTX 3090, speed tests only). Everything else runs on free Kaggle (one account), Colab and GitHub Actions. Nothing runs on the laptop.

---

## Who does what

| Author (Jaswanth) | Claude |
|---|---|
| Creates and verifies accounts: Kaggle (one), Colab, GitHub, vast.ai, Hugging Face, arXiv, OpenReview | Writes all code, tests, configs, notebooks and analysis scripts |
| Holds every key and adds the $5 credit. Never pastes a key into chat. | Never types or reads keys or passwords |
| Starts Kaggle, Colab and vast.ai sessions. Approves each rental (GPU and price). | Prepares each run and reads its logs |
| Finds an arXiv endorser. Submits the paper. | Drafts the paper; every number comes from logs |
| Gives the final yes at every gate | Reports each gate honestly, including a fail |

---

## Phase 0: setup (week 0–1) — IN PROGRESS (2026-12-28)

Progress:
- [x] Repo: the public repo is live.
- [x] Kaggle pipeline: proven by the T4 env check (see STATUS).
- [ ] CI: done in Phase 1a Task 1.
- [ ] Data shards: Phase 1c plan.
- [ ] arXiv endorser (author).
- [ ] Hugging Face and OpenReview accounts (author).


1. **Repo:** make this folder a git repo and create a **public** GitHub repo named `skimmer` (the author signs in with `gh auth login`).
2. **Free cloud CI:** GitHub Actions runs all CPU tests on every push. It is free for public repos. This replaces laptop testing.
3. **Kaggle:** a notebook template that clones the repo, prints the GPU, runs one test and saves output. It proves the pipeline.
4. **Data:**
   - a Kaggle CPU session trains the 16K BPE tokenizer on a FineWeb-Edu sample;
   - the same session tokenizes about 3B tokens into shards, plus the 10% synthetic mix (recall, facts, arithmetic);
   - the shards are saved as a private Kaggle dataset.
5. **arXiv endorser:** the author starts looking now. It can take weeks. Ask a researcher with recent cs.LG papers, for example a professor or someone from the SIH network.
6. **Accounts ready:** Hugging Face (to publish checkpoints later) and OpenReview (for TMLR).

**Exit:** the CI badge is green, a Kaggle notebook clones the repo and runs on a T4, and the data shards exist.

## Phase 1: build the core (weeks 1–3) — NOT STARTED

The Phase 1a plan is written and waits for the author's approval. Phase 1 is split into three plans:
- [2026-12-28-skimmer-stage1-core.md](2026-12-28-skimmer-stage1-core.md) (1a, core);
- 1b (baselines and ablations) and the 1c eval harness: [plan](2026-12-28-skimmer-1b-rivals-and-eval.md), built;
- 1c data prep and training loop: built (see STATUS).


A detailed TDD build plan, written with the writing-plans skill, comes before any code. Order:

1. **Counters first:** FLOP and KV-byte counters, checked against analytic counts. Every later claim depends on them.
2. **L0 Transformer++:** RoPE, SwiGLU, RMSNorm, SDPA.
3. **GDN layer:** the pure-PyTorch recurrent reference, then the chunked form. Test: they agree within 1e-4.
4. **L1:** a 3:1 GDN:attention hybrid with NoPE attention.
5. **L2:** Skip-MoE (zero slots really skip compute) and the middle-group loop.
6. **L3:** shared product-key memory.
7. **L4 Skimmer:** segment index, Scope Planner (LOCAL/FOCUS/GLOBAL/FULL), log p_seg bias, ε exploration, replan head. Tests:
   - LOCAL launches no attention;
   - FOCUS reads only the planned blocks;
   - no future-token leaks.
8. **Baselines B1–B4 and the ablations:** the two-mode planner and the KL segment scores.
9. **Training loop:**
   - fp16 + GradScaler on the T4;
   - DDP over the 2 T4s;
   - a checkpoint every 30 minutes and automatic resume;
   - JSONL run logs with seed, git hash and config.
10. **Eval harness:**
    - an lm-evaluation-harness adapter;
    - MQAR, NIAH and RULER;
    - synthetic facts and arithmetic;
    - speed and memory benchmarks.

**Exit:** all CPU tests pass in CI, and the XS loss falls in a Kaggle CPU session.

## Phase 2: GPU port and go/no-go (week 3–4, about 5 Kaggle GPU hours)

Two plans: [2a GPU port and fast decode](2026-12-28-skimmer-2a-gpu-port-and-decode.md) (items 1, 2, 5), code done; [2b planner training (Stage B/C) and the gate](2026-12-28-skimmer-2b-planner-training-and-gate.md) (items 3, 4), code done on branch `skimmer-2b`.

1. Kernel check on the T4. Partly done on 2026-12-28:
   - fla chunk fwd/bwd PASS;
   - fp16 recurrent is non-finite, so use fp32 for decode;
   - the fallback is too slow to train with.
   - Still to do: prove correctness against our reference, and retest the earlier illegal-memory-access case.
2. Measure throughput and memory for L0–L4 at S. **Re-estimate the whole schedule from these real numbers.**
   - **Done 2026-12-29.** GPU check (T4, S, seq 2048, per GPU): L0 7,843, L1 11,655, L2 10,929, L3 10,691, L4 10,350 tok/s; peak 11.05 / 7.69 / 7.42 / 7.75 / 7.86 GB. Kaggle: ~30 GPU h/week, 12 h sessions. Estimate at 4K (L0 ×0.75, hybrids ×0.92, 2 GPUs ×1.8): one hybrid S run of 0.5B tokens ~8 h, one L0 run ~13 h (one resume); Phases 3–5 (~4 L0 + ~25 hybrid run-equivalents, rivals and ablations at 1 seed) ~250 GPU h ≈ 8 weeks. 0.8B would take ~13 weeks, 1B ~17.
   - Check the estimate from the first 4K LR-sweep runs before the 12 main runs.
3. Fix the token budget per S run: **0.5B tokens, the same for every model** (author's choice 2026-12-29, to keep the 8-week schedule; was 0.8–1B). Models are less trained than 20–25 tokens per parameter, so absolute scores are lower; the comparison stays fair.
4. Train XS with the planner.
5. Decode speed fixes, from the 2026-12-28 profile (README figures). TINY, CPU, 1 thread: L4 4.96 ms/token against L0 1.86 ms at a 2000-token context. GDN takes ~50%, Skip-MoE ~19%. One token runs 962 ops, 48 of them `nonzero` host syncs.
   - Skip-MoE: run only the chosen experts, with no host sync per expert (stacked expert weights, gathered by slot id). Same outputs as now.
   - GDN step: on the GPU, fla's fused recurrent kernel in fp32. Projection fusion dropped: it breaks fla's weight names (2a ruling).
   - Planned attention in `step`: gather only the allowed keys (sinks, local window, focus segments, summaries) instead of a full-length mask. Move the `.any()`/`.all()` checks out of the decode path.
   - CUDA graphs move to Phase 6 prep, for L0 and L4 alike, so the comparison stays fair (2a ruling).
   - Each fix is TDD: outputs match the current code within tolerance. The per-part profile is re-run after each fix and logged.
   - **Done when:** no per-expert syncs, at most one host sync per decode step, and per-part times logged before and after.
   - **Done on CPU 2026-12-28 (branch `skimmer-2a`):** 0 `nonzero` ops (was 48), 817 ops per L4 token (was 962), one `.tolist()` per step. TINY, 1 thread, len 2000, seed 0: L4 3.50–3.63 ms (was 4.96), L0 1.44–1.46 ms (was 1.86). GPU numbers come from `kaggle/phase2-gpu`.

**Gate (go/no-go):**
- no mode is above 90% of steps;
- LOCAL+FOCUS make up at least 30% of steps at matched loss.
- **Fail:** stop. Diagnose with the systematic-debugging skill and rethink the planner before spending more quota.

## Phase 3: the ladder at 40M, 3 seeds (weeks 4–9)

1. L0, L1, L2 and L3 at S, 4K context, 3 seeds each (12 runs).
2. The same learning-rate sweep budget for every model, run on short proxy runs first.
3. A weekly rhythm around Kaggle's reset (Saturday 00:00 UTC): queue the week's runs, read the logs, update STATUS.

**Gate:**
- L1 is within 2% of L0 validation NLL. This is the known-good hybrid result; if it fails, our baseline or code is wrong.
- Fix the code before going on.

## Phase 4: Skimmer and the planner rivals (weeks 9–11)

1. Skimmer stages A→B→C at S, 3 seeds.
2. B1–B4, the two-mode ablation and the KL ablation.
3. The λ sweep (at least 5 values), which draws the cost–quality curve.
4. Planner diagnostics: the mode mix per token type, recall@k, and failure cases.

**Gate:** the recall@k diagnostic is at least 0.5 at the end of Stage A, as the spec requires. Otherwise run the KL ablation first.

## Phase 5: 8K check and full evaluation (weeks 11–12)

1. The 8K-context check at S (L0, L1, Skimmer).
2. The full test list on every final checkpoint:
   - quality (NLL, LAMBADA, HellaSwag, PIQA, ARC-e, WinoGrande);
   - recall (MQAR, NIAH, RULER at 4K–8K);
   - facts and confident-wrong;
   - arithmetic and state tracking.
3. Statistics: mean ± 95% confidence interval over 3 seeds, paired tests at p < 0.05.

## Phase 6: speed tests on a modern GPU (week 12, $5 cap)

1. Claude prepares one script that runs all benchmarks end to end, so no paid minute is wasted.
2. Run it on a Kaggle T4 first, then get the author's approval for a vast.ai RTX 3090 (~$0.20/h median, price checked again before renting).
3. Measure L0, L1 and Skimmer:
   - decode tok/s and peak VRAM at 4K/16K/32K;
   - batched throughput;
   - in bf16 with FA2.
4. Speed only at 0.5B: untrained L0 and L4 at a new `M500` size preset (L0 laid out like Qwen2.5-0.5B: 24 layers, d 896, 14 heads, 2 KV heads, d_ff 4864, about 494M parameters; L4 parameter-matched to it). Decode ms/token at batch 1 and batch 8, at 4K/32K/128K. Speed does not depend on trained weights. Quality is **not** tested at 0.5B, and the paper says so.
   - The 2026-12-28 bandwidth estimate (3090, 936.2 GB/s): L0 1.11 → 2.78 ms/token from 4K to 128K; L4 about 0.62 ms flat, 1.04 ms if every token reads everything. Ideal kernels, batch 1. The measurement decides.
5. Plan about 15–20 h. Stop at $5. Download every log, then destroy the instance.

## Phase 7: analysis and paper (weeks 12–15)

1. **The paper exit decides the paper's claim (spec §9).**
   - **Pass:** quality within 1% NLL, at least 50% fewer KV reads at 16K, and a better cost–quality curve than B1/B2 (p < 0.05). The paper says "Skimmer works at 40M".
   - **Fail:** the paper reports a mixed or negative result honestly. A clear negative result with good ablations is still publishable.
2. Figures and tables are generated by scripts from the run logs only. No hand-typed numbers.
3. LaTeX draft:
   - abstract, introduction, related work (from the literature review);
   - method, setup, results, ablations;
   - limitations (40M only, T4 training, a single 3090 speed test);
   - AI-use disclosure.
4. **Self-review:** check every claim against a log, every citation against its paper, and every limitation is stated.
5. **Reproducibility package:**
   - tag the code on GitHub;
   - configs, seeds and logs;
   - checkpoints on Hugging Face;
   - one command per table.

## Phase 8: publish (weeks 15–18)

1. **arXiv preprint (cs.LG):** needs the endorser from Phase 0.
2. **TMLR submission** (OpenReview, rolling, double-blind):
   - an anonymized version;
   - LLM use disclosed per TMLR policy;
   - the author takes full responsibility for content.
   - Fits a rigorous small-scale study, because it judges evidence, not scale.
3. Optional: an efficient-ML workshop at NeurIPS, ICLR or ICML. Check each one's dates and AI policy at the time.
4. **Share:** post the paper, code and checkpoints (author's choice of channels).

---

## Budget

| Item | Cost |
|---|---|
| Kaggle, Colab, GitHub Actions, Hugging Face | $0 |
| vast.ai RTX 3090 speed tests | ≤ $5 |
| arXiv, TMLR | $0 |
| **Total** | **≤ $5** |

## Risks and what we do

| Risk | Sign | Action |
|---|---|---|
| GDN kernels fail on the T4 | Phase 2 error | Use the PyTorch chunked fallback. It is slower, so cut runs to 2 seeds at first and add the third later. |
| Planner collapses (always LOCAL or always FULL) | Phase 2 gate | λ penalty, call-rate band and Stage A mode mix; rethink before more quota |
| Segment scores never learn | recall@k < 0.5 | Run the KL ablation, adjust ε |
| Weak baseline | L1 or L0 far worse than the literature | Fix the code; check against fla-hub checkpoints |
| Kaggle quota or queues | Weeks slip | Colab backup; extend the timeline, never cut seeds silently |
| Session dies mid-run | 12 h limit | 30-minute checkpoints and automatic resume, tested in Phase 1 |
| No arXiv endorser | Phase 8 blocked | TMLR on OpenReview needs no endorsement. Keep searching. |
| Skimmer loses | Paper exit fails | Publish the honest negative result with the ablations |
| Skimmer decodes slower than L0 on the GPU | Phase 6 numbers | Report it. Most of the short-context gain comes from MoE's fewer active parameters, so claim speed only where quality holds at 40M. |

## This week (next actions)

1. Author: say yes to Phase 0 (make this folder a git repo plus a public GitHub repo), and run `gh auth login`.
2. Author: start looking for an arXiv endorser.
3. Claude: write the Phase 1 TDD build plan (`docs/superpowers/plans/2026-12-28-skimmer-stage1-core.md`).
