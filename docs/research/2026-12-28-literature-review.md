# Literature Review: Cutting LLM inference cost by changing how the model works

Generated: 2026-12-28
Review type: scoping review (not systematic: one screener, no second rater, no pre-registered protocol)
Search window: 2023-05 to 2026-12-28
Databases: alphaXiv index (covers arXiv), arXiv API for metadata
Library: [papers/README.md](../../papers/README.md) (70 PDFs in 6 folders). BibTeX: [references.bib](references.bib). Short prior-art note: [2026-12-28-related-work.md](2026-12-28-related-work.md).

## Research Question

- **System:** decoder-only language models in the 5M–125M range, trained from scratch on free T4 GPUs.
- **Method:** architectural changes that cut per-token compute and memory reads during decoding: hybrid linear attention, learned sparse or conditional attention, skip-compute and looping, memory layers.
- **Comparison:** a Transformer++ of the same size, and static hybrids at the same parameter count.
- **Metrics:** KV-cache tokens read per decoded token, FLOPs per token, wall-clock decode speed, validation loss and perplexity, recall (MQAR, RULER/NIAH), factual QA.

Sub-question for Skimmer: has anyone already trained a planner that picks one of several attention reading levels, holds the choice over a span, and can skip attention fully inside a GDN hybrid?

## Search Strategy

Six semantic searches on alphaXiv, one per theme, plus title lookups for known papers. Citation chasing came from the related-work sections of ODA, LoGo, Switch Attention, L2A and NSA. The search log is at the end.

## Inclusion and Exclusion Criteria

**Include:**
- An architecture or training change that reduces inference compute, KV reads or KV memory.
- Or evidence on how hybrid, looped or memory models behave.
- Or theory on hallucination from limited memory.

**Exclude:**
- Pure quantization or pruning of weights (the user excluded these).
- Training-free serving tricks with no architectural lesson, unless they set a baseline we must beat.
- Vision-only or speech-only work.

**Screening:**
- 71 unique candidates found.
- 1 non-arXiv handle removed.
- 70 kept after title and abstract screening.
- 7 read in full: NSA, LoGo, Switch Attention, L2A, Declarative Attention, On-Demand Attention, and Accelerating Hybrid Decoding.
- 5 more checked for setup and scale in the PDF: Gated DeltaNet, YOIO, AHA, Meta-Attention, KSA V2.

## Evidence Summary

All 70 are preprints on arXiv. Peer-review status is not checked, except L2A, which states ICML 2026. The extraction table below covers the high-relevance papers. Every paper has a one-line takeaway in the library index.

| Study | Design | Scale / data | Method | Comparator | Key finding | Limits for us |
|---|---|---|---|---|---|---|
| Gated DeltaNet 2412.06464 | from scratch | 1.3B, 100B tok FineWeb-Edu | gated delta rule | Mamba2, DeltaNet | best LM + recall among the linear RNNs tested | none; our base layer |
| Hybrid linear analysis 2507.06457 | 72-model sweep | 340M/20B tok, 1.3B/100B tok | ratio sweep | full attention | recall improves sharply below 3:1 linear:full | recall, not speed |
| Rethinking efficient attn 2606.15378 | mechanism study | several hybrids | SWA size, NoPE | RoPE hybrids | retrieval lives in full layers; NoPE on full layers helps | — |
| NSA 2502.11089 [F] | from scratch | 27B MoE, 270B tok | compress + select + window, gated sum | full attn | ≥ full attn on benchmarks; 11.6× decode at 64K | all branches run every step |
| YOIO 2606.06467 | dense pretrain (125k steps × 8M tok) then sparse adaptation, on YOCO | 32K adaptation | one indexer shared by layers | per-layer token sparse | 7.6× decode at 128K | needs KV-sharing backbone |
| IndexCache 2603.12201 | retrofit | 30B DSA | reuse top-k across layers | DSA | 75% indexers removed, 1.48× decode | retrofit |
| Lease 2612.21489 | training-free | Llama-3.1-8B, 128K | certified route reuse over time | per-step routing | exact routes at 4.5% scoring; 1.28× decode | heuristic reuse is 77–94% exact |
| LoGo 2608.29539 [F] | from scratch | 200M–3.3B | local always + gated global | Transformer, static hybrids | beats both at 0.5 global ratio; better RULER | 2 modes; window-local, not RNN |
| Switch Attention 2603.26380 [F] | continued pretraining | 1.5B/3B | full vs SWA per token per layer | static 3:1, 6:1 | ~13% full; 4.4× less KV at 32K | needs a pretrained base |
| L2A 2603.17484 [F] | continued pretraining | Qwen 1.5B–8B | router invokes global after SWA | long-context CPT | ~80% skip, within 3% | decode gain small; KV kept |
| AHA 2512.22562 | SFT of a pretrained model (1 epoch Tulu-v3) | not from scratch | per-head full vs SWA-256 | full attn | up to 93% full ops replaced, no loss | per head |
| Meta-Attention 2605.28384 | tiny-LM prototype | char-level, 2 layers, D=128, 2,000 steps | Bayesian 3-way routing (full / linear / SWA) | prior-free router | 25.1% vs 59.3% projected FLOPs | Phase 1 only, no scale |
| On-Demand Attention 2609.20734 [F] | head on frozen model | several, incl. hybrids | local pass then recall head, recompute | full, local | 2.65× decode at 512K | recompute; 13% slower at 4K |
| Declarative Attention 2609.02737 [F] | prompting | Gemma-4-31B, Qwen-3.6-27B | model writes global/focus/local tags | full attn | 45.8% / 19.6% fewer attended tokens, −1.40 / −2.10 pp | untrained; extra tokens |
| KSA V2 2610.18654 | continued pretraining | 1.9B MHA, 4B GQA | summary tokens as memory + indexer | Hybrid KSA, Full | 1.9B beats Full on retrieval | adapted, not from scratch |
| MoE++ 2410.07348 | from scratch | see paper | zero / copy / constant experts | vanilla MoE | 1.1–2.1× expert throughput | — |
| Fast and Slow Thinking 2612.06928 | 50 runs, 3 seeds | ~4.07B tok | 19 adaptive designs | vanilla MoE | most lose after 20–30M tok; Loop-MoE + skip wins | small scale |
| Sparse layers for looping 2605.09165 | scaling study | several | looped dense vs looped MoE | standard | only looped MoE scales | — |
| SMELT 2609.01343 | scaling, matched budgets | to 54B | middle layers looped twice | unlooped MoE | 6.8–18% training FLOPs saved | — |
| Memory Layers at Scale 2412.09764 | scaling | to 128B mem, 1T tok | memory layers | dense, MoE | beats dense with 2× compute; best on facts | needs large scale |

"See paper" means the abstract does not give the number. Fill these in from the PDF before you cite them.

## Thematic Synthesis

### T1. Hybrids are the settled base (high confidence)
- Several independent sweeps agree:
  - linear:full ratios of 3:1 to 6:1 keep recall near a Transformer [2507.06457];
  - full layers carry retrieval [2606.15378, 2612.01267, 2612.28608];
  - NoPE on the full layers helps [2606.15378, 2612.18111].
- Skimmer's backbone choice (GDN + NoPE attention at 3:1) is well supported. It is not novel.

### T2. Choosing *when* to read globally works, per token (high confidence)
- Five groups show that most tokens do not need global attention:
  - 80% skip [2603.17484];
  - 87% skip [2603.26380];
  - up to 93% of full attention operations replaced [2512.22562];
  - 50% ratio with better quality [2608.29539].
- LoGo shows this holds when trained from scratch and across scale.
- All of them choose between **two** modes, and the cheap mode is a sliding window.
- Meta-Attention [2605.28384] routes among three modes, but only on a tiny model.
- **What this means for Skimmer:** Skimmer has more modes, and its cheap mode is "no attention" (GDN only). Neither is tested at scale yet.

### T3. Choosing *what* to read is solved by blocks and indexers (high confidence)
- NSA, MoBA, MSA/MSA2, HySparse, LongCat, HiLS, DashAttention and PISA all select KV blocks.
- Lessons for FOCUS:
  - small blocks with a short convolution on the keys route better [2511.11571];
  - a variable number of blocks beats a fixed k [2605.18753];
  - training selection through the LM loss beats auxiliary losses [2607.02980, and NSA §6.1].
- **Conflict:** NSA found an auxiliary KL loss for block scores *worse* than its native gate (3B, Fig. 7). Skimmer's planner first used that kind of KL distillation. **Resolved 2026-12-28:** the spec (§6.2) now trains segment scores through a log-score bias in the forward pass (HiLS/DashAttention style), and KL is only an ablation.

### T4. Reusing a decision across layers and time is known (medium-high confidence)
- **Across layers:** YOIO, IndexCache, HySparse and LongCat.
- **Over time:** Lease and Baton. Lease shows naive reuse gets only 76.8–94.1% of routes exactly right.
- Skimmer holds one plan for all attention layers and for up to 64 tokens. This is a combination of known ideas.
- Skimmer's learned replan signal is untested against Lease-style bounds.

### T5. Segment summaries as an index (medium confidence)
- Landmark, Gist/SSA, KSA and KSA V2 compress each chunk to a summary that acts as an index.
- SSA's "score gists, then unfold top-k" is close to Skimmer's GLOBAL→FOCUS path.
- KSA V2 uses summaries as both memory and indexer.
- Skimmer's segment index is prior art. Cite it as such.

### T6. Adaptive depth and skipping: gains are fragile (medium confidence)
- **Positive:**
  - zero-compute experts help [2410.07348];
  - looped MoE scales when dense looping does not [2605.09165, 2609.40316];
  - looping the middle layers twice saves 6.8–18% of training FLOPs at matched budgets [2609.01343].
- **Negative:**
  - most adaptive-reallocation designs lose their lead after 20–30M tokens [2612.06928];
  - loops refine predictions more than they add reasoning steps [2612.25599].
- **What this means for Skimmer:** keep C3/C4 simple (skip slots + loop twice) and compare at matched FLOPs, as SMELT does.

### T7. Memory layers and hallucination (low-medium confidence at our scale)
- Memory layers help most on facts, but only at large memory and data scale [2412.09764, 2510.02375].
- Theory shows finite memory forces a floor on factual errors [2609.12111, 2610.16233].
- At 5M–125M and a few billion tokens, C5 may show no gain. Treat it as optional.

## Gaps and Limitations

**Open gaps that Skimmer can test:**
1. A trained, from-scratch multi-mode planner (skip / segments / index / full) evaluated at matched compute. Only Meta-Attention routes among more than 2 modes, and only at toy scale.
2. LOCAL that removes attention entirely and relies on the recurrent state. L2A names an SSM as the local path in its future work.
3. A cost-penalized gain target (from ODA) used during pretraining, not on a frozen model.
4. A learned replan signal compared head-to-head with fixed refresh and with Lease-style certified reuse.
5. Small-scale, low-compute evidence. Nearly all rivals run at ≥1B parameters on H100/H800-class GPUs.

**Limits of this review:**
- One database family (arXiv via alphaXiv).
- One screener.
- 63 of 70 papers screened by abstract only.
- Venue and peer-review status not checked for most.
- Some numbers above come from abstracts. Check each one in the PDF before it goes into the paper.

## References

All 70 entries are in [references.bib](references.bib), and links are in [papers/README.md](../../papers/README.md). Cite by arXiv ID until the venue is checked.

## Search Log

| Database | Date searched | Query theme | Filters | Results kept | Export |
|---|---|---|---|---:|---|
| alphaXiv | 2026-12-28 | hybrid linear attention, gated delta networks | none | 11 | papers/01 |
| alphaXiv | 2026-12-28 | native and trainable sparse attention, indexers, route reuse | none | 17 | papers/02 |
| alphaXiv | 2026-12-28 | learned per-token local/global routing | none | 9 | papers/03 |
| alphaXiv | 2026-12-28 | summary tokens, compressed KV, state compression | none | 10 | papers/04 |
| alphaXiv | 2026-12-28 | adaptive compute, looped transformers, MoE skip | none | 15 | papers/05 |
| alphaXiv | 2026-12-28 | memory layers, product keys, hallucination theory | none | 8 | papers/06 |
| arXiv API | 2026-12-28 | id_list of 70 IDs | — | 70 resolved | references.bib |

The exact query strings for the first-session searches were not kept. This log gives the themes only, so the search is not fully reproducible.
