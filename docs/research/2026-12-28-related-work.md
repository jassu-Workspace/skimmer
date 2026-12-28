# Related work for Skimmer (formerly SPH, Scope-Planned Hybrid)

Name note: Transkimmer (Guan et al., ACL 2022, https://aclanthology.org/2022.acl-long.502/) learns to skip tokens layer by layer. The idea is related and the name is similar, so cite it and state the difference: it drops tokens, while Skimmer keeps every token and chooses how much of the cache to read.

Collected 2026-12-28 through alphaXiv search. Full review: [2026-12-28-literature-review.md](2026-12-28-literature-review.md). PDFs: [papers/README.md](../../papers/README.md). BibTeX: [references.bib](references.bib). Links go to alphaXiv. "Read" means the PDF was checked for this note; "Listed" means only the abstract was seen. Re-check every claim before citing it in the paper.

## 1. Cost and memory: hybrid linear-attention backbones

| Paper | ID | Status | What it does | Relation to Skimmer |
|---|---|---|---|---|
| Gated Delta Networks (Yang et al.) | [2412.06464](https://www.alphaxiv.org/abs/2412.06464) | Listed | Gated delta-rule linear attention | Our C1 layer |
| Gated DeltaNet-2 (NVIDIA) | [2605.22791](https://www.alphaxiv.org/abs/2605.22791) | Listed | Decouples erase and write in GDN | Possible later upgrade of C1 |
| Hybrid ratio study | [2507.06457](https://www.alphaxiv.org/abs/2507.06457) | Read earlier | Linear:full ratio 3:1–6:1 cuts the KV cache 4–7× | Basis for our 3:1 ratio |
| NoPE / laziness in hybrids | [2606.15378](https://www.alphaxiv.org/abs/2606.15378) | Read earlier | Full attention carries retrieval; NoPE helps | Basis for C2 |
| How recurrent and attention layers divide labor | [2612.01267](https://www.alphaxiv.org/abs/2612.01267) | Listed | Probes which layer type does recall in hybrids | Analysis method for our paper |
| How hybrid LMs use attention and state for memory | [2612.28608](https://www.alphaxiv.org/abs/2612.28608) | Listed | Same question, MBZUAI | Analysis method |
| Depth Hybrid Attention | [2612.09634](https://www.alphaxiv.org/abs/2612.09634) | Listed | A newer hybrid layout | Possible baseline |
| Accelerating hybrid decoding without retraining (RIKEN) | [2611.06133](https://www.alphaxiv.org/abs/2611.06133) | Read | Per-layer window + Quest budget found by NSGA-II; slower below 32K–64K | Shows weight reads dominate short-context decode |

## 2. Cost and memory: reading less of the KV cache

| Paper | ID | Status | What it does | Relation to Skimmer |
|---|---|---|---|---|
| Native Sparse Attention (DeepSeek) | [2502.11089](https://www.alphaxiv.org/abs/2502.11089) | Read | 3 branches (compressed blocks, top-n selected blocks, sliding window), all computed for every query, mixed by a sigmoid gate | **Closest in parts:** GLOBAL ≈ compression, FOCUS ≈ selection, window ≈ local. Skimmer picks one mode per span and can skip attention entirely; NSA always runs all three |
| MoBA (Moonshot) | [2502.13189](https://www.alphaxiv.org/abs/2502.13189) | Listed | Block-attention routing | FOCUS baseline idea |
| MiniMax Sparse Attention 1 and 2 | [2606.13392](https://www.alphaxiv.org/abs/2606.13392), [2612.07395](https://www.alphaxiv.org/abs/2612.07395) | Listed | Frontier-scale sparse attention | Context |
| You Only Index Once (Microsoft) | [2606.06467](https://www.alphaxiv.org/abs/2606.06467) | Listed | One routing index shared across layers | **Prior art for our shared plan across layers** |
| IndexCache | [2603.12201](https://www.alphaxiv.org/abs/2603.12201) | Listed | Reuses the sparse index across layers | Same point |
| Lease: certified route reuse | [2612.21489](https://www.alphaxiv.org/abs/2612.21489) | Listed | Reuses sparse routes across decode steps | **Prior art for holding a plan over time** |
| Hashed Challengers route reuse | [2612.21712](https://www.alphaxiv.org/abs/2612.21712) | Listed | Reuses routes across depth and position | Same point |
| Kwai Summary Attention 1 and 2 | [2604.24432](https://www.alphaxiv.org/abs/2604.24432), [2610.18654](https://www.alphaxiv.org/abs/2610.18654) | Listed | One learned summary token per chunk | **Prior art for our GLOBAL segment index** |
| Summary tokens as memory and index | [2612.ksa-v2-summary-tokens-as-memory-and-index](https://www.alphaxiv.org/abs/2612.ksa-v2-summary-tokens-as-memory-and-index) | Listed | Summary tokens guide sparse selection | Same point |
| Landmark Attention | [2305.16300](https://www.alphaxiv.org/abs/2305.16300) | Listed | Landmark token per block for retrieval | Older prior art for the index |
| Simplified Sparse Attention via Gist Tokens (Stanford) | [2604.20920](https://www.alphaxiv.org/abs/2604.20920) | Listed | Gist tokens as sparse index | Same point |

## 3. Cost and memory: deciding when to read globally (the closest rivals)

| Paper | ID | Status | Decision | Trained how | Result |
|---|---|---|---|---|---|
| **Declarative Attention** (KAIST, DeepMind) | [2609.02737](https://www.alphaxiv.org/abs/2609.02737) | Read | Model writes `<global>/<focus>/<local>` tags in text | Zero-shot prompting | 45.8% (Gemma-4-31B) and 19.6% (Qwen-3.6-27B) fewer attended tokens per response, −1.40 / −2.10 pp (abstract); native training left as future work |
| **On-Demand Attention** | [2609.20734](https://www.alphaxiv.org/abs/2609.20734) | Read | Local pass first, recall head decides to recompute with full | Head only, frozen backbone (incl. Qwen3.5 hybrids) | Near-full RULER at ~30–70% full calls; 2.65× decode at 512K; 13% slower at 4K |
| **Switch Attention** (PKU, Huawei) | [2603.26380](https://www.alphaxiv.org/abs/2603.26380) | Read | Full vs. SWA, per token, per layer | Continued pretraining, 1.5B/3B | ~13% full ratio; 4.4× less KV access at 32K |
| **LoGo** (ByteDance Seed) | [2608.29539](https://www.alphaxiv.org/abs/2608.29539) | Read | Local always, gated global added per token per layer, budget controller | **From scratch**, 200M–3.3B | Matches or beats Transformer at 0.5 global ratio; better RULER |
| **L2A** (AWS, ICML 2026) | [2603.17484](https://www.alphaxiv.org/abs/2603.17484) | Read | Local first, router invokes global per token per layer | Continued pretraining on Qwen 1.5B–8B | ~80% tokens skip global, within 3% of full; names SSM-as-local and adding sparse KV selection as future work |
| Learning When Not to Attend Globally (AHA, UCSB) | [2512.22562](https://www.alphaxiv.org/abs/2512.22562) | Listed | Per token, per head global vs. SWA | Fine-tuning | — |
| Meta-Attention | [2605.28384](https://www.alphaxiv.org/abs/2605.28384) | Listed | Bayesian router picks full / linear / SWA per token (3 modes) | Tiny LM prototype only | 25.1% vs 59.3% projected FLOPs; **prior art for >2 modes** |
| Post-Boundary Bridge | [2606.02680](https://www.alphaxiv.org/abs/2606.02680) | Listed | Local vs. global between global layers | — | — |

## 4. Wasted compute per token: skipping and looping

| Paper | ID | Status | Relation to Skimmer |
|---|---|---|---|
| Mixture-of-Depths (DeepMind) | [2404.02258](https://www.alphaxiv.org/abs/2404.02258) | Listed | Token skips whole blocks |
| MoE++ zero-computation experts | [2410.07348](https://www.alphaxiv.org/abs/2410.07348) | Listed (not an exact title match; verify) | Basis for C3 skip slots |
| Fast and Slow Thinking in AI (Loop-MoE) | [2612.06928](https://www.alphaxiv.org/abs/2612.06928) | Read earlier | Basis for C3+C4; early exit loses past ~30M tokens |
| SMELT: compute-matched MoE looped Transformers | [2609.01343](https://www.alphaxiv.org/abs/2609.01343) | Listed | Compute-matched loop evaluation; method to copy |
| Scaling Laws for Looped MoE (Meta) | [2609.40316](https://www.alphaxiv.org/abs/2609.40316) | Listed | Loop + MoE scaling |
| Sparse Layers are Critical to Scaling Looped LMs | [2605.09165](https://www.alphaxiv.org/abs/2605.09165) | Listed | Supports MoE inside the loop |
| Do Loops Count as Reasoning Steps? | [2612.25599](https://www.alphaxiv.org/abs/2612.25599) | Listed | What each loop computes |

## 5. Hallucination: memory layers for facts

| Paper | ID | Status | Relation to Skimmer |
|---|---|---|---|
| Memory Layers at Scale (Meta) | [2412.09764](https://www.alphaxiv.org/abs/2412.09764) | Read earlier | Basis for C5; gains needed millions of keys and 1T tokens |
| Fast-weight Product Key Memory (Sakana) | [2601.00671](https://www.alphaxiv.org/abs/2601.00671) | Listed | PKM variant |
| Pretraining with hierarchical memories (Apple) | [2510.02375](https://www.alphaxiv.org/abs/2510.02375) | Listed | Long-tail facts in memories |
| Memory Attention | [2609.28399](https://www.alphaxiv.org/abs/2609.28399) | Listed | Token-indexed memory |
| Rate-distortion limit on factual hallucination | [2609.12111](https://www.alphaxiv.org/abs/2609.12111) | Listed | Theory for why compressed weights hallucinate |

## 6. What this means for Skimmer (honest)

**Already published, so not our claim:**
- Per-token learned local/global routing: Switch Attention, LoGo, L2A, AHA.
- Compressed + selected + window branches: NSA.
- Segment summary index: Kwai Summary Attention, Landmark, Gist.
- Sharing one index across layers: YOIO, IndexCache.
- Reusing a route across decode steps: Lease, Hashed Challengers.
- Model-declared global/focus/local: Declarative Attention, prompted and not trained.

**What still looks open (to confirm before drafting):**
1. One trained planner that picks among four costs at once (skip / segments / index / full). Most rivals choose between two (local vs. full); NSA computes all three every step; Meta-Attention routes among three but only on a tiny prototype.
2. LOCAL means skipping the attention layers entirely and relying on the GDN state. L2A names an SSM as the local path as future work, and LoGo and Switch use a sliding window.
3. Supervising the planner with measured per-mode gain minus cost (On-Demand Attention style), but trained from scratch inside the architecture.
4. A plan held for a span with a learned replan signal, instead of a fixed refresh.

**Biggest threats:**
- **LoGo** is trained from scratch at 200M–3.3B. A reviewer will ask why Skimmer beats LoGo. **Add LoGo-style routing as baseline B4** on the same backbone.
- **L2A** names our combination (an SSM as the local path, plus sparse KV selection) as future work. Someone may publish it first, so speed matters.
- The novelty is a combination of known parts. The paper must show the combination beats each part alone, which the ladder and baselines are designed to test.

**Action items for the design:**
- Add baseline B4: LoGo-style per-token gated global, two modes, same backbone.
- Add an ablation where FOCUS and GLOBAL are removed (two modes only), which isolates the four-way choice.
- Done 2026-12-28: segment scores trained by the LM loss through a log-score bias (NSA §6.1 found aux-KL selection worse); KL kept as an ablation.
- Cite NSA, LoGo, Switch, L2A, DA and ODA as the core related work.
