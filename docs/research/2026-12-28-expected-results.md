# Skimmer expected results (estimates, not measurements)

Date: 2026-12-28. Status: pre-training guesses. No Skimmer model has been trained. A paper may only use numbers from logged runs.
Spec: [../specs/2026-12-28-hybrid-architecture-design.md](../specs/2026-12-28-hybrid-architecture-design.md)

## 1. KV reads per decoded token (size S, central mode mix)

Mode mix assumptions (LOCAL, FOCUS k=2, GLOBAL, FULL):
- pessimistic 20/20/20/40
- central 50/25/15/10
- optimistic 60/25/10/5

Segment G=256. Attention is in 1 of 4 layers.

| Context | Pessimistic | Central | Optimistic |
|---|---|---|---|
| 4K | 10.97% of Transformer (9×) | 3.62% (28×) | 2.32% (43×) |
| 16K | 10.26% (10×) | 2.79% (36×) | 1.53% (66×) |
| 32K | 10.14% (10×) | 2.65% (38×) | 1.39% (72×) |

A plain 3:1 hybrid reads 25%. At 16K, Skimmer central is about 9× better than a plain hybrid.

Size S decode traffic (12 layers, width 512, fp16, batch 1; weights about 80 MB):

| Context | Transformer (MB) | Skimmer central (MB) | Speed ceiling |
|---|---|---|---|
| 4K | 178 | 84 | ~2.1× |
| 16K | 473 | 91 | ~5.2× |
| 32K | 866 | 101 | ~8.6× |

Realized speed-up is likely 1.2–3× at 16K+ and none at 4K, because the T4 has no FA2 and gather has overhead.

## 2. Per-goal expectations and odds (my guesses)

| Goal | Mechanism | Expected | Chance |
|---|---|---|---|
| 1 cost/memory: cache size | 3:1 GDN:attention | 4× smaller | 90% |
| 1: pages read per word | Scope Planner | ~36× fewer at 16K, ≤1% loss gap | 60% |
| 1: real speed | fewer reads | 1.2–3× at long context | 30% |
| 2 wasted compute | Skip-MoE zero slots, LOCAL skips attention | 0–15% fewer FLOPs at equal loss | 30% |
| 3 hallucination | shared PK memory (2412.09764) | fewer confident-wrong facts | 35% |
| 3 reasoning | middle group looped ×2 | small gain, multi-step maths | low |
| Overall | — | clear win over same-size L0 | 40% |
| Paper | — | honest preprint, win or lose | 80% |
| Code | — | working prototype | 90% |

Risks:
- 2612.06928: adaptive-compute gains vanish by 100M tokens.
- PK-memory evidence comes from base models up to 8B, not 40M.

## 3. Real-model comparison, 8B shape (Llama 3 8B: 32 layers, 8 KV heads, head dim 128, fp16)

At 32K tokens:

| Design | Cache kept | Cache read per word |
|---|---|---|
| Transformer (Llama style) | 4 GB | 4 GB |
| 3:1 hybrid (Qwen3-Next style) | 1 GB | 1 GB |
| Skimmer | 1 GB | ~0.1 GB |

- Qwen3-Next and Kimi Linear use 3:1 Gated DeltaNet:attention ([Qwen blog](https://qwen.ai/blog?id=qwen3-next)).
- Weights are 16 GB, so at batch 1 the speed gain is small. The gain is large at long context or with batched serving.

## 4. Scale gap

- Llama 3 8B: 15T+ tokens, 1.3M H100 hours ([model card](https://github.com/meta-llama/llama3/blob/main/MODEL_CARD.md)).
- Ours: 40–125M params, a few B tokens, free T4 plus ~$60. That is roughly 20,000× less compute (rough estimate).

We cannot match billion-scale absolute scores. The claim is a same-size, same-compute win, plus a 40M→125M trend. MMLU and GSM8K are near chance at 125M, so we skip them. HellaSwag, PIQA and ARC-e at size M are kept.

## 5. Hypothetical Skimmer-1B vs Llama 3.2 1B (trained the same way, 9T tokens)

- Llama 3.2 1B config: 16 layers, hidden 2048, 8 KV heads, head dim 64, 128K context, 1.23B params ([config](https://huggingface.co/unsloth/Llama-3.2-1B/raw/main/config.json)).
- Training: 370K H100 hours, up to 9T tokens ([model card](https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/MODEL_CARD.md)).
- KV per token: Llama 32 KiB; Skimmer 8 KiB (4 attention layers).

| Item | Llama 3.2 1B | Skimmer 1B (estimate) |
|---|---|---|
| Cache at 128K | 4.29 GB | 1.07 GB |
| Longest text on 6 GB GPU | ~90K tokens | ~360K (still trained to 128K) |
| Users on 16 GB GPU at 32K | 11 | 44 |
| Speed ceiling, batch 1 | — | 1.1× at 8K, 1.42× at 32K, 2.62× at 128K |
| Weights | 2.5 GB | 2.5 GB |
| Training cost | 370K H100 h | about the same |

Base benchmarks (Llama real, Skimmer estimated range, chance Skimmer matches within 1 point or beats):

| Test | Llama 3.2 1B | Skimmer 1B | Chance |
|---|---|---|---|
| MMLU (5-shot) | 32.2 | 31–35 | 65% |
| ARC-Challenge | 32.8 | 31–36 | 65% |
| AGIEval English | 23.3 | 22–25 | 60% |
| SQuAD | 49.2 | 45–51 | 50% |
| DROP | 28.0 | 26–30 | 50% |
| Needle in Haystack | 96.8 | 90–98 | 55% |

Thought experiment only. We cannot train a 1B model on 9T tokens.

## 6. Context window and session memory

- **Context window:** not reduced. The maximum length is still set by the training length. The same GPU fits 4× longer text. Extrapolation beyond the training length (NoPE + GDN) is untested.
- **Session memory (one chat):** nothing is deleted. Attention layers keep the full cache, and the planner can pick FOCUS or FULL at any time. The risk is that the planner fails to look (recall tests). GDN summary layers blur old detail, but the attention layers keep the exact text.
- **Across sessions:** no memory, same as today. The PK fact table learns only in training.

## 7. Stage-3 reference: Qwen2.5-0.5B (A)

- Config: 24 layers, hidden 896, 14 Q / 2 KV heads, head dim 64, 32K context, 0.49B params ([config](https://huggingface.co/Qwen/Qwen2.5-0.5B/raw/main/config.json)). 18T private tokens ([report](https://arxiv.org/abs/2412.15115)).
- KV per token: 2×24×2×64×2 B = 12 KiB, so 0.4 GB at 32K. Weights about 1 GB (bf16).
- Skimmer 0.5B with 2 KV heads (6 attention layers): 3 KiB per token, so about 4× more users per GPU.
- Batch-1 speed ceiling against A: about 1.4× at 32K.
- Data for B and C: about 1,800× fewer tokens than A, so a large knowledge gap to A is expected and comes from the data.

