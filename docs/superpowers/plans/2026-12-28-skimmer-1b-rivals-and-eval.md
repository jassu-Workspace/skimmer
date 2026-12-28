# Phase 1b + 1c eval: planner rivals, ablations and the eval harness — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build every planner rival and ablation the spec names, plus the code that scores all models (quality, recall, facts, arithmetic, speed), so Phases 2–5 only train and run.

**Architecture:** Rivals are other ways to build a `Plan`, chosen by one new config field and dispatched in `SkimmerLM._make_plan`; the L4 backbone stays the same (spec §7 "same L3 backbone, Stage A weights shared"). Eval is three small modules: synthetic task generators, a scorer that works on any model through one parallel forward (no decoding needed), and a thin lm-evaluation-harness adapter. A synthetic shard writer plus one train flag adds the 10% synthetic mix.

**Tech Stack:** Python 3.11+, PyTorch ≥2.6, pytest, numpy; `tokenizers==0.23.3` and `lm-eval` (pinned at build time) as an optional `eval` extra only.

**Spec:** `docs/specs/2026-12-28-hybrid-architecture-design.md` (§6.2 planner, §7 ladder, baselines, metrics; §13 calls). Earlier plan: `2026-12-28-skimmer-stage1-core.md`; rulings: `2026-12-28-skimmer-stage1-core-ledger.md`.

## Global Constraints

- Mode ids LOCAL=0, FOCUS=1, GLOBAL=2, FULL=3 (`skimmer.config`). sinks=4, local=128, segment G=256, focus_k≤4, hold=64, θ=0.5, ε=0.1.
- Rivals run on the L4 model (planner and segment index present); only the plan differs. B3 bounds: FULL (upper), LOCAL (lower).
- B2 refreshes its top-k pages every **32** steps. B4 = local window always + gated FULL under a budget.
- Two-mode ablation: LOCAL/FULL only. KL ablation: segment-score bias **off**, KL to full-attention mass per closed segment.
- Every reported number comes from a logged run with its seed. Published numbers are never copied. One lm-eval version and setting for all models.
- Held-out biography entities never appear in training text.
- Don't over-engineer: no option without a spec line behind it. CPU tests for everything; GPU numbers come in Phases 2–5.

## Review Focus

1. A rival plan with FOCUS rows but no closed segment (T < G or early tokens) must read only the window, never crash — tested in Tasks 2 and 4.
2. B4's budget must hold per batch (FULL share = budget ± 1 token per row), including budget 0 and 1 — Task 4.
3. KL ablation must leave the LM loss with no path to `focus_logp` (bias off) while the KL still trains the segment keys — Task 5.
4. Scoring must use only the answer tokens (prompt tokens never counted), and count an answer right only if every answer token is the argmax — Task 7.
5. The synthetic mix must be exactly reproducible from (seed, step) and keep resume exact — Task 9.

---

### Task 1: Planner choice in config, B3 fixed bounds

**Files:** Modify `src/skimmer/config.py`, `src/skimmer/model.py`. Create `src/skimmer/rivals.py`, `tests/test_rivals.py`.

**Interfaces:**
- Produces: `ModelConfig.planner: str = "skimmer"`, one of `"skimmer", "b1", "b2", "b3_full", "b3_local", "b4", "two_mode"`; `ModelConfig.seg_kl: bool = False`; `ModelConfig.b4_budget: float = 0.25`.
- Produces: `rivals.make_plan(name, out: PlannerOut, seg_logp, cfg) -> Plan`; `rivals.fixed_plan(B, T, mode, cfg, device) -> Plan` (focus_idx all −1, focus_logp 0).
- `SkimmerLM._make_plan` calls `rivals.make_plan` when `cfg.planner != "skimmer"` and forced `modes` is None.

- [ ] Test `test_b3_full_reads_every_causal_key`: L4 TINY, `planner="b3_full"`; `stats["kv_count"][b, t] == t + 1` and logits equal the same model run with `modes=all FULL`.
- [ ] Test `test_b3_local_reads_nothing`: `planner="b3_local"`; `kv_count` all 0; `mode_hist == [B*T, 0, 0, 0]`.
- [ ] Test `test_unknown_planner_rejected`: `preset(...)` with `planner="x"` raises `ValueError`.
- [ ] Run: `.venv/bin/pytest -q tests/test_rivals.py` → FAIL (no module). Implement. → PASS. Full suite green. Commit.

### Task 2: B2 fixed refresh (Quest-style)

**Interfaces:** `rivals.refresh_plan(seg_logp, cfg, every=32) -> Plan`: FOCUS everywhere; top-k segments chosen at t % 32 == 0 and held. Reuse `hold_plan(full FOCUS modes, seg_logp, replace(cfg, hold=every))`.

- [ ] Test `test_b2_refreshes_every_32`: T=600, G=16 test cfg; `focus_idx[:, t]` equals `focus_idx[:, 32*(t//32)]` for all t; at each refresh point it equals top-k of `seg_logp` there.
- [ ] Test `test_b2_before_first_segment_is_window_only`: rows with t < G have focus_idx −1 and `kv_count` equals the window count.
- [ ] RED → implement → GREEN → suite → commit.

### Task 3: B1 per-step gate and the two-mode ablation

**Interfaces:** `rivals.two_mode_plan(out, seg_logp, cfg, hold: bool) -> Plan`: mode = FULL if `mode_logits[..., FULL] > mode_logits[..., LOCAL]` else LOCAL. `b1` = `hold=False` (decided at every token, no span hold); `two_mode` = `hold=True` (spans held with replan, via `hold_plan`).

- [ ] Test `test_two_mode_uses_only_local_and_full`: both names give `mode_hist[FOCUS] == mode_hist[GLOBAL] == 0`.
- [ ] Test `test_b1_can_switch_every_token`: logits forced to alternate per token → modes alternate; `two_mode` with the same logits keeps one mode per 64-token span.
- [ ] RED → implement → GREEN → suite → commit.

### Task 4: B4 LoGo-style gated global with a budget

**Interfaces:** `rivals.logo_plan(out, cfg) -> Plan`: gate score = `mode_logits[..., FULL] - mode_logits[..., LOCAL]`; per row, the top `round(b4_budget * T)` tokens are FULL, the rest are window-only (FOCUS with no segment, which `build_planned_mask` reads as window only).

- [ ] Test `test_b4_meets_budget`: budgets 0, 0.25, 1 → FULL count per row == round(budget·T).
- [ ] Test `test_b4_window_rows_read_sinks_and_local`: non-FULL rows have `kv_count == min(t+1, sinks + local)` (window only).
- [ ] RED → implement → GREEN → suite → commit.

### Task 5: KL-distilled segment scores (ablation)

**Interfaces:** `planner.kl_segment_loss(q, k, seg_logp, G, rows) -> Tensor`: target = full causal attention mass of the first attention layer (q, k from its `_qkv`, heads averaged), summed per closed segment and renormalized, at span-start rows `rows` only (keeps memory O(rows·T)); loss = KL(target ‖ p_seg). With `cfg.seg_kl`, `_make_plan` zeroes `focus_logp` (bias off, detached) and `forward` adds the KL to `aux_loss`.

- [ ] Test `test_kl_zero_when_scores_match_target`: feed seg_logp = log(target) → loss ≈ 0.
- [ ] Test `test_kl_ablation_bias_off_keys_still_learn`: `seg_kl=True`; mask bias columns are 0; `aux_loss.backward()` gives nonzero grad on the planner query weights.
- [ ] RED → implement → GREEN → suite → commit.

### Task 6: Synthetic task generators

**Files:** Create `src/skimmer/synthetic.py`, `tests/test_synthetic.py`.

**Interfaces:** each returns `list[Example]`, `Example(prompt: str, answer: str)` (text tasks) or token-id tensors for MQAR; all take `seed`.
- `mqar(n, n_pairs, vocab, seed) -> (inputs, targets_mask)` (Zoology-style key-value recall in token ids).
- `niah(n, length_words, n_keys, seed)`: haystack text, one or more "the magic number for X is N" needles, query one key.
- `var_track(n, hops, seed)`: "a = 5. b = a. c = b. ... What is c?" multi-hop.
- `biographies(n_people, seed) -> (train_texts, heldout_questions)`: 6 attributes per person; questions only on held-out people (split by person, disjoint).
- `arithmetic(n, steps, seed)`: multi-step `+ - *` on small ints with the result. `state_track(n, steps, seed)`: permutation of 3 boxes, final position.

- [ ] Test `test_generators_deterministic`: same seed → identical; different seed → different.
- [ ] Test `test_answers_are_correct`: each generator's answer recomputed by an independent checker in the test.
- [ ] Test `test_heldout_people_absent_from_training_text`: no held-out name appears in any train text.
- [ ] RED → implement → GREEN → suite → commit.

### Task 7: Scorer (one parallel forward, any model)

**Files:** Create `src/skimmer/evaluate.py`, `tests/test_evaluate.py`.

**Interfaces:**
- `answer_logprobs(model, ids: Tensor, answer_mask: Tensor, **fwd) -> (sum_logp (B,), all_argmax_right (B,), top_prob (B,))`.
- `score_examples(model, tok, examples, **fwd) -> {"accuracy", "confident_wrong", "n"}`; confident-wrong = wrong with mean answer-token top prob > 0.5.
- `loglikelihood(model, ctx_ids, cont_ids) -> (logp, is_greedy)` for lm-eval.
- `**fwd` passes `modes`/`plan` so every rival is scored the same way.

- [ ] Test `test_answer_logprobs_match_manual`: TINY model; equals a hand loop of `log_softmax` gathers over answer positions only.
- [ ] Test `test_prompt_tokens_not_counted`: changing logits at prompt positions does not change the score.
- [ ] Test `test_accuracy_needs_every_answer_token`: model patched to be right on all but one answer token → not counted right.
- [ ] RED → implement → GREEN → suite → commit.

### Task 8: lm-evaluation-harness adapter

**Files:** Create `src/skimmer/lm_eval_adapter.py`, `tests/test_lm_eval_adapter.py`. Modify `pyproject.toml`: `eval = ["tokenizers==0.23.3", "lm-eval==<latest checked on PyPI at build time>"]`.

**Interfaces:** `SkimmerEvalLM(lm_eval.api.model.LM)` with `loglikelihood` and `loglikelihood_rolling` built on Task 7's `loglikelihood`; `generate_until` raises NotImplementedError (all spec tasks — HellaSwag, PIQA, ARC-e, LAMBADA, WinoGrande — are loglikelihood tasks). Batched by length.

- [ ] Test (`pytest.importorskip("lm_eval")`) `test_adapter_loglikelihood_matches_scorer` on a TINY model and the test tokenizer from `tokenizers`.
- [ ] Test `test_rolling_equals_sum_over_windows` for a text longer than `--seq`.
- [ ] RED → implement → GREEN → suite → commit. CI installs only `[test]`, so these skip there; record that.

### Task 9: 10% synthetic training mix

**Files:** Create `tools/make_synth.py`. Modify `src/skimmer/train.py`, `tests/test_train.py`.

**Interfaces:** `python tools/make_synth.py --tokenizer DIR/tokenizer.json --out DIR --tokens 300000000 --seed 0` writes `synth_000.bin` (recall, biography train texts, arithmetic, state tracking; EOS-separated) and adds `"synth_shards"` to `meta.json`. `train.py --synth_frac 0.1` (in run_args): each micro-batch row comes from synth with prob 0.1, drawn from the per-step generator.

- [ ] Test `test_synth_fraction_and_resume`: fake synth shard of a constant token; over 200 rows the synth share is 10% ± 4%; the exact-resume test still passes with `--synth_frac 0.1`.
- [ ] Test `test_make_synth_writes_meta`: tiny run with a test tokenizer → shard exists, ids < vocab, meta updated.
- [ ] RED → implement → GREEN → suite → commit.

### Task 10: Speed and memory benchmark

**Files:** Create `tools/bench.py`, `tests/test_bench.py`.

**Interfaces:** `bench(size, arch, lengths, device) -> list[dict]` with `{"arch", "len", "decode_ms_per_token", "peak_mem_bytes", "kv_bytes_per_token"}`; prefill by parallel forward, then time 32 `step` calls. L4 uses a plan from the parallel planner pass (online planning in `step` is Phase 2 work, ledgered in 1a). `kv_bytes_per_token` from `counters.kv_bytes`.

- [ ] Test `test_bench_smoke_cpu`: TINY L0 and L4, length 300 → finite positive numbers; L4 `kv_bytes_per_token` ≤ L0's.
- [ ] RED → implement → GREEN → suite → commit.

## Closing checks

- `.venv/bin/ruff check src tests tools && .venv/bin/pytest -q` → exit 0.
- `tools/ci_wait.sh` → CI PASS.
- Delivery gate: ponytail-review and securitymaxxing diff on the branch; update STATUS and the ledger.

## Out of scope (named, not built)

- Stage B/C planner training and the λ sweep (Phase 4).
- Online planning inside `step` and fla kernel wiring (Phase 2).
- SWDE, FDA, SQuAD and the Stage-3 0.5B tests (only if Stage 3 runs).
