# SDD ledger — plan: /home/jas/Desktop/Advanced-Transformer Architecture/docs/superpowers/plans/2026-12-28-skimmer-stage1-core.md
Setup: Ruling: tests run only in GitHub Actions via tools/ci_wait.sh (author rule: nothing runs on the laptop) — every RED/GREEN check is a CI run — cost if wrong: slower loop (~2-4 min per check).
Setup: Ruling: spec §6.2 updated with the author-approved planner input (h_pre + E(x_t), first attention layer's segment index) — approved 2026-12-28 "approved, start building phase 1a" — cost if wrong: planner sees shallower features than the final state.
Setup: Ruling: author's plan approval taken as consent to commit and push to the feature branch skimmer-stage1-core (plan steps say commit; Task 1 says push to a branch); never to main — cost if wrong: author wanted manual commits.
Pre-flight: T5 Attention.forward(x, attn_mask) vs T12 adds local_rows — T12 is declared as a modification; consistent.
Pre-flight: T3 counters.kv_tokens consumed by T12 kv_count check — same signature; consistent.
Pre-flight: T2 ModelConfig/preset/run_order consumed by T7, T9, T14, T15 — consistent.
Pre-flight: T11 SegmentIndex + closed_segments consumed by T12/T13 — consistent.
Pre-flight: T13 Plan(modes, focus_idx, focus_logp) consumed by T12 build_planned_mask args and T14 — consistent.
Task 1: Ruling: version check compares (major, minor) ints, not strings — "2.11" >= "2.6" is False as text — cost if wrong: none.
Task 1: Ruling: CI also runs `ruff check` — author rule requires lint — cost if wrong: lint noise.
Task 1: Ruling: numpy added to test extras — torch warns "Failed to initialize NumPy" without it; TDD needs pristine output — cost if wrong: one extra test dependency.
Task 1: complete (commits 0f5531b..462b9ec, tests: tools/ci_wait.sh → exit 0 — CI PASS (462b9ec986467e0c952d58a6cace3b4f09d6b6f0) (log: task-1-tests.log))
Task 2: Ruling: test_s_is_about_40m and test_xs_is_about_5m moved to Task 7 — they need a real model; count_params is tested on a toy module here — cost if wrong: size presets unchecked until Task 7.
Task 2: Ruling: author approved running unit tests locally ("Yes, run locally", 2026-12-28); local pytest is the per-step check, CI on push stays the final gate; training stays on Kaggle — cost if wrong: none.
Task 2: Ruling: ruff pinned to 0.17.8 and skimmer set as known-first-party — local and CI ruff disagreed on import order — cost if wrong: none.
Task 2: complete (commits 462b9ec..c503a7b, tests: bash -c '.venv/bin/ruff check src tests && .venv/bin/pytest -q' → exit 0 — 20 passed in 0.68s (log: task-2-tests.log))
Task 3: Ruling: flops_forward and test_flops_match_counter move to Task 7 — they need a real model forward pass — cost if wrong: FLOP counter unchecked until Task 7.
Task 3: Ruling: mode ids LOCAL/FOCUS/GLOBAL/FULL live in config.py (shared by counters, attention, planner) — cost if wrong: none.
Task 3: complete (commits c503a7b..c1d8d53, tests: bash -c '.venv/bin/ruff check src tests && .venv/bin/pytest -q' → exit 0 — 25 passed in 0.73s (log: task-3-tests.log))
Task 4: complete (commits c1d8d53..4ac086e, tests: bash -c '.venv/bin/ruff check src tests && .venv/bin/pytest -q' → exit 0 — 29 passed in 0.71s (log: task-4-tests.log))
Task 5: Ruling: added KVCache.empty(batch, cfg, max_len) constructor — tests and decode need a preallocated cache — cost if wrong: none.
Task 5: complete (commits 4ac086e..d4f13e9, tests: bash -c '.venv/bin/ruff check src tests && .venv/bin/pytest -q' → exit 0 — 34 passed in 0.85s (log: task-5-tests.log))
Task 6: Ruling: GDN functions take the log-decay g (as fla does), not alpha — better numerics and drop-in with fla kernels — cost if wrong: none (alpha = exp(g)).
Task 6: Ruling: GDN layer mirrors fla v0.6.2 GatedDeltaNet names and math (q/k/v_proj, short conv k=4 + SiLU, L2 q/k, beta=sigmoid, g=-exp(A_log)*softplus(a+dt_bias), gated RMSNorm, o_proj) with expand_v=1 (value dim = head_dim) — Phase 2 can swap in fla kernels without changing weights; expand_v=1 keeps small models simple — cost if wrong: lower GDN capacity than fla default (expand_v=2).
Task 6: Note: fla naive_recurrent_gated_delta_rule takes (q, k, v, beta, g) — beta before g — while chunk kernels take (q, k, v, g, beta); this likely broke the T4 correctness comparison.
Task 6: complete (commits d4f13e9..4b7e07e, tests: bash -c '.venv/bin/ruff check src tests && .venv/bin/pytest -q' → exit 0 — 44 passed in 1.11s (log: task-6-tests.log))
Task 7: complete (commits 4b7e07e..621994e, tests: bash -c '.venv/bin/ruff check src tests && .venv/bin/pytest -q' → exit 0 — 54 passed in 13.22s (log: task-7-tests.log))
Task 8: Ruling: Switch balance loss over all 2E slots with f = share of top-k choices (sums to 1), so a uniform router gives exactly balance_w; tested as "uniform equals balance_w and a skewed router is larger" — cost if wrong: balance loss scale differs from MoE++.
Task 8: complete (commits 621994e..37357fa, tests: bash -c '.venv/bin/ruff check src tests && .venv/bin/pytest -q' → exit 0 — 59 passed in 14.44s (log: task-8-tests.log))
Task 9: Ruling (bug found in Task 2): run_order with n_groups=2 and loop referenced a missing group; now the only physical group runs twice ([0, 0]); pkm_blocks preset now indexes the middle of the 4(g-1) physical layers — test_tiny_looped_presets_build_models RED→GREEN — cost if wrong: none.
Task 9: complete (commits 37357fa..8a063a3, tests: bash -c '.venv/bin/ruff check src tests && .venv/bin/pytest -q' → exit 0 — 68 passed in 24.96s (log: task-9-tests.log))
Task 10: complete (commits 8a063a3..8faa39e, tests: bash -c '.venv/bin/ruff check src tests && .venv/bin/pytest -q' → exit 0 — 74 passed in 35.46s (log: task-10-tests.log))
Task 11: complete (commits 8faa39e..e7ff030, tests: bash -c '.venv/bin/ruff check src tests && .venv/bin/pytest -q' → exit 0 — 77 passed in 30.71s (log: task-11-tests.log))
Task 12: Ruling: build_planned_mask takes query positions q_pos and n_keys (not just T) so the parallel pass and each decode step use the same mask code — guarantees decode == parallel — cost if wrong: none.
Task 12: Ruling: reference decode reads the cache through per-row additive masks (and skips SDPA for LOCAL); a physical gather of planned blocks is Phase 2 GPU work; KV counts come from kv_count/counters — cost if wrong: CPU reference shows correctness, not memory savings.
Task 12: complete (commits e7ff030..34b5c30, tests: bash -c '.venv/bin/ruff check src tests && .venv/bin/pytest -q' → exit 0 — 85 passed in 41.44s (log: task-12-tests.log))
Task 13: Ruling: segment_logp(query, seg_keys, G) takes the segment size G (T comes from query) — closedness depends on G — cost if wrong: none.
Task 13: Ruling: within a held span, every position uses the seg_logp computed at the span start (one bias per chosen segment, held with the plan, spec §6.2 Decoding) — gradient reaches the planner query at the span start — cost if wrong: weaker per-token gradient.
Task 13: complete (commits 34b5c30..2c0e1f9, tests: bash -c '.venv/bin/ruff check src tests && .venv/bin/pytest -q' → exit 0 — 93 passed in 34.93s (log: task-13-tests.log))
Task 14: Ruling: forward(idx, modes=None, plan=None, explore=False) — a fixed Plan replaces the bare `focus` arg so tests can pin a plan — cost if wrong: none.
Task 14: Ruling: L4 decode takes the plan from the caller in this phase; online planning inside step (planner per token, held spans) is deferred to the Phase 1c/2 plans where decode speed is measured — cost if wrong: Phase 2 must add it before speed tests.
Task 14: complete (commits 2c0e1f9..0373b9c, tests: bash -c '.venv/bin/ruff check src tests && .venv/bin/pytest -q' → exit 0 — 103 passed in 47.97s (log: task-14-tests.log))
Task 15: complete (commits 0373b9c..50f1d83, tests: tools/ci_wait.sh → exit 0 — CI PASS (50f1d83f356f8fae5acaaaaec75c2f225d9159e7) (log: task-15-tests.log))

## 2026-12-28 evening: 1a leftovers and Phase 1c (data, training loop)
Final: fixed mask memory — build_planned_mask now scatters chosen-segment logp into a (B, Tq, n_key_segments+1) table and gathers by key segment; no (B, Tq, k, n_keys) tensor — test_mask_matches_dense_reference (refactor guard: equal to the old dense formula, grad reaches focus_logp), suite 113/113.
Final: fixed review 2 — deleted Attention.step kv_index/bias path (no caller).
Final: security follow-ups — fla pinned to 0.6.2 in env_check.py; CI permissions: contents: read. Actions SHA pinning not done (optional).
1c: Ruling: tokenizers pinned to 0.23.3 in the data-prep notebook — 1.0.x has no Python trainer API — cost if wrong: none; Kaggle installs the pin.
1c: Ruling: the 10% synthetic mix (recall, facts, arithmetic) is deferred to the eval-harness work — its held-out entities must match the eval (spec §7); it will be its own shard, mixed at load time — cost if wrong: Stage A runs need the mix added before Phase 3.
1c: Ruling: val = first 20k docs of FineWeb-Edu file 000, tokenizer trained on the next 400k docs (which stay in train) — cost if wrong: none.
1c: Ruling: optimizer defaults (not pinned by spec): AdamW lr 2e-3, betas (0.9, 0.95), wd 0.1 on ≥2-D params, 2% linear warmup, cosine to 10%, clip 1.0, 8×8×2048 tokens per GPU step — Phase 2 tunes them on XS — cost if wrong: retune before Phase 3.
1c: Ruling: L4 val loss is measured in all-FULL mode during Stage A, a stable number comparable to L3 — cost if wrong: add a mode-mixed val later.
1c: Ruling: each step reseeds torch and the data generator from (seed, rank, step), so resume is exact without saving RNG state — test_train_logs_checkpoints_and_resumes_exactly.
1c: Final: fixed hold_plan crash when T < segment (zero segments) — test_hold_plan_shorter_than_one_segment RED→GREEN.
1c: Final: fixed DDP hang risk — out_of_time comes from rank 0 by broadcast; checked with torchrun 2×CPU gloo (stop, resume, done).
1c: Phase 2 checks: the fp16 autocast mask dtype (build_planned_mask gets x.dtype = fp32 residual while SDPA sees fp16 q), DDP on 2×T4 with nccl, and the fla kernel wiring.

## 1b rivals + 1c eval build (2026-12-28 night, plan: 2026-12-28-skimmer-1b-rivals-and-eval.md)
- Task 1–4: complete (b32bce1). Rivals live in `rivals.make_plan`, chosen by `ModelConfig.planner`; forced Stage A modes still win, so Stage A weights are shared (spec §7).
- Task 5: complete (975719d). Ruling: KL rows are every `hold` tokens from the first closed segment — memory O(T/hold · T) — cost if wrong: a noisier KL target; change the stride.
- Task 6: complete (e1b658b). Ruling: `_names` sorts the set before the seeded shuffle — set order follows PYTHONHASHSEED, so data differed per process (test_same_data_across_processes RED→GREEN).
- Task 7: complete (84e44b0). Ruling: `loglikelihood` folded into the adapter (`pack` + `answer_logprobs`); `tok` is any `str -> ids` function, so the core needs no tokenizer dependency.
- Task 8: complete (8827493). lm-eval 0.4.13 (latest on PyPI, checked). Ruling: `answer_logprobs` feeds `ids[:, :-1]` (same scores for a causal model; a harness window of max_len+1 tokens feeds max_len). Real `simple_evaluate` on 4 ARC-Easy items ran end to end. CI skips these tests (eval extra not installed there).
- Task 9: complete (a9415aa). Ruling: mix = recall (NIAH, var tracking), facts (seen biographies), arithmetic, balanced by tokens (spec line 358); state tracking stays out of training as a clean generalization test. `--synth_frac` default 0.1. Train seeds < EVAL_SEED = 1e9; eval must use seeds ≥ 1e9.
- Task 10: complete (578818d). Ruling: `forward` returns its plan in `stats["plan"]`; bench decodes with it. Prefill is n step calls (shortcut, slow at 32K). On CPU, L4 reads 6.4× fewer KV bytes but decodes slower (dense masked SDPA); the speed gain needs the Phase 2 sparse path.
- Final review: self-review (no subagent: `/super` not typed). Fixed: make_synth writes meta.json atomically.
- Open for Phase 2: Kaggle input datasets are read-only, so the synth shard needs its own dataset (or a dataset version) and the training notebook must see both in one dir (symlinks).
- Fix (after merge): biographies(5000) hung — only 4900 distinct 4-letter first names; now distinct 6-letter last names, first names from a pool; _names raises when asked for more than exist. make_synth 5M tokens in 2.8 s locally (300M ≈ 3–6 min).
