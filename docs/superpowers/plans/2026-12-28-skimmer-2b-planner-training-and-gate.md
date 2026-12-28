# Skimmer Phase 2b: planner training (Stage B/C) and the XS gate — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train the Scope Planner's mode and replan heads on a frozen Stage A backbone (Stage B), fine-tune jointly on the planner's own plans (Stage C), and run the XS go/no-go gate on Kaggle.

**Architecture:** One new module (`skimmer/stage_b.py`: read cost per mode, gain targets, Stage B loss), stage flags in `skimmer/train.py`, a gate checker (`tools/gate.py`), and one Kaggle notebook that runs XS Stage A → B → C for three λ values and prints the gate verdict.

**Tech Stack:** Python 3.12 (Kaggle 3.13), torch 2.11, fla 0.6.2 on the T4, pytest, ruff.

**Spec:** [docs/specs/2026-12-28-hybrid-architecture-design.md](../../specs/2026-12-28-hybrid-architecture-design.md) §6.2 "Training (three stages)", §9 phase 2; master plan Phase 2 items 3, 4 and the gate. Paper: On-Demand Attention, [2609.20734](https://www.alphaxiv.org/abs/2609.20734) §2.2 and App. A.4 (read 2026-12-28).

## Global Constraints

- Mode ids: LOCAL=0, FOCUS=1, GLOBAL=2, FULL=3 (`skimmer.config`).
- Stage B target, from 2609.20734 Eq. 3–6: for each mode m, gain `g_m = ℓ_LOCAL − ℓ_m` (per-token NLL of the next token), `d_m = g_m − λ·cost_m`, target `y_m = sign(d_m)·log(1 + |d_m|)`, with `y_LOCAL = 0`. Loss: Huber with transition point 1, averaged over tokens. Targets are computed in fp32 with no gradient.
- `cost_m(t)` is the KV read of mode m at position t as a share of FULL's `t+1`, from the same rule as `skimmer.counters.kv_tokens`. FOCUS uses its upper bound (window + `min(k, n_closed)·G`, capped at `t+1`).
- Stage B freezes every parameter except the planner (`model.planner`). Stage C trains everything on the planner's own plans for 5% of Stage A's tokens.
- Gate (master plan, author-approved): no mode above 90% of planned steps; LOCAL+FOCUS at least 30%; **matched loss = plan val loss ≤ 1.01 × the same model's all-FULL val loss** (the author's rule 2026-12-28: "the same and exact quality output"; 1% is the paper-exit tolerance).
- Every number comes from a logged run with its seed. The laptop runs unit tests only. No new dependencies.
- Don't over-engineer: no λ schedule, no learned cost, no new planner inputs.

**Decisions taken with the author (2026-12-28):**
- Gain labels come from **whole-sequence passes**: 4 frozen forward passes per batch, each with one mode on every token. The author chose by the goal, "maintaining the same and exact quality". This blur errs toward reading more, so it protects quality at some cost in savings. If the gate fails on savings, not quality, the fix is span-swap labels (one span switched per pass), planned as a follow-up, not built here.

**Rulings made while planning** (copied to the ledger at execution start):
- Ruling: the replan head is trained by BCE toward "the best mode by target changes here" (`argmax y_t ≠ argmax y_{t−1}`) — spec §6.2 "trained to fire where the best mode changes" — cost if wrong: replans too often or too rarely, visible in the logged span lengths.
- Ruling: in Stage B, the segment query trains through the LM loss of the FOCUS pass (the one pass run with gradients; the backbone is frozen) — spec "keeps training through the FOCUS bias under the LM loss" — cost if wrong: none extra, that pass is already needed for the target.
- Ruling: Stage C uses the LM loss only (plus the MoE aux loss). The mode and replan heads get no gradient there (argmax plans), so they keep their Stage B values — cost if wrong: the planner does not adapt to the adapted backbone; the λ sweep in Phase 4 can add a second Stage B.
- Ruling: XS λ grid {0.0, 0.02, 0.05} on the NLL scale. The gate passes if any λ meets all three rules; the λ that passes with the largest LOCAL+FOCUS share is reported — cost if wrong: one more short Stage B/C pair per extra λ.
- Ruling: XS token budgets are set from the Phase 2a GPU check before the run (formula in Task 4), not fixed here.

## Review Focus

1. Positions before any segment closes (t < G−1): FOCUS reads the same as GLOBAL with no summaries, so `cost_FOCUS = cost_GLOBAL` there and the targets tie. The argmax must still be stable (it breaks ties to the lower id, the cheaper mode). Pinned by `test_mode_cost_matches_counters` over every t < 600.
2. fp16 autocast on the T4: per-token NLL and the targets must be computed in fp32, or `log(1+|d|)` and the Huber residual underflow. Pinned by `test_targets_are_fp32_under_autocast`.
3. DDP with frozen parameters in Stage B: frozen parameters must not reach the optimizer or DDP's reducer. Pinned by `test_stage_b_changes_only_planner` (bitwise check on the backbone) plus the existing 2×CPU DDP test, run with `--stage B`.
4. Resume across stages: a Stage B run resumes from its own `ckpt.pt`, never from `--init` again, and refuses an `--init` from a different size or arch. Pinned by `test_stage_b_resumes_own_checkpoint` and `test_init_must_match_config`.
5. A batch whose planner plans all LOCAL (possible at large λ): Stage C's forward must still run (attention skipped) and `mode_hist` must log. Pinned by `test_stage_c_all_local_plan`.

---

### Task 1: Stage B targets and loss (`skimmer/stage_b.py`)

**Files:**
- Create: `src/skimmer/stage_b.py`
- Test: `tests/test_stage_b.py`

**Interfaces:**
- Consumes: `SkimmerLM.forward(idx, modes=...)` (forced modes; FOCUS segments from the planner query), `SkimmerLM.planner_out(idx) -> PlannerOut`, `skimmer.counters.kv_tokens`.
- Produces:
  - `mode_cost(T: int, cfg: ModelConfig, device=None) -> Tensor` (T, 4) float32 in [0, 1].
  - `signed_log(x: Tensor) -> Tensor`.
  - `gain_targets(model: SkimmerLM, idx: Tensor, targets: Tensor, lam: float) -> tuple[Tensor, Tensor]`: `y` (B, T, 4) float32, and the FOCUS pass's mean CE (with grad to the planner only).
  - `stage_b_loss(model, idx, targets, lam) -> tuple[Tensor, dict]`: loss = Huber(mode_logits, y) + BCE(replan_logit, best-mode change) + FOCUS CE; stats `{"huber", "replan_bce", "ce_focus", "best_hist"}` (best_hist: counts of argmax y per mode).

- [ ] **Step 1: Write the failing tests** in `tests/test_stage_b.py` with `CFG = replace(preset("TINY", "L4"), segment=16, local=8, sinks=2, hold=8, focus_k=2)`:
  - `test_signed_log`: `signed_log(tensor([-2., 0., 3.]))` equals `[-log 3, 0, log 4]`.
  - `test_mode_cost_matches_counters`: for T=600 and every t, `cost[t, m]·(t+1)` equals `kv_tokens(m, t, n, [], cfg)` for LOCAL, GLOBAL and FULL; for FOCUS it equals `min(t+1, |window| + min(k, n)·G)`, and is ≥ `kv_tokens(FOCUS, t, n, segs, cfg)` for the k most recent closed segments.
  - `test_targets_match_forced_passes`: with λ=0, `y[..., FULL] == signed_log(ℓ_L − ℓ_F)`, where each ℓ comes from its own `model(idx, modes=full(m))` call with `reduction="none"`; `y[..., LOCAL] == 0`.
  - `test_targets_are_fp32_under_autocast`: under CPU bf16 autocast, `y.dtype == float32` and finite.
  - `test_stage_b_grads_reach_only_planner`: freeze all non-planner parameters, run `stage_b_loss(...)[0].backward()`; every non-planner `.grad is None`; `planner.mlp[0].weight.grad` is finite and nonzero.
  - `test_lambda_moves_best_toward_cheap`: on one batch, the share of positions whose best mode is FULL is ≥ at λ=0 than at λ=0.5.
- [ ] **Step 2: Run** `.venv/bin/pytest -q tests/test_stage_b.py` → Expected: FAIL, `ModuleNotFoundError: skimmer.stage_b`.
- [ ] **Step 3: Implement** the four functions. Three passes (LOCAL, GLOBAL, FULL) under `torch.no_grad()`; the FOCUS pass with gradients. NLL via `F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), reduction="none")`. Replan target at t=0 is 0.
- [ ] **Step 4: Run** `.venv/bin/pytest -q tests/test_stage_b.py tests/test_counters.py` → Expected: PASS.
- [ ] **Step 5: Commit** — `git commit -m "stage_b: gain targets (signed-log Huber, 2609.20734 §2.2) and Stage B loss"`

### Task 2: Stages B and C in the training loop

**Files:**
- Modify: `src/skimmer/train.py`
- Test: `tests/test_train.py`

**Interfaces:**
- Consumes: Task 1's `stage_b_loss`.
- Produces: CLI flags `--stage {A,B,C}` (default A), `--init PATH` (required for B and C: a `ckpt.pt` whose `run_args` size and arch match), `--lam FLOAT` (default 0.0, Stage B only). Eval records for L4 at stages B/C add `val_loss_plan` (planner's own plan), `mode_hist` (planned modes, 4 counts) and `kv_frac` (planned KV reads ÷ FULL reads); `val_loss` stays the all-FULL loss.

- [ ] **Step 1: Write the failing tests** (reuse `fake_data` and `args`; Stage A init = a 2-step Stage A run in `tmp_path`):
  - `test_stage_b_changes_only_planner`: after a 2-step Stage B run from the Stage A checkpoint, every non-planner tensor in the new `ckpt.pt` equals the Stage A one bitwise; at least one planner tensor differs.
  - `test_stage_b_logs_plan_eval`: the final eval record has `val_loss`, `val_loss_plan`, `mode_hist` (4 ints, sum = eval tokens) and `0 ≤ kv_frac ≤ 1`.
  - `test_stage_b_resumes_own_checkpoint`: a stopped Stage B run (`--max_minutes 0`) resumes from its own `ckpt.pt`, not from `--init`.
  - `test_init_must_match_config`: `--init` from a TINY L0 run with `--arch L4` → `SystemExit`.
  - `test_stage_b_needs_init`: `--stage B` without `--init` → `SystemExit`.
  - `test_stage_c_all_local_plan`: a planner whose mode bias favors LOCAL (`planner.mlp[2].bias[LOCAL] = 50`, saved into the init checkpoint) runs 2 Stage C steps; the log has `mode_hist` with LOCAL = all tokens.
  - `test_ddp_stage_b`: the existing 2×CPU gloo DDP test, with `--stage B --init ...`, exits 0.
- [ ] **Step 2: Run** `.venv/bin/pytest -q tests/test_train.py` → Expected: the new tests FAIL (unknown `--stage`).
- [ ] **Step 3: Implement.** Stage B: `requires_grad_(False)` on everything but `raw.planner` before building DDP and the optimizer; the loss is `stage_b_loss`. Stage C: `model(x)` with the planner's own plan, loss = CE + aux. `--init` loads only `model` weights, and only when the run's own `ckpt.pt` does not exist. `stage`, `init` and `lam` are part of `run_args`.
- [ ] **Step 4: Run** `.venv/bin/pytest -q tests/test_train.py tests/test_stage_b.py` → Expected: PASS.
- [ ] **Step 5: Commit** — `git commit -m "train: Stage B (frozen backbone, planner targets) and Stage C (own plans)"`

### Task 3: Gate checker (`tools/gate.py`)

**Files:**
- Create: `tools/gate.py`
- Test: `tests/test_gate.py`

**Interfaces:**
- Consumes: Stage C `log.jsonl` files (final `eval` record of each).
- Produces: `gate(evals: dict[float, dict]) -> tuple[bool, list[str]]` (λ → final eval record; returns pass and one reason line per λ); CLI `python tools/gate.py RUN_DIR...` (one dir per λ, λ read from the `start` record's config) prints one JSON line per λ and then `GATE PASS lam=<λ>` or `GATE FAIL: <reasons>`.

- [ ] **Step 1: Write the failing tests:**
  - `test_gate_pass`: `mode_hist=[30, 20, 10, 40]`, `val_loss_plan=3.03`, `val_loss=3.00` → pass.
  - `test_gate_fails_one_mode_dominates`: `mode_hist=[1, 1, 1, 97]` → fail, the reason names "FULL 97%".
  - `test_gate_fails_quality`: `val_loss_plan=3.05`, `val_loss=3.00` → fail, the reason names "loss +1.7%".
  - `test_gate_fails_savings`: LOCAL+FOCUS = 20% → fail.
  - `test_gate_picks_largest_savings`: two passing λ → the verdict names the one with the larger LOCAL+FOCUS share.
- [ ] **Step 2: Run** `.venv/bin/pytest -q tests/test_gate.py` → Expected: FAIL (no file).
- [ ] **Step 3: Implement** with the thresholds as module constants `MAX_MODE_SHARE = 0.9`, `MIN_LOCAL_FOCUS = 0.3`, `MAX_LOSS_RATIO = 1.01`.
- [ ] **Step 4: Run** `.venv/bin/pytest -q tests/test_gate.py` → Expected: PASS.
- [ ] **Step 5: Commit** — `git commit -m "tools: XS go/no-go gate checker"`

### Task 4: Kaggle XS planner run (the author runs it)

**Files:**
- Create: `kaggle/xs-planner/xs_planner.py`, `kaggle/xs-planner/xs_planner.ipynb`

**Interfaces:**
- Consumes: Tasks 1–3; datasets `skimmer-fineweb-16k` and `skimmer-synth` as Kaggle inputs.
- Produces: `/kaggle/working/runs/{A, B_lam*, C_lam*}/log.jsonl` and `ckpt.pt`, the gate lines, and a last line `XS PLANNER DONE` (or the gate's FAIL line, exit 1).

The script, with `--size XS --device cuda` defaults and `--a_tokens`, `--b_tokens`, `--c_tokens`:
1. **Data dir:** `/kaggle/working/data`, with symlinks to every file of the fineweb input plus `synth_000.bin`, and the synth dataset's `meta.json` (it lists both `train_shards` and `synth_shards`). Find both by globbing `/kaggle/input/**/meta.json`: Kaggle mounts inputs at `/kaggle/input/datasets/<user>/<name>/data` (seen 2026-12-28), so never hard-code the path. Assert exactly one meta of each kind is found (the synth one has `synth_shards`).
2. **Stage A:** `torchrun --nproc_per_node 2 -m skimmer.train --size XS --arch L4 --seq 1024 --tokens A_TOKENS --out runs/A`.
3. **For each λ in {0.0, 0.02, 0.05}:** Stage B (`--stage B --init runs/A/ckpt.pt --lam λ --tokens B_TOKENS`), then Stage C (`--stage C --init runs/B_lamλ/ckpt.pt --tokens C_TOKENS`).
4. `python tools/gate.py runs/C_lam*`.
Each stage is skipped when its log has a `done` record, so a re-run after the 12 h limit resumes.

**Token budget** (filled in from the Phase 2a GPU check before the author runs it): `A_TOKENS` = the XS L4 tokens/s on 2×T4 × 3 h, capped at 200M (about 40 tokens per non-embedding parameter of XS L0). `B_TOKENS` = 10% and `C_TOKENS` = 5% of `A_TOKENS`. A Stage B batch costs about 2 Stage A steps (4 forward passes; the FOCUS pass backpropagates through the frozen layers to reach the planner query, with no weight gradients). The GPU check measures S, so the XS rate is estimated as the S rate × (S non-embedding params ÷ XS), then checked against the first 50 logged Stage A steps.

The notebook cells: (1) `%env TRITON_CACHE_DIR=/kaggle/working/triton_cache`; (2) clone branch `skimmer-2b` to `/tmp/skimmer`; (3) `pip install -q --no-deps flash-linear-attention==0.6.2 fla-core==0.6.2 einops` and `pip install -q --no-deps -e /tmp/skimmer`; (4) `python /tmp/skimmer/kaggle/xs-planner/xs_planner.py`. Markdown header: **Accelerator: GPU T4 x2**, **Internet: On**, **+ Add Input** both datasets, then **Save Version → Save & Run All (Commit)**.

- [ ] **Step 1: Write the script and the notebook.**
- [ ] **Step 2: CPU dry run** on fake data: `.venv/bin/python kaggle/xs-planner/xs_planner.py --size TINY --device cpu --inputs <fake fineweb dir> <fake synth dir> --work <tmp> --a_tokens 8192 --b_tokens 4096 --c_tokens 4096 --nproc 1` → Expected: three B and three C logs, then the gate lines; exit 0, or the gate's FAIL for an untrained TINY model — never a crash.
- [ ] **Step 3: Static check:** `.venv/bin/ruff check kaggle/xs-planner tools src tests && .venv/bin/python -c "import json; json.load(open('kaggle/xs-planner/xs_planner.ipynb'))"` → exit 0.
- [ ] **Step 4: Commit** — `git commit -m "kaggle: XS planner run (Stage A→B→C, 3 λ) and gate"`
- [ ] **Step 5: Hand over.** Give the author the click steps. Read the pasted gate lines. On **PASS**, Phase 3 starts. On **FAIL**, stop and diagnose with superpowers:systematic-debugging before spending more quota (master plan rule): quality failing → λ too large or Stage C too short; savings failing → span-swap labels.

---

## Closing checks

- [ ] `.venv/bin/ruff check src tests tools kaggle` → exit 0.
- [ ] `.venv/bin/pytest -q` → all pass (169 before this plan, plus the new tests).
- [ ] `tools/ci_wait.sh` → `CI PASS` for HEAD.
- [ ] Update `docs/STATUS.md`, CLAUDE.md steps 11–12, and the master plan Phase 2 note.
