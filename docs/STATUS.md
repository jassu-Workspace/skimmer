# STATUS — Skimmer research (updated 2026-12-28)

**After compaction, read first:** [session handoff](superpowers/plans/2026-12-28-session-handoff.md). Roadmap: [master plan](superpowers/plans/2026-12-28-skimmer-master-plan.md). Phases 0–8, about 16–18 weeks, ≤ $5. Full plan only (the 3-week pilot was declined).

## Where we are
- **Phase 0 (setup): about half done.** Data prep notebook ready; the author runs it on Kaggle.
- **Phase 1a (model core): done.** Leftovers fixed (mask memory, dead decode path, fla pin, CI read-only). 117 tests.
- **Phase 1c: data prep and training loop built.**
  - `kaggle/data-prep/data_prep.ipynb`: 16K BPE (tokenizers 0.23.3) + ~3B uint16 tokens. Author: Save & Run All, then Output → New Dataset `skimmer-fineweb-16k`.
  - `src/skimmer/train.py`: Stage A, fp16+GradScaler, DDP, JSONL log, 30-min atomic checkpoints, exact resume. DDP checked on 2×CPU gloo.
  - `kaggle/xs-check/xs_check.ipynb`: **PASS on Kaggle CPU 2026-12-28** (5a0b3f1): L0 loss 9.74→0.012 in 183 s, L4 9.81→0.067 in 449 s.
- **Phase 1b + 1c eval: built** ([plan](superpowers/plans/2026-12-28-skimmer-1b-rivals-and-eval.md), rulings in the ledger).
  - Rivals B1–B4, two-mode and KL ablations (`ModelConfig.planner`, `seg_kl`); `synthetic.py` tasks, `evaluate.py` scorer, `lm_eval_adapter.py` (lm-eval 0.4.13, `eval` extra), `tools/make_synth.py` (10% mix, `--synth_frac 0.1` default), `tools/bench.py`.

## Done
- Design doc v2, **Skimmer**: [spec](specs/2026-12-28-hybrid-architecture-design.md).
  - Planner fix: LM-loss segment scores, not KL.
  - Cloud-only plan ($5 vast.ai for the speed tests only); stage 3 (Qwen2.5-0.5B, A/B/C) is optional.
- Research: [literature review](research/2026-12-28-literature-review.md) (70 papers), [related work](research/2026-12-28-related-work.md), [references.bib](research/references.bib) (71), [expected results](research/2026-12-28-expected-results.md). PDFs are local only, in `../papers/`.
- Public repo: https://github.com/jassu-Workspace/skimmer (main, first commit 5282631).
- Master plan, and the [Phase 1a plan](superpowers/plans/2026-12-28-skimmer-stage1-core.md) (15 TDD tasks, model core). Phase 1 is split into 1a (core), 1b (baselines and ablations) and 1c (data, training loop, eval).
- **Kaggle T4 check** (`kaggle/env-check/fla_t4_debug.ipynb`). Environment: 2× T4, Python 3.13, torch 2.11.0+cu130, Triton 3.6.0.
  - fla needs `flash-linear-attention` **and** `fla-core` (0.6.2), installed with `--no-deps`.
  - chunk fwd fp32/fp16, bwd fp16 and T=2048 all PASS. Recurrent fp32 PASS; recurrent **fp16 gives non-finite output**.
  - The first chunk call takes ~70 s to compile, then ~1 s.
  - The pure-PyTorch fallback takes 20.8 ms at T=2048 and 59.9 ms at T=8192 (1 layer). About 60 GPU-h per run, so it is too slow to train with; use the fla chunk kernel.

**Phase 3 built 2026-12-29** ([plan](superpowers/plans/2026-12-29-skimmer-3-ladder.md)): `kaggle/phase3/phase3.ipynb` + `phase3.py` = LR sweep (1e-3/2e-3/4e-3, 30M tokens, seed 0) → L0–L3 × seeds 0–2 at S, 4K, 0.5B tokens → gate L1 ≤ 1.02 × L0. Resumes across 12 h versions. CPU dry run (TINY, DDP 2) PASS, incl. resume. Visit 1 (2026-12-29, git 8070fac) OOM at step 0 of sweep_L0_lr0.001: `enable_gqa` makes torch 2.11 SDPA use the math kernel on T4 (no Flash), T×T fp32 scores = 1 GiB per layer. Fixed: training forward expands K/V to the query heads (efficient kernel). `main` fast-forwarded to 1bb72cc (author yes, 2026-12-30, CI PASS); Visit 1 rerun (git 1bb72cc, 2026-12-30): no OOM. Sweep L0 val 6.2282/6.1788/6.2643 (lr 1e-3/2e-3/4e-3), best 2e-3, 40,494 tok/s, main run 3.4 h. L1 val 5.8163/5.7828/6.1346, best 2e-3, 30,962 tok/s, main 4.5 h. L2 val 5.8112/5.7267/6.1164, best 2e-3, 28,427 tok/s. L3 val 5.8135/6.0252/5.9452, best 1e-3 (2e-3 grad spike), 27,664 tok/s. Main (seed 0, val @3814): L0 3.4338, L1 3.2794 (-4.5%, gate pass on s0), L2 3.3351 (+1.7% vs L1; led at step 500, behind L1 from 1500). Visit 2 (2026-12-31, HOURS 9.3): L1_s0 resumed at 3547 and finished, L2_s0 done (5.07 h), L3_s0 (lr 1e-3) running, stops ~step 2800. Visit 3 after Sat reset: attach visit-2 output, HOURS 11.5. Paper has Fig. main-run curves.

**Paper draft 2026-12-30:** `paper/skimmer.tex` (IEEEtran 2-column, 8 pp, 16 figures drawn in TikZ/pgfplots) → `paper/skimmer.pdf` (colour) and `paper/skimmer-bw.pdf` (print). Build: `~/.local/bin/tectonic paper/skimmer.tex` (Tectonic 0.17.0). Measured numbers: XS run 3, GPU check, TINY CPU bench; projections marked. Progress report for the author's department, not the final paper.

**Open (author, 2026-12-29):** rented GPU to finish Phases 3–6 faster (RunPod Community 4090 $0.34/h ≈ $34, or 3090 $0.22/h ≈ $35; prices checked 2026-12-29) awaits the author's approval; Kaggle continues meanwhile. Needs: a non-Kaggle runner + bf16 switch (~½ day).

## Phase 0 checklist
- [x] Git repo and public GitHub repo
- [x] Kaggle GPU pipeline proven (env check)
- [x] Free cloud CI (GitHub Actions)
- [x] Data: tokenizer plus 3B-token shards as Kaggle dataset `skimmer-fineweb-16k`
- [ ] arXiv endorser (author)
- [ ] Hugging Face and OpenReview accounts (author)

## Next (in order)
1. **Data done 2026-12-28:** dataset `skimmer-fineweb-16k` (private): 3,000,000,000 train tokens in `train_000..005.bin`, 22,294,319 val tokens, vocab 16384, FineWeb-Edu sample/10BT files 000–003, 2,711,000 docs, tokenizers 0.23.3, 4,257 s.
2. **Synth mix done 2026-12-28** (`kaggle/synth-mix`, 429 s): 300,000,269 tokens, niah 74,997,150 / var_track 75,004,752 / bios 75,003,535 / arith 74,994,832, seed 0. Author: Output → New Dataset `skimmer-synth`.
3. **Phase 2a code done** on branch `skimmer-2a` ([plan](superpowers/plans/2026-12-28-skimmer-2a-gpu-port-and-decode.md)), 169 tests, CI PASS: autocast fixes (mask, MoE, PKM), fla in GDN (g in fp32), sync-free MoE step, gathered planned decode, online planning, `tools/profile_step.py`. **Author next:** run `kaggle/phase2-gpu/gpu_check.ipynb` (T4 x2). **Phase 2b code done** on branch `skimmer-2b` ([plan](superpowers/plans/2026-12-28-skimmer-2b-planner-training-and-gate.md)), 188 tests: `skimmer/stage_b.py` (signed-log Huber targets, 2609.20734 §2.2), `train.py --stage A|B|C --init --lam`, `tools/gate.py`, `kaggle/xs-planner` (A→B→C × λ {0, 0.02, 0.05} → gate; CPU dry run OK). GPU check (T4, S, seq 2048, mb 4, tok/s per GPU): L0 7,843 / L1 11,655 / L2 10,929 / L3 10,691 / L4 10,350 (first run); decode NaN fixed (fused_recurrent `beta=` by name, d240c65). `A_TOKENS` = 200M (cap), B 20M, C 10M. **XS run 1 (2026-12-28, git 248d71b, seed 0):** Stage A done, 200M tokens, 1,525 steps, 5,131 s, val_loss 4.886 → 4.345 → 4.199 → 4.196, ~60k tok/s on 2×T4 at the end. Stage B crashed at step 1: efficient SDPA skips its LSE when only the bias needs a grad (fixed: q requires grad); `xs_planner` now restores finished stages from an earlier version's output. **XS run 2 (2026-12-29, git 31d5049, seed 0), vs Stage A val 4.196:** Stage B λ 0/0.02/0.05 → plan loss +0.03/+0.10/+0.25%, kv_frac 0.86/0.73/0.51; λ 0.05 modes L/F/G/FULL 28/22/28/22%. Stage C (lr 2e-3) degraded the whole model: plan +1.42/+1.57/+1.72%, kv 0.69/0.59/0.47. Old gate (C vs itself) said PASS: misleading. Fixed: gate vs Stage A over B and C runs; Stage C lr 2e-4 (`C_lam*_lr0.0002`). **Phase 2 GPU check rerun 2026-12-29 (git 9dd57ff): all 6 PASS** (kernels 584 s, illegal_memory, l4_fp16 loss 9.9116, throughput L0 7,832 / L1 12,238 / L2 11,491 / L3 11,214 / L4 10,641 tok/s, decode at len 2048 L0 20.0 vs L4 24.7 ms/token (GDN 11.4 ms), ddp). XS part did not start: no datasets attached; Cell 1 now checks inputs first. **XS run 3 (2026-12-29, git 8070fac, seed 0): GATE PASS `C_lam0.05_lr0.0002`.** vs Stage A val 4.1937: C λ0/0.02/0.05 val 4.1821/4.1824/4.1838, plan 4.1850/4.1879/4.1968 (-0.2/-0.1/+0.1%), kv_frac 0.874/0.754/0.533; B λ0/0.02/0.05 plan +0.06/+0.12/+0.27%, kv 0.858/0.732/0.542. Stage C lr 2e-4 fixed the run-2 degradation. **S token budget: 0.5B per run** (author 2026-12-29; Phases 3–5 ≈ 250 GPU h ≈ 8 weeks).
4. **Phase 2 GPU checklist:**
   - all in `gpu_check.py`: fla vs our reference, the illegal-memory retest, L4 fp16 step, throughput L0–L4, decode profile, DDP; Triton cache in `/kaggle/working`.
   - CPU decode after the fixes: L4 3.5 ms vs L0 1.45 ms (was 4.96 vs 1.86). Speed-only 0.5B test in Phase 6.

## Open decisions (author)
- Approved 2026-12-28: the Phase 1a plan, and the planner-input change (h_pre + E(x_t), first attention layer's segment index). The spec is updated.
- Approved 2026-12-28 18:50: add the `tokenizers` dependency, and merge `skimmer-stage1-core` into main when all tests pass.
- Target venue: arXiv preprint plus TMLR (proposed). Check AI-disclosure rules before drafting.
- Stage-3 budget (~$110): only if Skimmer wins at M.

## Rules
- Research only. The paper is under the author's name; the author submits.
- Every paper number comes from a logged run.
- One Kaggle account only (Kaggle terms). Ask before each vast.ai rental, with GPU and price.
- The author runs Kaggle jobs in the web UI. Claude gives click steps and code to paste; no CLI.
- **Push all work to GitHub at the end of every session** (author's order 2026-12-28; see `CLAUDE.md`). Third-party PDFs and images stay gitignored.
- Review scripts are in [research/lit-tools/](research/lit-tools/).
