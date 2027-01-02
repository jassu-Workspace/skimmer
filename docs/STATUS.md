# STATUS — Skimmer research (updated 2026-12-31)

**After compaction, read first:** [session handoff](superpowers/plans/2026-12-28-session-handoff.md). Roadmap: [master plan](superpowers/plans/2026-12-28-skimmer-master-plan.md). Spec: [design v2](specs/2026-12-28-hybrid-architecture-design.md). Older detail is in git history and the plan ledgers.

## Done
- Phases 0–2b: repo, CI, fla env check, data (`skimmer-fineweb-16k`: 3B train / 22.3M val tokens, vocab 16384), synth mix (`skimmer-synth`, 300M tokens), model core, rivals B1–B4, eval, GPU port, planner Stage B/C. 198 tests. Branch `skimmer-2b`; `main` = 1bb72cc.
- Phase 2 GPU check (git 9dd57ff): all 6 PASS. Throughput tok/s/GPU L0 7,832 / L1 12,238 / L2 11,491 / L3 11,214 / L4 10,641; decode @2048 L0 20.0 vs L4 24.7 ms/token.
- XS planner run 3 (git 8070fac, seed 0): **GATE PASS `C_lam0.05_lr0.0002`**. vs Stage A val 4.1937: C λ0/0.02/0.05 plan 4.1850/4.1879/4.1968, kv_frac 0.874/0.754/0.533.
- OOM fix 1bb72cc: training SDPA expands K/V instead of `enable_gqa` (T4 math-kernel OOM at 4K).
- Paper progress report: `paper/skimmer.tex` → `skimmer.pdf` / `skimmer-bw.pdf`, arXiv package `paper/skimmer-arxiv.tar.gz`. Build: `~/.local/bin/tectonic paper/skimmer.tex`.

## In progress — Phase 3 ladder (`kaggle/phase3/phase3.ipynb`, [plan](superpowers/plans/2026-12-29-skimmer-3-ladder.md))
LR sweep (30M tokens, seed 0) → L0–L3 × seeds 0–2 at S, seq 4096, 0.5B tokens (3814 steps) → gate L1 ≤ 1.02 × L0 (3-seed mean).

Sweep val (lr 1e-3/2e-3/4e-3): L0 6.2282/**6.1788**/6.2643; L1 5.8163/**5.7828**/6.1346; L2 5.8112/**5.7267**/6.1164; L3 **5.8135**/6.0252/5.9452 (2e-3 grad spike, norm 30.7 at step 40).

Seed-0 main val loss (git 1bb72cc):

| step | 500 | 1000 | 1500 | 2000 | 2500 | 3000 | 3500 | 3814 |
|---|---|---|---|---|---|---|---|---|
| L0 (lr 2e-3) | 4.8493 | 4.0818 | 3.8355 | 3.6906 | 3.5769 | 3.4990 | 3.4507 | 3.4338 |
| L1 (lr 2e-3) | 4.4322 | 3.8217 | 3.6101 | 3.4838 | 3.3980 | 3.3334 | 3.2930 | 3.2794 |
| L2 (lr 2e-3) | 4.3497 | 3.8236 | 3.6389 | 3.5282 | 3.4452 | 3.3863 | 3.3485 | 3.3351 |
| L3 (lr 1e-3) | 4.5241 | 3.9067 | 3.7092 | 3.5946 | 3.5156 | — | — | — |

- L1 −4.5% vs L0 (gate passes on s0). L2 +1.7% vs L1. L3 +2.0% vs L2 at step 2500 (lower peak lr).
- Run hours: L0 3.77, L1 ~5.1, L2 5.07, L3 ~4.9 → ~18.8 h per seed.
- Visit 2 (2026-12-31, HOURS 9.3, 33,258 s): L1_s0 done, L2_s0 done, L3_s0 stopped at step 2787 (max_minutes); checkpoint saved.
- Left: L3_s0 ~1.3 h + seeds 1, 2 ~37.6 h ≈ 39 GPU-h.
- Visit 3 = Kaggle notebook `Phase-3` **version 4** (queued 2027-01-02 11:11 IST, GPU T4 x2, input = visit-2 output with L0–L3_s0 ckpts, `HOURS = 11.5`). Next visit attaches version 4's output.
- Then visit 4 11.5, visit 5 6.5, visit 6 ~10 h after the 9 Jan reset → gate line.

## Next after Phase 3
- Paper: add the 4 seed-0 curves (the `fig:main` caption still says L1 ran to 3547).
- Phase 4 notebook (Skimmer A→B→C, rivals, ablations, λ sweep) and Phase 6 benchmark script: offered, not approved.

## Open decisions (author)
- Rented GPU (RunPod 4090 ≈ $34 or 3090 ≈ $35, prices 2026-12-29) to finish faster: awaiting approval.
- Venue: arXiv + TMLR (proposed). Stage-3 budget (~$110) only if Skimmer wins at M.
- arXiv endorser, Hugging Face and OpenReview accounts (author).

## Rules
- Research only; every paper number comes from a logged run with its seed.
- One Kaggle account. Author runs Kaggle in the web UI; Claude gives click steps.
- Ask before each vast.ai rental, with GPU and price.
- Push all work to the feature branch at every session end. Third-party PDFs and images stay gitignored.
