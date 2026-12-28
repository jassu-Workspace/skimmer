# STATUS — Skimmer research (updated 2026-12-28)

**After compaction, read first:** [session handoff](superpowers/plans/2026-12-28-session-handoff.md). Roadmap: [master plan](superpowers/plans/2026-12-28-skimmer-master-plan.md). Phases 0–8, about 16–18 weeks, ≤ $5. Full plan only (the 3-week pilot was declined).

## Where we are
- **Phase 0 (setup): about half done.**
- **Phase 1a (model core): built.** 15/15 tasks, 112 tests, CI green on Python 3.11 and 3.12, branch `skimmer-stage1-core`. Ledger with every ruling: [stage1-core-ledger](superpowers/plans/2026-12-28-skimmer-stage1-core-ledger.md).
- Phase 1a leftovers:
  - review fix 1: mask memory at S size;
  - fix 2: delete the unused decode `kv_index`;
  - security follow-ups: pin fla in env_check, CI `permissions: contents: read`;
  - XS smoke run (`tools/xs_smoke.py`) on Kaggle CPU;
  - merge to main (author's yes).
- **Phase 1b and 1c: not started.**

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

## Phase 0 checklist
- [x] Git repo and public GitHub repo
- [x] Kaggle GPU pipeline proven (env check)
- [ ] Free cloud CI (GitHub Actions), done in Phase 1a Task 1
- [ ] Data: tokenizer plus ~3B-token shards as a Kaggle dataset (Phase 1c plan)
- [ ] arXiv endorser (author)
- [ ] Hugging Face and OpenReview accounts (author)

## Next (in order)
Tonight (2026-12-28, 18:50–23:00): 1a leftovers → data-prep Kaggle CPU notebook (author runs it overnight) → 1c training loop → XS-check notebook → merge.
1b and the 1c test harness move to tomorrow; 1b is not needed until Phase 4.
1. **Claude:** do the Phase 1a leftovers above.
2. **Claude:** write and build Phase 1b (B1–B4 rivals, ablations) and 1c (data, training loop, eval). Keep both minimal; no over-engineering.
3. **Author:** run the Kaggle CPU jobs (XS smoke, data prep) in the web UI; say yes to merge.
4. **Phase 2 checklist**, carried from the T4 check:
   - prove the fla kernels are correct against our own reference;
   - retest the earlier illegal-memory-access case (B=2, T=512, final state, no launch blocking);
   - keep the GDN gate g in fp32;
   - save the Triton cache across sessions;
   - measure the fla chunk speed.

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
