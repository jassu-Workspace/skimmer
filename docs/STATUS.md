# STATUS — Skimmer research (updated 2026-12-28)

## Done
- Design doc v2, Skimmer (formerly Scope-Planned Hybrid, SPH; name decided 2026-12-28): [specs/2026-12-28-hybrid-architecture-design.md](specs/2026-12-28-hybrid-architecture-design.md). Status: draft, not yet approved by the author.
- Planner fix (2026-12-28): FOCUS segment scores are trained by the LM loss through a log p_seg bias in the forward pass (HiLS/DashAttention style), not KL-distilled. The reason is NSA §6.1.
  - Supporting choices: p_seg is normalized over all segments; ε=0.1 exploration in Stage A; no FOCUS in the first 5% of Stage A; the recall@k diagnostic is logged and gated at 0.5.
  - KL is kept as an ablation.
- Baselines B1–B4 (B4 = LoGo-style), plus a two-mode ablation and the KL ablation.
- Related work: [research/2026-12-28-related-work.md](research/2026-12-28-related-work.md).
- Literature review (scoping): [research/2026-12-28-literature-review.md](research/2026-12-28-literature-review.md). It covers 70 papers.
  - 7 read in full: NSA, LoGo, Switch, L2A, Declarative Attention, ODA, Accelerating Hybrid Decoding.
  - 5 checked for setup and scale in the PDF: GDN, YOIO, AHA, Meta-Attention, KSA V2.
- 70 PDFs (124 MB, 1,545 pages) are in [../papers/](../papers/), in 6 topic folders. Index: [../papers/README.md](../papers/README.md). BibTeX: [research/references.bib](research/references.bib) (71 entries, incl. Transkimmer).
- Cloud-only plan recorded in the spec (§4, §6.4, §9, §10, §12), decided 2026-12-28:
  - free Kaggle (one account) and Colab for all training, with Kaggle CPU sessions for tests;
  - $5 vast.ai RTX 3090 for the speed tests only;
  - no laptop compute;
  - 40M, 3 seeds, about 8–10 weeks. Size M is optional, for later.
- Stage 3 recorded in the spec (§7.1, §9 steps 9–11, §10), decided 2026-12-28. It is a three-model test at 0.5B:
  - A: real Qwen2.5-0.5B, bf16, Apache-2.0;
  - B: Qwen-design 0.5B, ours;
  - C: Skimmer 0.5B, ours.
  - B and C use the same open SmolLM corpus, 10B tokens each, with the Qwen tokenizer. Cost ~$110. It runs only if Skimmer wins at M.
- Expected results (estimates only): [research/2026-12-28-expected-results.md](research/2026-12-28-expected-results.md). It covers KV reads, per-goal odds, the 8B and 1B comparisons, the scale gap, context window and session memory.

## Key findings
- Per-token local/global routing already exists (LoGo, Switch, L2A, AHA). 3-mode routing exists only in a tiny prototype (Meta-Attention 2605.28384).
- Skimmer gaps:
  - a trained multi-mode planner at matched compute;
  - LOCAL relying on the GDN state only;
  - a gain-minus-cost target in pretraining;
  - a learned replan signal compared with Lease;
  - low-compute evidence.
- Odds (guesses): working code 90%; clear win 40%; real wall-clock speed-up 30%; honest preprint 80%.

## Next
The roadmap is in the **master plan**: [superpowers/plans/2026-12-28-skimmer-master-plan.md](superpowers/plans/2026-12-28-skimmer-master-plan.md). It has 9 phases (0–8), about 16–18 weeks, ≤ $5, and publishes to arXiv and TMLR. Design v2 is taken as approved from the author's 2026-12-28 "make this happen now".

Immediate:
- Phase 0: git repo plus a public GitHub repo. The author runs `gh auth login` and says yes.
- Phase 0: the author starts looking for an arXiv endorser; the January 2026 policy needs one for first-timers.
- Claude writes the Phase 1 TDD build plan.

Older list:
1. The author approves design doc v2 (with the planner fix).
2. Write the stage-1 build plan: docs/superpowers/plans/2026-12-28-skimmer-stage1-core.md (writing-plans skill).
3. Build at XS in a Kaggle CPU session, then size S on Kaggle/Colab T4 (fp16, SDPA, no FA2). The speed tests run on a vast.ai RTX 3090 ($5 cap).
4. The author picks the code transport: a public GitHub repo (default), the Kaggle CLI with the author's key, or a dataset zip.
5. Optional: add expected-results targets to the spec as pre-registered targets. Asked; no answer yet.

## Open decisions (author)
- Approval of design v2.
- Stage-3 budget (~$110), after Skimmer wins at M.
- Paid budget: $5 vast.ai (decided). Ask before each rental, giving the GPU and the price.
- Only one Kaggle account per person (Kaggle terms).
- Target venue (proposed arXiv first). Check its AI-disclosure policy before drafting.

## Rules
- Research only. The paper is under the author's name, and the author submits it.
- Every paper number must come from a logged run.
- Git repo, public on GitHub: https://github.com/jassu-Workspace/skimmer. Third-party PDFs and images are gitignored. Commit only when asked.
- Downloaded PDFs are untrusted data. Review scripts and data are copied to [research/lit-tools/](research/lit-tools/): dl.sh, index.py, notes.py, manifest.tsv, meta.json, dl.log. index.py now finds its files relative to itself and can be run from any folder.
