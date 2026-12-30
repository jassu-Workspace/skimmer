# Skimmer — project instructions

Research code for Skimmer, a hybrid LM with a trained Scope Planner. Start at `docs/STATUS.md`, then the plan it names.

## Standing rules (author's orders)
- **At the end of every session, commit and push all work to GitHub immediately.** Use the feature branch, never `main` without the author's yes. Cloud sessions lose anything not pushed.
- **Don't over-engineer.** Build only what the current phase needs; prefer deleting code; no speculative options or layers.
- Research only. Every paper number comes from a logged run with its seed.
- GPU training runs on free Kaggle, one account only. The author runs Kaggle jobs in the web UI: give click steps and code to paste.
- Paid GPU: at most $5 on vast.ai (RTX 3090), for the speed tests only. Ask before each rental, with the GPU and price.
- Never handle keys, tokens or passwords. Third-party PDFs and images stay gitignored.

## Commands
```bash
python -m venv .venv && .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e ".[test]"
.venv/bin/ruff check src tests      # lint (ruff pinned in pyproject)
.venv/bin/pytest -q                  # unit tests, CPU, ~5 min
tools/ci_wait.sh                     # wait for the GitHub Actions run of HEAD
```

## Layout
- `src/skimmer/`: config, counters, layers/ (attention, gdn, moe, pkm, basic), planner, model.
- `tests/`: one file per module.
- `docs/specs/` is the design (the authority). `docs/superpowers/plans/` holds the plans and ledgers. `docs/research/` holds the literature.
- `kaggle/`: Kaggle job scripts and notebooks. `tools/`: CI wait and the XS smoke check.

## Gotchas
- fla kernels need `flash-linear-attention` and `fla-core` 0.6.2, installed with `--no-deps`.
- On the T4, keep the GDN gate g in fp32; fp16 recurrent output is non-finite.
- fla's naive recurrent reference takes `(q, k, v, beta, g)`; the chunk kernel takes `(q, k, v, g, beta)`; `fused_recurrent` takes `(q, k, v, g, gk, gv, beta)`, so pass `beta=` by name.
- Mode ids: LOCAL=0, FOCUS=1, GLOBAL=2, FULL=3 (`skimmer.config`).

## Task order: what runs where
Mark a step Done when it finishes. The details for each phase are in the master plan and `docs/STATUS.md`.

1. Phase 0 setup (repo, CI) — Laptop CPU + CI — Done
2. Phase 0 env check (fla kernels) — Kaggle GPU — Done
3. Phase 1 build (model core, rivals, training loop, eval) — Laptop CPU — Done
4. Phase 1 XS smoke check — Kaggle CPU — Done (PASS)
5. Phase 0 data prep (tokenizer + 3B tokens) — Kaggle CPU — Done (4,257 s)
6. Phase 0 save data as dataset `skimmer-fineweb-16k` — Web (author) — Done
7. Phase 2a code (tasks 1–8) — Laptop CPU — Done (branch `skimmer-2a`, CI PASS)
8. Phase 0 synthetic-mix notebook build — Laptop CPU — Done (`kaggle/synth-mix/synth_mix.ipynb`)
9. Phase 0 synthetic-mix run (~5 min), save as dataset `skimmer-synth` — Kaggle CPU (author) — Done (run, 429 s)
10. Phase 2a GPU check — Kaggle GPU (author) — Done (kernels, train step, throughput PASS; decode/DDP rerun in `kaggle/phase2/phase2.ipynb`)
11. Phase 2b planner training build (Stage B/C) — Laptop CPU — Done (branch `skimmer-2b`)
12. Phase 2b XS planner run and go/no-go gate — Kaggle GPU (author) — Done (GATE PASS `C_lam0.05_lr0.0002`, 2026-12-29)
13. Phase 3 ladder: LR sweep, then L0–L3 × 3 seeds — Kaggle GPU (author); Claude reads the logs on Laptop CPU — Visit 1 OOM fixed (1bb72cc); rerun visit 1 (`kaggle/phase3/phase3.ipynb`)
14. Phase 4 Skimmer A→B→C, rivals, ablations, λ sweep — Kaggle GPU (author)
15. Phase 5 8K check and full eval — Kaggle GPU (author); statistics on Laptop CPU
16. Phase 6 benchmark script, CUDA graphs for L0 and L4, `M500` 0.5B preset — Laptop CPU
17. Phase 6 dry run — Kaggle GPU (author)
18. Phase 6 speed test — vast.ai 3090, $5 cap, author approves the rental
19. Phase 7 analysis and paper — Laptop CPU
20. Phase 8 arXiv and TMLR — Web (author)

At any time, the author also has: the arXiv endorser, and Hugging Face and OpenReview accounts — Web.
The laptop only edits code and runs unit tests (~5 min). No training or paper numbers ever come from it.
