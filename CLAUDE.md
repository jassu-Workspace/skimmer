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
- fla's naive recurrent reference takes `(q, k, v, beta, g)`; the kernels take `(q, k, v, g, beta)`.
- Mode ids: LOCAL=0, FOCUS=1, GLOBAL=2, FULL=3 (`skimmer.config`).

## Complete task list: who runs it, and where
Update a row's status when it changes. `docs/STATUS.md` keeps the detail.

**Where:**
- **Laptop CPU:** Claude only. Editing, unit tests (full suite ~5 min), tiny CPU profiles. No training or paper runs.
- **CI:** GitHub Actions, free. It reruns the tests on every push.
- **Kaggle CPU / Kaggle GPU (T4×2):** the author runs these in the web UI. Kaggle GPU is about 30 h a week.
- **vast.ai 3090:** paid, $5 cap. The author rents it after approving the GPU and price.
- **Web:** accounts and submissions, done by the author.

**Status:** Done · Running · Next · Later · Author (an open author task).

| # | Task | Where | Who | Status |
|---|---|---|---|---|
| **0** | **Setup** | | | |
| 0.1 | Git repo and public GitHub repo | Laptop CPU | Claude + author | Done |
| 0.2 | CI on GitHub Actions | CI | Claude | Done |
| 0.3 | Kaggle T4 env check (fla kernels) | Kaggle GPU | Author | Done |
| 0.4 | Data prep: 16K tokenizer and ~3B tokens (`kaggle/data-prep`) | Kaggle CPU | Author | Running |
| 0.5 | Save its output as dataset `skimmer-fineweb-16k` | Web | Author | Next |
| 0.6 | Build the synthetic-mix notebook (`tools/make_synth.py`) | Laptop CPU | Claude | Next |
| 0.7 | Run it (~5 min) and save the synth shard as a dataset | Kaggle CPU | Author | Next |
| 0.8 | arXiv endorser | Web | Author | Author |
| 0.9 | Hugging Face and OpenReview accounts | Web | Author | Author |
| **1** | **Build the core** | | | |
| 1.1 | 1a model core: GDN, attention, Skip-MoE, loop, PK memory, planner (L0–L4) | Laptop CPU | Claude | Done |
| 1.2 | 1b rivals B1–B4, two-mode and KL ablations | Laptop CPU | Claude | Done |
| 1.3 | 1c training loop (fp16, DDP, checkpoints, resume) | Laptop CPU | Claude | Done |
| 1.4 | 1c eval harness: scorer, lm-eval adapter, synthetic tasks, bench | Laptop CPU | Claude | Done |
| 1.5 | XS smoke check (loss falls) | Kaggle CPU | Author | Done (PASS) |
| **2a** | **GPU port and fast decode** ([plan](docs/superpowers/plans/2026-12-28-skimmer-2a-gpu-port-and-decode.md)) | | | |
| 2a.0 | Approve the plan | — | Author | Author |
| 2a.1 | Planned mask follows the query dtype (fp16 autocast fix) | Laptop CPU | Claude | Later |
| 2a.2 | fla kernels in GDN on CUDA | Laptop CPU | Claude | Later |
| 2a.3 | Skip-MoE without per-expert syncs | Laptop CPU | Claude | Later |
| 2a.4 | Cache segment summaries during decode | Laptop CPU | Claude | Later |
| 2a.5 | Gather only the planned keys in decode | Laptop CPU | Claude | Later |
| 2a.6 | Online planning inside `step` | Laptop CPU | Claude | Later |
| 2a.7 | Per-part decode profiler (`tools/profile_step.py`) | Laptop CPU | Claude | Later |
| 2a.8 | Build the GPU check notebook | Laptop CPU | Claude | Later |
| 2a.9 | Run it: kernels, illegal-memory retest, fp16 step, throughput, decode, DDP | Kaggle GPU | Author | Later |
| **2b** | **Planner training and the go/no-go gate** | | | |
| 2b.1 | Write the 2b plan | Laptop CPU | Claude | Later |
| 2b.2 | Build Stage B (mode head, replan head) and Stage C | Laptop CPU | Claude | Later |
| 2b.3 | Fix the token budget per S run (~0.8–1B tokens) and re-estimate the schedule | Laptop CPU | Claude | Later |
| 2b.4 | Train XS with the planner, then read the gate (no mode >90%; LOCAL+FOCUS ≥30%) | Kaggle GPU | Author | Later |
| **3** | **Ladder at 40M, 3 seeds** | | | |
| 3.1 | LR sweep on short proxy runs, same budget for every model | Kaggle GPU | Author | Later |
| 3.2 | L0, L1, L2, L3 at S, 4K context, 3 seeds (12 runs) | Kaggle GPU | Author | Later |
| 3.3 | Read the logs weekly; gate: L1 within 2% of L0 NLL | Laptop CPU | Claude | Later |
| **4** | **Skimmer and the rivals** | | | |
| 4.1 | Skimmer stages A→B→C at S, 3 seeds | Kaggle GPU | Author | Later |
| 4.2 | B1–B4, two-mode and KL ablations | Kaggle GPU | Author | Later |
| 4.3 | λ sweep (≥5 values): the cost–quality curve | Kaggle GPU | Author | Later |
| 4.4 | Planner diagnostics; gate: recall@k ≥0.5 after Stage A | Laptop CPU | Claude | Later |
| **5** | **8K check and full evaluation** | | | |
| 5.1 | 8K-context check (L0, L1, Skimmer) | Kaggle GPU | Author | Later |
| 5.2 | Full eval of every final checkpoint (NLL, LAMBADA, HellaSwag, PIQA, ARC-e, WinoGrande, MQAR, NIAH, RULER, facts, arithmetic, state tracking) | Kaggle GPU | Author | Later |
| 5.3 | Statistics: mean ± 95% CI over 3 seeds, paired tests | Laptop CPU | Claude | Later |
| **6** | **Speed tests** | | | |
| 6.1 | One end-to-end benchmark script; CUDA graphs for L0 and L4 alike; `M500` preset (0.5B, speed only) | Laptop CPU | Claude | Later |
| 6.2 | Dry run of the script | Kaggle GPU | Author | Later |
| 6.3 | Approve the rental (GPU and price), then run: 40M decode/VRAM at 4K–32K, batched throughput, 0.5B at 4K–128K | vast.ai 3090 | Author | Later |
| **7** | **Analysis and paper** | | | |
| 7.1 | Decide the paper exit (pass or fail, spec §9) | Laptop CPU | Claude + author | Later |
| 7.2 | Figures and tables generated from logs only | Laptop CPU | Claude | Later |
| 7.3 | LaTeX draft and self-review (every claim checked against a log) | Laptop CPU | Claude | Later |
| 7.4 | Reproducibility: tagged code and configs; checkpoints uploaded to Hugging Face | Laptop CPU + Web | Claude + author | Later |
| **8** | **Publish** | | | |
| 8.1 | arXiv preprint (cs.LG), needs the endorser | Web | Author | Later |
| 8.2 | TMLR submission on OpenReview (anonymized, AI use disclosed) | Web | Author | Later |
| 8.3 | Optional: efficient-ML workshop | Web | Author | Later |
