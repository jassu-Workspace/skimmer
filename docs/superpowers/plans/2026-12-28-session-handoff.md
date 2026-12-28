# Session handoff — 2026-12-28 (read this first after compaction)

## State right now
- Branch: `skimmer-stage1-core`, pushed and in sync. `main` holds only the first docs commit (5282631).
- **Phase 1a (model core): 15/15 tasks done, 112 tests passing, CI green** (GitHub Actions, Python 3.11 and 3.12).
- Ledger with every ruling: [2026-12-28-skimmer-stage1-core-ledger.md](2026-12-28-skimmer-stage1-core-ledger.md). The live copy is `.superpowers/sdd/2026-12-28-skimmer-stage1-core/progress.md`, gitignored.
- Phase 1b and 1c: not started. Phases 2–8: not started.
- Status file: [../../STATUS.md](../../STATUS.md). Project rules: [../../../CLAUDE.md](../../../CLAUDE.md).

## Approvals already given (do not ask again)
- The Phase 1a plan, and the planner-input change (h_pre + E(x_t), first attention layer's segment index). The spec is updated.
- The `tokenizers` dependency: **yes**.
- Merge `skimmer-stage1-core` into `main` when all tests pass: **yes**.
- Local CPU unit tests on the laptop: **yes**, for speed. Training and data prep stay on Kaggle.

## Waiting for the author's "go"
The author will compact the session, review, then say go. Do not start before that.

## Tonight's plan, in order (author has ~until 23:00)
1. **1a leftovers** (~30–45 min):
   - **Review fix 1, mask memory** (`build_planned_mask`, `src/skimmer/layers/attention.py`).
     - Problem: it builds `hit` (B, Tq, k, n_keys) and `hit * focus_logp[..., None]` (float), about 2.7 GB at S (B=8, T=4096).
     - Fix: scatter each chosen segment's logp into a per-segment table (B, Tq, n_segments_total), then gather by key segment `s // G`. `chosen` is the same table being non-empty.
     - Keep every existing test green. Add one test that bias and count equal the old behavior on a random plan.
   - **Review fix 2:** delete the unused `kv_index` / `bias` arguments and that gather path in `Attention.step`. Nothing calls them.
   - **Security 1:** pin `flash-linear-attention==0.6.2 fla-core==0.6.2` in `kaggle/env-check/env_check.py`.
   - **Security 2:** add `permissions: contents: read` to `.github/workflows/ci.yml`.
2. **1c, data-prep Kaggle CPU notebook** (~1 h). Send it with SendUserFile.
   - Download a FineWeb-Edu sample from Hugging Face (public, no token).
   - Train a 16K BPE tokenizer with HF `tokenizers`.
   - Tokenize about 3B tokens into uint16 shards in `/kaggle/working`, about 6 GB (the limit is 20 GB).
   - Add the 10% synthetic mix (recall, facts, arithmetic) only if it stays simple; otherwise defer it and ledger the decision.
   - The author imports it, keeps Accelerator: None and Internet: on, and uses Save Version → Save & Run All (unattended, ≤ 12 h). Afterwards: Output → New Dataset.
3. **1c, training loop** (~1.5–2 h):
   - minimal: fp16 + GradScaler, DDP across the 2 T4s, a checkpoint every 30 min with automatic resume, JSONL logs (seed, git hash, config);
   - Stage A modes via `sample_stage_a_modes`.
   - CPU-testable parts get tests; the DDP part is checked in Phase 2.
4. **XS-check notebook** (Kaggle CPU): clone the repo, `pip install -e .`, `python tools/xs_smoke.py`. It passes on the line `XS SMOKE PASS`.
5. **Merge to main** once tests pass (approved). Then push.
- **Deferred to tomorrow:** Phase 1b (rivals B1–B4, two-mode and KL ablations; not needed until Phase 4) and the 1c eval harness (lm-eval-harness adapter, MQAR, NIAH/RULER, speed benchmarks).
- **Proposed, not decided:** reorder the master plan to start Phase 2's GPU kernel checks early (they need only 1a). The author was asked and hasn't answered.

## How the author wants to work (from memory notes)
- **Don't over-engineer.** Smallest change that works.
- **Push all work to GitHub at every session end** (feature branch; main only with a yes).
- The author runs Kaggle jobs **in the web UI** themselves. Give click steps and files to import. No Kaggle CLI, no driving the built-in browser, no polling. One Kaggle account only.
- Explain simply ("like I'm 10"), with simple visuals, and label estimates as estimates.
- $5 vast.ai cap, for the RTX 3090 speed tests only; ask before any rental. Never handle keys or passwords.
- No subagents unless the author types `/super`.

## Commands and tools
- Venv: `.venv` (torch 2.16.0+cpu, ruff 0.17.8, pytest). Tests: `.venv/bin/ruff check src tests && .venv/bin/pytest -q` (~55 s).
- CI wait: `tools/ci_wait.sh`.
- Skill scripts, for task-start and task-done in later plans: `/home/jas/.config/Claude/local-agent-mode-sessions/fc2037ae-2763-41c7-bb81-398a59a65457/f742f76d-9ed4-4508-9419-33d89f0d635c/rpm/plugin_01JETPTMWTgidsotmEhVkQTG/skills/executing-plans/scripts/`.
- Kaggle CPU session: 4 cores, 30 GB RAM, 12 h, 20 GB saved in `/kaggle/working`, internet on.

## Key technical facts
- The T4 kernel check passed: fla chunk fwd/bwd work.
  - fp16 recurrent output is non-finite, so use fp32 for decode, and keep the gate g in fp32.
  - The first call compiles for ~70 s.
  - The pure-PyTorch fallback is too slow to train with (~60 GPU-h per run).
- fla `naive_recurrent_gated_delta_rule` takes `(q, k, v, beta, g)`; the kernels take `(q, k, v, g, beta)`.
- Presets: S d=512, 12 layers, 37.76M non-embedding; XS d=224, 4.71M. Matched widths are in `config._MATCHED_WIDTH`.
- L4 decode currently needs the plan from the caller. Online planning inside `step` is needed before the Phase 2 speed tests.
