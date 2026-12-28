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
.venv/bin/pytest -q                  # unit tests, CPU, ~1 min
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
