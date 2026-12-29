# Phase 3 ladder (L0–L3 at S, 4K, 3 seeds) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax.

**Goal:** One Kaggle notebook that runs all of Phase 3: an LR sweep, then L0–L3 × 3 seeds at 0.5B tokens, then the L1-vs-L0 gate.

**Architecture:** `kaggle/phase3/phase3.py` drives `skimmer.train` (as `xs_planner.py` does) and reuses its `link_data` and `done`. Runs resume across Kaggle versions: the author attaches the previous version's output, and unfinished runs continue from their own `ckpt.pt` (train.py's exact resume).

**Tech Stack:** Python 3.13 on Kaggle, torch DDP via `torch.distributed.run`, the existing `skimmer.train` CLI.

**Spec:** `docs/specs/2026-12-28-hybrid-architecture-design.md`; master plan Phase 3 (`docs/superpowers/plans/2026-12-28-skimmer-master-plan.md`).

## Global Constraints
- S size, seq 4096, 0.5B tokens per main run (author, 2026-12-29), seeds 0 1 2.
- The same LR sweep for every model: lr ∈ {1e-3, 2e-3, 4e-3}, 30M tokens per sweep run, seed 0.
- Gate: mean final val_loss of L1 ≤ 1.02 × that of L0 (master plan Phase 3).
- ~90% of compute: every GPU via torchrun, OMP_NUM_THREADS = round(0.9 × cores / GPUs) (memory rule).
- One notebook for the whole phase; Kaggle 12 h sessions, stop starting work after 11.5 h.
- Every number comes from a logged run with its seed.

## Review Focus
- A run stopped by the time limit: the next version (old output attached) resumes it, not restarts it.
- A diverged sweep run (non-finite val_loss): never picked as best.
- Gate before all 12 runs finish: no PASS/FAIL, only progress.
- 4K speed far below the estimate: printed as `SPEED WARN` after the sweep so the author can stop.
- Datasets missing: Cell 1 fails at once (Phase 2 check).

---

### Task 1: `kaggle/phase3/phase3.py` runner

**Files:** Create `kaggle/phase3/phase3.py`, `kaggle/phase3/phase3.ipynb`. Test `tests/test_phase3.py`.

**Interfaces:**
- Consumes: `xs_planner.link_data(roots, data) -> Path`, `xs_planner.done(out) -> bool`.
- Produces: `restore(roots, runs) -> None` (copies finished runs and unfinished runs with `ckpt.pt`), `last(out, key) -> float | None` (last logged value of `key`), `main(argv)`.

- [ ] Step 1: tests (fake `subprocess.run` writes logs):
  - `test_restore_copies_done_and_resumable_runs`: done run and run with ckpt copied; run without ckpt not.
  - `test_sweep_then_main_runs_use_best_lr_and_gate_passes`: 12 sweep dirs `sweep_{arch}_lr{lr}`, then main dirs `{arch}_s{seed}` with `--lr` = best sweep lr; last line `PHASE3 GATE PASS`.
  - `test_diverged_sweep_run_never_best`: nan val_loss at lr 4e-3, lowest otherwise; best is finite.
  - `test_gate_fails_when_l1_over_2pct_worse`: exit 1, `PHASE3 GATE FAIL`.
  - `test_time_limit_stops_with_resume_message`: a run without a done record → SystemExit naming resume.
- [ ] Step 2: run, watch fail. Step 3: implement. Step 4: run, pass.
- [ ] Step 5: notebook: Cell 1 = Phase 2 setup (clone `main`, input check); Cell 2 = `python kaggle/phase3/phase3.py --nproc {GPUS}`.
- [ ] Step 6: ruff + full pytest; commit; push.

Speed estimate (STATUS, 0.5B tokens at 4K on 2×T4): L0 13 h, L1–L3 8 h. `SPEED WARN` if a sweep run's tok/s implies > 1.2× that.
