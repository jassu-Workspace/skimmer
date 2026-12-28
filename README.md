# Skimmer

Research code and notes for **Skimmer**, a hybrid language-model architecture with a trained Scope Planner. For each new token, the planner decides how much of the KV cache to read: nothing, a few chosen segments, a segment index, or everything. The backbone mixes Gated DeltaNet and attention layers 3:1.

Status: design and planning. No results yet. Every number in a future paper will come from a logged run.

## Transformer vs Skimmer, at a glance

![What each model reads for a new token](docs/figures/what_each_reads.png)

First measurements, on tiny untrained models on CPU. They show the design works as built. They say nothing about quality yet.

![KV memory read and time per token](docs/figures/measured_memory_and_speed.png)

Skimmer reads 6.4x less memory per token but is about 3x slower today. The breakdown below shows why: the GDN layers run as many small PyTorch operations instead of one fused kernel, and the Skip-MoE router waits on the CPU once per expert. Phase 2 targets both.

![Where the time for one token goes](docs/figures/time_breakdown.png)

- Design: [docs/specs/2026-12-28-hybrid-architecture-design.md](docs/specs/2026-12-28-hybrid-architecture-design.md)
- Master plan: [docs/superpowers/plans/2026-12-28-skimmer-master-plan.md](docs/superpowers/plans/2026-12-28-skimmer-master-plan.md)
- Literature review: [docs/research/2026-12-28-literature-review.md](docs/research/2026-12-28-literature-review.md)
- Progress: [docs/STATUS.md](docs/STATUS.md)
