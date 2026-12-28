# Skimmer

Research code and notes for **Skimmer**, a hybrid language-model architecture with a trained Scope Planner. For each new token, the planner decides how much of the KV cache to read: nothing, a few chosen segments, a segment index, or everything. The backbone mixes Gated DeltaNet and attention layers 3:1.

Status: design and planning. No results yet. Every number in a future paper will come from a logged run.

- Design: [docs/specs/2026-12-28-hybrid-architecture-design.md](docs/specs/2026-12-28-hybrid-architecture-design.md)
- Master plan: [docs/superpowers/plans/2026-12-28-skimmer-master-plan.md](docs/superpowers/plans/2026-12-28-skimmer-master-plan.md)
- Literature review: [docs/research/2026-12-28-literature-review.md](docs/research/2026-12-28-literature-review.md)
- Progress: [docs/STATUS.md](docs/STATUS.md)
