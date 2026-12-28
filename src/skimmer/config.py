"""Model configuration, size presets and parameter counting for the L0–L4 ladder."""

from dataclasses import dataclass
from typing import Literal

from torch import nn

Arch = Literal["L0", "L1", "L2", "L3", "L4"]
LOCAL, FOCUS, GLOBAL, FULL = 0, 1, 2, 3  # Scope Planner modes
ARCHS: tuple[str, ...] = ("L0", "L1", "L2", "L3", "L4")
PLANNERS = ("skimmer", "b1", "b2", "b3_full", "b3_local", "b4", "two_mode")


@dataclass(frozen=True)
class ModelConfig:
    arch: Arch
    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    n_groups: int  # effective groups of [GDN, GDN, GDN, ATTN]; L0 uses 4 attention layers per group
    d_ff: int
    max_seq_len: int
    vocab_size: int = 16384
    moe_experts: int = 0
    moe_top_k: int = 2
    expert_d_ff: int = 0
    loop_middle: bool = False
    pkm_blocks: tuple[int, ...] = ()
    pkm_sub_keys: int = 256
    pkm_topk: int = 32
    segment: int = 256
    sinks: int = 4
    local: int = 128
    focus_k: int = 4
    hold: int = 64
    replan_theta: float = 0.5
    explore_eps: float = 0.1
    planner: str = "skimmer"  # or a rival / ablation from PLANNERS (spec §7), all on the L4 backbone
    seg_kl: bool = False  # ablation: segment scores trained by KL to full-attention mass, bias off
    b4_budget: float = 0.25  # B4: share of tokens that get FULL attention

    def __post_init__(self):
        if self.planner not in PLANNERS:
            raise ValueError(f"unknown planner {self.planner!r}; expected one of {PLANNERS}")

    @property
    def n_layers(self) -> int:
        return 4 * self.n_groups


# size -> (d_model, n_heads, n_kv_heads, head_dim, n_groups, d_ff, max_seq_len, vocab_size)
_SIZES = {
    "TINY": (64, 4, 2, 16, 2, 192, 1024, 256),
    "XS": (224, 7, 7, 32, 2, 576, 1024, 16384),
    "S": (512, 8, 4, 64, 3, 1536, 8192, 16384),
}


# Widths that keep every ladder step within +-2% of L0's non-embedding parameters (PK memory excluded), found by
# bisection in Phase 1a Task 15. L1 has no experts, so it matches through its dense FFN width; L2-L4 through
# expert width, which also gives back the parameters lost to the loop and the memory (spec §13).
_MATCHED_WIDTH = {
    ("XS", "L1"): 512, ("XS", "L2"): 176, ("XS", "L3"): 232, ("XS", "L4"): 224,
    ("S", "L1"): 1272, ("S", "L2"): 288, ("S", "L3"): 328, ("S", "L4"): 320,
}


def preset(size: str, arch: str) -> ModelConfig:
    """Build the config for a ladder step at a size. XS and S widths are parameter-matched to L0."""
    if size not in _SIZES:
        raise ValueError(f"unknown size {size!r}; expected one of {sorted(_SIZES)}")
    if arch not in ARCHS:
        raise ValueError(f"unknown arch {arch!r}; expected one of {ARCHS}")
    d, h, kv, hd, g, d_ff, max_len, vocab = _SIZES[size]
    step = ARCHS.index(arch)
    moe = step >= 2  # L2+: Skip-MoE in every block and the group loop
    width = _MATCHED_WIDTH.get((size, arch))
    expert_d_ff = (width or d_ff // 4) if moe else 0
    if arch == "L1" and width:
        d_ff = width
    return ModelConfig(
        arch=arch,  # type: ignore[arg-type]
        d_model=d,
        n_heads=h,
        n_kv_heads=kv,
        head_dim=hd,
        n_groups=g,
        d_ff=d_ff,
        max_seq_len=max_len,
        vocab_size=vocab,
        moe_experts=8 if moe else 0,
        expert_d_ff=expert_d_ff,
        loop_middle=moe,
        pkm_blocks=((g - 1) * 2,) if step >= 3 else (),  # middle FFN of the 4(g-1) physical layers (L3+ loop)
    )


def run_order(cfg: ModelConfig) -> list[int]:
    """Effective order of physical groups. With the loop, n_groups-1 physical groups exist and the middle one
    (group 1, or group 0 when only one exists) runs twice."""
    if not cfg.loop_middle:
        return list(range(cfg.n_groups))
    physical = cfg.n_groups - 1
    m = 1 if physical >= 2 else 0  # the looped group: the middle one, or the only one
    return [*range(m + 1), m, *range(m + 1, physical)]


def count_params(model: nn.Module, exclude_embedding: bool = True, exclude_pkm: bool = True) -> int:
    """Unique parameters, optionally without nn.Embedding tables and modules flagged `is_pkm`."""
    skip: set[int] = set()
    for m in model.modules():
        if (exclude_embedding and isinstance(m, nn.Embedding)) or (exclude_pkm and getattr(m, "is_pkm", False)):
            skip.update(id(p) for p in m.parameters())
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        if id(p) not in seen and id(p) not in skip:
            seen.add(id(p))
            total += p.numel()
    return total
