"""SkimmerLM: one class builds every ladder step L0–L4 from a ModelConfig."""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from skimmer.config import ModelConfig, run_order
from skimmer.layers.attention import Attention, KVCache
from skimmer.layers.basic import RMSNorm, SwiGLU
from skimmer.layers.gdn import GatedDeltaNet


@dataclass
class ModelOut:
    logits: Tensor
    aux_loss: Tensor
    stats: dict = field(default_factory=dict)


@dataclass
class DecodeState:
    layers: list  # one entry per effective layer: KVCache for attention, GDNState (or None) for GDN


def layer_kinds(cfg: ModelConfig) -> list[str]:
    """Mixer kind per layer of one group: L0 is all RoPE attention; L1+ is [GDN, GDN, GDN, NoPE attention]."""
    return ["attn_rope"] * 4 if cfg.arch == "L0" else ["gdn", "gdn", "gdn", "attn"]


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, kind: str):
        super().__init__()
        self.kind = kind
        self.norm1, self.norm2 = RMSNorm(cfg.d_model), RMSNorm(cfg.d_model)
        self.mixer = GatedDeltaNet(cfg) if kind == "gdn" else Attention(cfg, use_rope=kind == "attn_rope")
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.mixer(self.norm1(x))
        return x + self.ffn(self.norm2(x))

    def step(self, x_t: Tensor, st):
        h = self.norm1(x_t)
        if self.kind == "gdn":
            y, st = self.mixer.step(h, st)
        else:
            y = self.mixer.step(h, st)
        x_t = x_t + y
        return x_t + self.ffn(self.norm2(x_t)), st


class SkimmerLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.order = run_order(cfg)
        n_physical = cfg.n_groups - 1 if cfg.loop_middle else cfg.n_groups
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.groups = nn.ModuleList(
            nn.ModuleList(Block(cfg, kind) for kind in layer_kinds(cfg)) for _ in range(n_physical)
        )
        self.norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight  # tied

    def _effective_blocks(self):
        for g in self.order:
            yield from self.groups[g]

    def forward(self, idx: Tensor, modes: Tensor | None = None, focus: Tensor | None = None) -> ModelOut:
        x = self.embed(idx)
        for blk in self._effective_blocks():
            x = blk(x)
        return ModelOut(self.lm_head(self.norm(x)), x.new_zeros(()))

    def loss(self, idx: Tensor, targets: Tensor) -> Tensor:
        out = self(idx)
        return F.cross_entropy(out.logits.flatten(0, 1), targets.flatten()) + out.aux_loss

    def init_state(self, batch: int, max_len: int) -> DecodeState:
        w = self.embed.weight
        layers = [
            None if blk.kind == "gdn" else KVCache.empty(batch, self.cfg, max_len, device=w.device, dtype=w.dtype)
            for blk in self._effective_blocks()
        ]
        return DecodeState(layers)

    @torch.no_grad()
    def step(self, idx_t: Tensor, state: DecodeState, plan=None) -> tuple[Tensor, DecodeState]:
        x = self.embed(idx_t)[:, None]
        for i, blk in enumerate(self._effective_blocks()):
            x, state.layers[i] = blk.step(x, state.layers[i])
        return self.lm_head(self.norm(x))[:, 0], state
