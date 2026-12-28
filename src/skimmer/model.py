"""SkimmerLM: one class builds every ladder step L0–L4 from a ModelConfig."""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from skimmer.config import ModelConfig, run_order
from skimmer.layers.attention import Attention, KVCache
from skimmer.layers.basic import RMSNorm, SwiGLU
from skimmer.layers.gdn import GatedDeltaNet
from skimmer.layers.moe import SkipMoE
from skimmer.layers.pkm import ProductKeyMemory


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
    """Pre-norm block. A looped block keeps one norm pair (and MoE router) per pass; mixer and experts are shared."""

    def __init__(self, cfg: ModelConfig, kind: str, n_passes: int = 1):
        super().__init__()
        self.kind = kind
        self.norms1 = nn.ModuleList(RMSNorm(cfg.d_model) for _ in range(n_passes))
        self.norms2 = nn.ModuleList(RMSNorm(cfg.d_model) for _ in range(n_passes))
        self.mixer = GatedDeltaNet(cfg) if kind == "gdn" else Attention(cfg, use_rope=kind == "attn_rope")
        if cfg.moe_experts:
            self.ffn = SkipMoE(cfg.d_model, cfg.moe_experts, cfg.expert_d_ff, cfg.moe_top_k, n_routers=n_passes)
        else:
            self.ffn = SwiGLU(cfg.d_model, cfg.d_ff)

    def _ffn(self, h: Tensor, p: int) -> tuple[Tensor, Tensor]:
        if isinstance(self.ffn, SkipMoE):
            y, aux, _ = self.ffn(h, p)
            return y, aux
        return self.ffn(h), h.new_zeros(())  # SwiGLU or the shared ProductKeyMemory

    def forward(self, x: Tensor, p: int = 0) -> tuple[Tensor, Tensor]:
        x = x + self.mixer(self.norms1[p](x))
        y, aux = self._ffn(self.norms2[p](x), p)
        return x + y, aux

    def step(self, x_t: Tensor, st, p: int = 0):
        h = self.norms1[p](x_t)
        if self.kind == "gdn":
            y, st = self.mixer.step(h, st)
        else:
            y = self.mixer.step(h, st)
        x_t = x_t + y
        y, _ = self._ffn(self.norms2[p](x_t), p)
        return x_t + y, st


class SkimmerLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.order = run_order(cfg)
        n_physical = cfg.n_groups - 1 if cfg.loop_middle else cfg.n_groups
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.embed.weight, std=0.02)
        passes = [self.order.count(g) for g in range(n_physical)]
        self.groups = nn.ModuleList(
            nn.ModuleList(Block(cfg, kind, passes[g]) for kind in layer_kinds(cfg)) for g in range(n_physical)
        )
        if cfg.pkm_blocks:  # one shared memory replaces the FFN of the listed physical layers (spec C5)
            physical = [blk for group in self.groups for blk in group]
            if max(cfg.pkm_blocks) >= len(physical):
                raise ValueError(f"pkm_blocks {cfg.pkm_blocks} out of range for {len(physical)} physical layers")
            self.pkm = ProductKeyMemory(cfg.d_model, cfg.pkm_sub_keys, cfg.pkm_topk)
            for i in cfg.pkm_blocks:
                physical[i].ffn = self.pkm
        # second-pass input = first-pass output + beta * group input (spec C4 anchor, init 0.1)
        self.loop_beta = nn.Parameter(torch.tensor(0.1)) if cfg.loop_middle else None
        self.norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight  # tied

    def schedule(self) -> list[tuple[int, int]]:
        """(physical group, pass index) for each effective group."""
        return [(g, self.order[:i].count(g)) for i, g in enumerate(self.order)]

    def _effective_blocks(self):
        for g, p in self.schedule():
            for blk in self.groups[g]:
                yield blk, p

    def _run_groups(self, x: Tensor, run_block) -> Tensor:
        group_in: dict[int, Tensor] = {}
        for g, p in self.schedule():
            if p == 0:
                group_in[g] = x
            else:
                x = x + self.loop_beta * group_in[g]
            for blk in self.groups[g]:
                x = run_block(blk, x, p)
        return x

    def forward(self, idx: Tensor, modes: Tensor | None = None, focus: Tensor | None = None) -> ModelOut:
        aux_total = []

        def run(blk, x, p):
            x, aux = blk(x, p)
            aux_total.append(aux)
            return x

        x = self._run_groups(self.embed(idx), run)
        return ModelOut(self.lm_head(self.norm(x)), torch.stack(aux_total).sum())

    def loss(self, idx: Tensor, targets: Tensor) -> Tensor:
        out = self(idx)
        return F.cross_entropy(out.logits.flatten(0, 1), targets.flatten()) + out.aux_loss

    def init_state(self, batch: int, max_len: int) -> DecodeState:
        w = self.embed.weight
        layers = [
            None if blk.kind == "gdn" else KVCache.empty(batch, self.cfg, max_len, device=w.device, dtype=w.dtype)
            for blk, _ in self._effective_blocks()
        ]
        return DecodeState(layers)

    @torch.no_grad()
    def step(self, idx_t: Tensor, state: DecodeState, plan=None) -> tuple[Tensor, DecodeState]:
        layer = iter(range(len(state.layers)))

        def run(blk, x, p):
            i = next(layer)
            x, state.layers[i] = blk.step(x, state.layers[i], p)
            return x

        x = self._run_groups(self.embed(idx_t)[:, None], run)
        return self.lm_head(self.norm(x))[:, 0], state
