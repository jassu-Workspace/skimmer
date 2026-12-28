"""SkimmerLM: one class builds every ladder step L0–L4 from a ModelConfig."""

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from skimmer.config import FOCUS, FULL, LOCAL, ModelConfig, run_order
from skimmer.layers.attention import Attention, KVCache, build_planned_mask, planned_keys
from skimmer.layers.basic import RMSNorm, SwiGLU
from skimmer.layers.gdn import GatedDeltaNet
from skimmer.layers.moe import SkipMoE
from skimmer.layers.pkm import ProductKeyMemory
from skimmer.planner import Plan, PlannerOut, ScopePlanner, hold_plan, kl_segment_loss, segment_logp
from skimmer.rivals import make_plan as make_rival_plan


@dataclass
class ModelOut:
    logits: Tensor
    aux_loss: Tensor
    stats: dict = field(default_factory=dict)


@dataclass
class DecodeState:
    layers: list  # one entry per effective layer: KVCache for attention, GDNState (or None) for GDN
    pos: int = 0
    # online plan of L4 (step without a plan): per-row span start and held mode, focus ids and their log p
    span_start: list[int] | None = None
    mode_host: list[int] | None = None
    mode: Tensor | None = None
    focus_idx: Tensor | None = None
    focus_logp: Tensor | None = None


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
        if kind == "gdn":
            self.mixer = GatedDeltaNet(cfg)
        else:
            self.mixer = Attention(cfg, use_rope=kind == "attn_rope", planned=cfg.arch == "L4")
        if cfg.moe_experts:
            self.ffn = SkipMoE(cfg.d_model, cfg.moe_experts, cfg.expert_d_ff, cfg.moe_top_k, n_routers=n_passes)
        else:
            self.ffn = SwiGLU(cfg.d_model, cfg.d_ff)

    def _ffn(self, h: Tensor, p: int) -> tuple[Tensor, Tensor]:
        if isinstance(self.ffn, SkipMoE):
            y, aux, _ = self.ffn(h, p)
            return y, aux
        return self.ffn(h), h.new_zeros(())  # SwiGLU or the shared ProductKeyMemory

    def forward(self, x: Tensor, p: int = 0, **attn) -> tuple[Tensor, Tensor]:
        h = self.norms1[p](x)
        x = x + (self.mixer(h) if self.kind == "gdn" else self.mixer(h, **attn))
        y, aux = self._ffn(self.norms2[p](x), p)
        return x + y, aux

    def step(self, x_t: Tensor, st, p: int = 0, plan_fn=None, **attn):
        """plan_fn(x_t, cache) -> attention kwargs, called after the new token enters the cache (online L4 plan)."""
        h = self.norms1[p](x_t)
        if self.kind == "gdn":
            y, st = self.mixer.step(h, st)
        else:
            q = self.mixer.cache_step(h, st)
            if plan_fn is not None:
                attn = plan_fn(x_t, st)
            y = self.mixer.attend(q, st, **attn)
        x_t = x_t + y
        h = self.norms2[p](x_t)
        y = self.ffn.step(h, p) if isinstance(self.ffn, SkipMoE) else self.ffn(h)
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
        # one Scope Planner shared by all attention layers; it reads h_pre, the input of the first attention layer
        self.planner = ScopePlanner(cfg) if cfg.arch == "L4" else None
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

    def _first_attention(self, x: Tensor, emb: Tensor, p: int, blk: "Block") -> tuple[PlannerOut, Tensor, Tensor, Tensor]:
        """Planner outputs from h_pre = x; log p_seg against the first attention layer's segment summary keys;
        and that layer's q, k (used by the KL ablation)."""
        out = self.planner(x, emb)
        q, k, v = blk.mixer._qkv(blk.norms1[p](x), torch.arange(x.shape[1], device=x.device))
        sk, _ = blk.mixer.seg_index(k, v)
        return out, segment_logp(out.query, sk.permute(0, 2, 1, 3).flatten(2), self.cfg.segment), q, k

    def planner_out(self, idx: Tensor) -> PlannerOut:
        """Planner outputs for idx. They depend only on layers before the first attention layer."""
        x = emb = self.embed(idx)
        for blk in self.groups[0]:
            if blk.kind != "gdn":
                return self.planner(x, emb)
            x, _ = blk(x, 0)
        raise ValueError("model has no attention layer")

    def _make_plan(self, out: PlannerOut, logp: Tensor, modes: Tensor | None, explore: bool) -> Plan:
        if modes is not None:  # Stage A: forced modes; segments still come from the planner query
            return hold_plan(modes, logp, self.cfg, explore=explore)
        if self.cfg.planner != "skimmer":
            return make_rival_plan(out, logp, self.cfg)
        return hold_plan(out.mode_logits.argmax(-1), logp, self.cfg, replan_prob=out.replan_logit.sigmoid())

    def forward(
        self, idx: Tensor, modes: Tensor | None = None, plan: Plan | None = None, explore: bool = False
    ) -> ModelOut:
        """L0–L3 ignore modes and plan. L4: a fixed plan, or forced modes (Stage A), or the planner's own plan."""
        aux_total, stats = [], {}
        emb = self.embed(idx)
        T = idx.shape[1]
        attn: dict = {}

        def run(blk, x, p):
            nonlocal plan
            if self.planner is not None and blk.kind != "gdn" and not attn:
                if plan is None:
                    out, logp, q, k = self._first_attention(x, emb, p, blk)
                    plan = self._make_plan(out, logp, modes, explore)
                    stats["planner"] = out  # Stage B regresses its mode and replan logits
                    if self.cfg.seg_kl:  # ablation: bias off, so only the KL trains the segment scores
                        plan = Plan(plan.modes, plan.focus_idx, torch.zeros_like(plan.focus_logp))
                        rows = torch.arange(self.cfg.segment - 1, T, self.cfg.hold, device=idx.device)
                        aux_total.append(kl_segment_loss(q, k, logp, self.cfg.segment, rows))
                mask, kv_count = build_planned_mask(
                    torch.arange(T, device=idx.device), T, plan.modes, plan.focus_idx, plan.focus_logp,
                    T // self.cfg.segment, self.cfg, x.dtype,
                )
                attn.update(attn_mask=mask, local_rows=plan.modes == LOCAL)
                stats.update(kv_count=kv_count, mode_hist=torch.bincount(plan.modes.flatten(), minlength=4), plan=plan)
            x, aux = blk(x, p, **(attn if blk.kind != "gdn" else {}))
            aux_total.append(aux)
            return x

        x = self._run_groups(emb, run)
        return ModelOut(self.lm_head(self.norm(x)), torch.stack(aux_total).sum(), stats)

    def loss(self, idx: Tensor, targets: Tensor, **kw) -> Tensor:
        out = self(idx, **kw)
        return F.cross_entropy(out.logits.flatten(0, 1), targets.flatten()) + out.aux_loss

    def init_state(self, batch: int, max_len: int) -> DecodeState:
        w = self.embed.weight
        layers = [
            None if blk.kind == "gdn" else KVCache.empty(batch, self.cfg, max_len, device=w.device, dtype=w.dtype)
            for blk, _ in self._effective_blocks()
        ]
        return DecodeState(layers)

    def _decode_attn(self, t: int, modes: Tensor, focus_idx: Tensor, focus_logp: Tensor, m: list | None = None) -> dict:
        """Attention kwargs for decode position t: skip (all LOCAL), the mask (some row FULL), or gathered keys."""
        m = modes.tolist() if m is None else m  # the one host sync per step
        local, n_sum = modes == LOCAL, (t + 1) // self.cfg.segment
        if all(x == LOCAL for x in m):
            return {"skip": True, "local_rows": local}
        if FULL in m:
            mask, _ = build_planned_mask(
                torch.tensor([t], device=modes.device), t + 1, modes[:, None], focus_idx[:, None], focus_logp[:, None],
                n_sum, self.cfg, self.embed.weight.dtype,
            )
            return {"attn_mask": mask, "local_rows": local}
        return {"keys": planned_keys(t, modes, focus_idx, focus_logp, n_sum, self.cfg), "local_rows": local}

    def _online_plan(self, t: int, x_in: Tensor, emb: Tensor, cache: KVCache, state: DecodeState) -> dict:
        """Plan position t inside step, as forward's hold_plan does over a whole sequence: a span restarts at t = 0,
        after cfg.hold tokens, or when the replan probability passes replan_theta; FOCUS takes the top-k closed
        segments by log p_seg against the first attention layer's cached summary keys."""
        cfg = self.cfg
        out = self.planner(x_in, emb)
        best, replan = out.mode_logits[:, 0].argmax(-1), out.replan_logit[:, 0].sigmoid() > cfg.replan_theta
        best_h, replan_h = torch.stack((best, replan.long())).tolist()  # the one host sync per step
        B = len(best_h)
        if state.span_start is None:
            state.span_start, state.mode_host, state.mode = [0] * B, list(best_h), best.clone()
            state.focus_idx = torch.full((B, cfg.focus_k), -1, dtype=torch.long, device=best.device)
            state.focus_logp = torch.zeros(B, cfg.focus_k, device=best.device, dtype=self.embed.weight.dtype)
        n = (t + 1) // cfg.segment
        logp = None
        for b in range(B):
            s = state.span_start[b]
            if not (t == 0 or t - s >= cfg.hold or (t > s and replan_h[b])):
                continue
            state.span_start[b], state.mode_host[b] = t, best_h[b]
            state.mode[b] = best[b]
            state.focus_idx[b], state.focus_logp[b] = -1, 0.0
            if best_h[b] == FOCUS and n > 0:
                if logp is None:
                    keys = cache.sk[:, :, :n].permute(0, 2, 1, 3).flatten(2)  # (B, n, Hkv*D), as _first_attention
                    logp = (torch.einsum("bq,bnq->bn", out.query[:, 0], keys) / math.sqrt(keys.shape[-1])).log_softmax(-1)
                top = logp[b].topk(min(cfg.focus_k, n))
                state.focus_idx[b, : len(top.indices)] = top.indices
                state.focus_logp[b, : len(top.values)] = 0.0 if cfg.seg_kl else top.values
        return self._decode_attn(t, state.mode, state.focus_idx, state.focus_logp, state.mode_host)

    @torch.no_grad()
    def step(self, idx_t: Tensor, state: DecodeState, plan: Plan | None = None) -> tuple[Tensor, DecodeState]:
        """Decode one token. L4 follows the given plan (B, T_total), or plans online when plan is None."""
        t = state.pos
        emb = self.embed(idx_t)[:, None]
        attn: dict = {}
        online = self.planner is not None and plan is None
        if online and self.cfg.planner != "skimmer":
            raise ValueError(f"online planning is for the skimmer planner; pass a plan for {self.cfg.planner!r}")
        if self.planner is not None and plan is not None:
            attn = self._decode_attn(t, plan.modes[:, t], plan.focus_idx[:, t], plan.focus_logp[:, t])
        layer = iter(range(len(state.layers)))

        def plan_now(x_in, cache):
            attn.update(self._online_plan(t, x_in, emb, cache, state))
            return attn

        def run(blk, x, p):
            i = next(layer)
            if blk.kind == "gdn":
                x, state.layers[i] = blk.step(x, state.layers[i], p)
            elif online and not attn:
                x, state.layers[i] = blk.step(x, state.layers[i], p, plan_fn=plan_now)
            else:
                x, state.layers[i] = blk.step(x, state.layers[i], p, **attn)
            return x

        x = self._run_groups(emb, run)
        state.pos += 1
        return self.lm_head(self.norm(x))[:, 0], state
