"""Analytic KV-read counts. Every KV-read claim in the paper comes from these, checked against masks in tests."""

from collections.abc import Sequence

from skimmer.config import FOCUS, FULL, GLOBAL, LOCAL, ModelConfig


def _window(t: int, cfg: ModelConfig) -> set[int]:
    """Sink and local-window positions visible to position t (0-indexed, inclusive)."""
    return set(range(min(cfg.sinks, t + 1))) | set(range(max(0, t - cfg.local + 1), t + 1))


def kv_tokens(mode: int, t: int, n_closed: int, focus_segs: Sequence[int], cfg: ModelConfig) -> int:
    """KV entries position t reads in one attention layer under a mode."""
    if mode == LOCAL:
        return 0
    if mode == FULL:
        return t + 1
    if mode == GLOBAL:
        return len(_window(t, cfg)) + n_closed
    if mode == FOCUS:
        bad = [j for j in focus_segs if not 0 <= j < n_closed]
        if bad:
            raise ValueError(f"FOCUS segments {bad} are not closed at t={t} (n_closed={n_closed})")
        read = _window(t, cfg)
        for j in focus_segs:
            read |= set(range(j * cfg.segment, (j + 1) * cfg.segment))
        return len(read)
    raise ValueError(f"unknown mode {mode}")


def n_attention_layers(cfg: ModelConfig) -> int:
    """Attention layers that keep a KV cache. With the loop, each pass of the looped group has its own cache."""
    return cfg.n_layers if cfg.arch == "L0" else cfg.n_groups


def kv_bytes(tokens: int, cfg: ModelConfig, bytes_per_elem: int = 2) -> int:
    """Bytes of K and V read for `tokens` entries across all attention layers."""
    return tokens * n_attention_layers(cfg) * 2 * cfg.n_kv_heads * cfg.head_dim * bytes_per_elem


def flops_forward(cfg: ModelConfig, seq_len: int) -> int:
    """Analytic matmul FLOPs of one forward pass of L0 (all modes FULL), batch 1.

    Counts every Linear (2*m*n*k) and the two T x T attention products, as torch's FlopCounterMode does.
    """
    if cfg.arch != "L0":
        raise ValueError("flops_forward covers L0 only; hybrid FLOPs are measured with FlopCounterMode")
    T, d, hd = seq_len, cfg.d_model, cfg.head_dim
    qo = 2 * T * d * cfg.n_heads * hd * 2
    kv = 2 * T * d * cfg.n_kv_heads * hd * 2
    scores = 2 * 2 * T * T * cfg.n_heads * hd
    ffn = 2 * T * d * cfg.d_ff * 3
    head = 2 * T * d * cfg.vocab_size
    return cfg.n_layers * (qo + kv + scores + ffn) + head
