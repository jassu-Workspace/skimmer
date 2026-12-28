import random

import pytest

from skimmer.config import FOCUS, FULL, GLOBAL, LOCAL, preset
from skimmer.counters import kv_bytes, kv_tokens

CFG = preset("S", "L4")  # G=256, sinks=4, local=128


def test_kv_tokens_cases():
    t, n_closed = 1000, 3
    assert kv_tokens(LOCAL, t, n_closed, [], CFG) == 0
    assert kv_tokens(FULL, t, n_closed, [], CFG) == 1001
    assert kv_tokens(FOCUS, t, n_closed, [0], CFG) == 384  # sinks inside segment 0, so 256 + 128
    assert kv_tokens(GLOBAL, t, n_closed, [], CFG) == 135  # 4 sinks + 128 local + 3 summaries


def test_focus_bound():
    rng = random.Random(0)
    for _ in range(500):
        t = rng.randrange(0, 8192)
        n_closed = (t + 1) // CFG.segment
        k = rng.randint(0, min(CFG.focus_k, n_closed))
        segs = rng.sample(range(n_closed), k)
        assert kv_tokens(FOCUS, t, n_closed, segs, CFG) <= CFG.sinks + CFG.local + k * CFG.segment


def test_short_sequence_reads_everything():
    for t in (0, 3, 50, 131):  # sinks + local cover all of [0, t]
        assert kv_tokens(FOCUS, t, 0, [], CFG) == t + 1
        assert kv_tokens(GLOBAL, t, 0, [], CFG) == t + 1


def test_focus_rejects_unclosed_segment():
    with pytest.raises(ValueError):
        kv_tokens(FOCUS, 300, 1, [1], CFG)  # segment 1 is not closed at t=300


def test_kv_bytes():
    tiny_l1, tiny_l0 = preset("TINY", "L1"), preset("TINY", "L0")
    assert kv_bytes(10, tiny_l1) == 10 * 2 * 2 * 2 * 16 * 2  # 2 attention layers, K and V, 2 kv heads, dim 16, fp16
    assert kv_bytes(10, tiny_l0) == 10 * 8 * 2 * 2 * 16 * 2  # L0: every layer is attention
