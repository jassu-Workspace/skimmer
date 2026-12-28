from dataclasses import replace

import pytest
from torch import nn

from skimmer.config import ModelConfig, count_params, preset, run_order

ARCHS = ["L0", "L1", "L2", "L3", "L4"]


@pytest.mark.parametrize("size", ["TINY", "XS", "S"])
@pytest.mark.parametrize("arch", ARCHS)
def test_presets_build(size, arch):
    cfg = preset(size, arch)
    assert isinstance(cfg, ModelConfig)
    assert cfg.arch == arch
    assert cfg.n_heads * cfg.head_dim == cfg.d_model
    assert cfg.n_heads % cfg.n_kv_heads == 0


def test_preset_flags_follow_ladder():
    assert preset("S", "L0").moe_experts == 0 and not preset("S", "L1").loop_middle
    assert preset("S", "L2").moe_experts == 8 and preset("S", "L2").loop_middle
    assert preset("S", "L2").pkm_blocks == () and preset("S", "L3").pkm_blocks != ()
    assert preset("S", "L4").pkm_blocks == preset("S", "L3").pkm_blocks


def test_preset_rejects_unknown():
    with pytest.raises(ValueError):
        preset("XL", "L0")
    with pytest.raises(ValueError):
        preset("S", "L9")


def test_run_order():
    base = preset("TINY", "L1")
    assert run_order(replace(base, n_groups=3, loop_middle=False)) == [0, 1, 2]
    assert run_order(replace(base, n_groups=3, loop_middle=True)) == [0, 1, 1]
    assert run_order(replace(base, n_groups=4, loop_middle=True)) == [0, 1, 1, 2]
    assert run_order(replace(base, n_groups=2, loop_middle=True)) == [0, 0]  # one physical group, run twice


class _FakePKM(nn.Module):
    is_pkm = True

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(2, 2, bias=False)  # 4 params


class _Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(10, 4)  # 40 params
        self.lin = nn.Linear(4, 3, bias=False)  # 12 params
        self.head = nn.Linear(4, 10, bias=False)
        self.head.weight = self.embed.weight  # tied: counted once
        self.mem = _FakePKM()


def test_count_params():
    m = _Toy()
    assert count_params(m) == 12
    assert count_params(m, exclude_embedding=False) == 52
    assert count_params(m, exclude_pkm=False) == 16


def test_tiny_looped_presets_build_models():
    from skimmer.model import SkimmerLM

    for arch in ("L2", "L3", "L4"):
        cfg = preset("TINY", arch)
        assert max(run_order(cfg)) < cfg.n_groups - 1 + (not cfg.loop_middle)
        SkimmerLM(cfg)

