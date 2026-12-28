import pytest

from skimmer.config import count_params, preset
from skimmer.model import SkimmerLM


@pytest.mark.parametrize("size", ["XS", "S"])
@pytest.mark.parametrize("arch", ["L1", "L2", "L3", "L4"])
def test_param_match(size, arch):
    base = count_params(SkimmerLM(preset(size, "L0")))
    n = count_params(SkimmerLM(preset(size, arch)))
    assert abs(n - base) <= 0.02 * base, f"{size} {arch}: {n} vs L0 {base} ({100 * (n - base) / base:+.1f}%)"


def test_pkm_reported():
    model = SkimmerLM(preset("XS", "L3"))
    table = sum(p.numel() for p in model.pkm.parameters())
    assert count_params(model, exclude_pkm=False) - count_params(model) == table
