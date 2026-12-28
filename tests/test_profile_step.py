import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("profile_step", Path(__file__).parents[1] / "tools" / "profile_step.py")
profile_step = importlib.util.module_from_spec(spec)
spec.loader.exec_module(profile_step)


def test_profile_reports_parts_and_restores_methods():
    from skimmer.layers.gdn import GatedDeltaNet

    orig = GatedDeltaNet.step
    row = profile_step.profile("TINY", "L4", 40, steps=4)
    assert row["TOTAL"] > 0 and row["GDN layers"] > 0
    assert sum(v for k, v in row.items() if k not in ("TOTAL", "other")) <= row["TOTAL"] * 1.05
    assert GatedDeltaNet.step is orig
