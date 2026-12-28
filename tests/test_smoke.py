import torch

import skimmer


def _major_minor(v: str) -> tuple[int, int]:
    major, minor = v.split("+")[0].split(".")[:2]
    return int(major), int(minor)


def test_import():
    assert skimmer.__version__ == "0.0.1"
    assert _major_minor(torch.__version__) >= (2, 6)
