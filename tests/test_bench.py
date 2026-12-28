import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("bench", Path(__file__).parents[1] / "tools" / "bench.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def test_bench_smoke_cpu():
    rows = {r["arch"]: r for r in bench.bench("TINY", ["L0", "L4"], [300], "cpu", steps=4)}
    for r in rows.values():
        assert r["len"] == 300 and r["decode_ms_per_token"] > 0 and r["kv_bytes_per_token"] > 0
        assert r["peak_mem_bytes"] is None  # only measured on CUDA
    assert rows["L4"]["kv_bytes_per_token"] <= rows["L0"]["kv_bytes_per_token"]
