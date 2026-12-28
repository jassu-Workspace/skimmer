import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("gate", Path(__file__).parents[1] / "tools" / "gate.py")
gate_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate_mod)
gate = gate_mod.gate


def ev(hist, plan=3.0, full=3.0):
    return {"mode_hist": hist, "val_loss_plan": plan, "val_loss": full, "kv_frac": 0.5}


def test_gate_pass():
    ok, lines = gate({0.02: ev([30, 20, 10, 40], plan=3.03)})
    assert ok and lines[-1] == "GATE PASS lam=0.02"


def test_gate_fails_one_mode_dominates():
    ok, lines = gate({0.0: ev([1, 1, 1, 97])})
    assert not ok and "FULL 97%" in lines[0] and lines[-1].startswith("GATE FAIL")


def test_gate_fails_quality():
    ok, lines = gate({0.05: ev([40, 20, 10, 30], plan=3.05)})
    assert not ok and "loss +1.7%" in lines[0]


def test_gate_fails_savings():
    ok, lines = gate({0.02: ev([10, 10, 40, 40])})
    assert not ok and "LOCAL+FOCUS 20%" in lines[0]


def test_gate_picks_largest_savings():
    ok, lines = gate({0.0: ev([20, 20, 20, 40]), 0.05: ev([40, 20, 10, 30])})
    assert ok and lines[-1] == "GATE PASS lam=0.05"


def test_cli_reads_stage_c_logs(tmp_path, capsys):
    for lam, hist in [(0.0, [1, 1, 1, 97]), (0.02, [30, 20, 10, 40])]:
        run = tmp_path / f"C_lam{lam}"
        run.mkdir()
        recs = [{"event": "start", "config": {"lam": lam}}, {"event": "eval", "step": 1, **ev([0, 0, 0, 1])},
                {"event": "eval", "step": 2, **ev(hist)}]
        (run / "log.jsonl").write_text("\n".join(json.dumps(r) for r in recs))
    assert gate_mod.main([str(p) for p in sorted(tmp_path.iterdir())]) == 0
    assert capsys.readouterr().out.strip().splitlines()[-1] == "GATE PASS lam=0.02"
