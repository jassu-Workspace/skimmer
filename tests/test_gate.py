import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("gate", Path(__file__).parents[1] / "tools" / "gate.py")
gate_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate_mod)
gate = gate_mod.gate
REF = 3.0  # the Stage A model's all-FULL val loss


def ev(hist, plan=3.0, full=3.0):
    return {"mode_hist": hist, "val_loss_plan": plan, "val_loss": full, "kv_frac": 0.5}


def test_gate_pass():
    ok, lines = gate({"B_lam0.02": ev([30, 20, 10, 40], plan=3.03)}, REF)
    assert ok and lines[-1] == "GATE PASS B_lam0.02"


def test_gate_fails_one_mode_dominates():
    ok, lines = gate({"B_lam0.0": ev([1, 1, 1, 97])}, REF)
    assert not ok and "FULL 97%" in lines[0] and lines[-1].startswith("GATE FAIL")


def test_gate_fails_quality_against_stage_a_not_itself():
    # Stage C made the whole model worse: +0.25% against itself, +1.7% against Stage A
    ok, lines = gate({"C_lam0.05": ev([40, 20, 10, 30], plan=3.05, full=3.0425)}, REF)
    assert not ok and "loss +1.7%" in lines[0]


def test_gate_fails_savings():
    ok, lines = gate({"B_lam0.02": ev([10, 10, 40, 40])}, REF)
    assert not ok and "LOCAL+FOCUS 20%" in lines[0]


def test_gate_picks_largest_savings():
    ok, lines = gate({"B_lam0.0": ev([20, 20, 20, 40]), "B_lam0.05": ev([40, 20, 10, 30])}, REF)
    assert ok and lines[-1] == "GATE PASS B_lam0.05"


def test_cli_reads_runs_against_stage_a(tmp_path, capsys):
    def write(name, recs):
        (tmp_path / name).mkdir()
        (tmp_path / name / "log.jsonl").write_text("\n".join(json.dumps(r) for r in recs))

    write("A", [{"event": "start"}, {"event": "eval", "step": 1, "val_loss": 9.0}, {"event": "eval", "step": 2, "val_loss": REF}])
    write("B_lam0.0", [{"event": "start"}, {"event": "eval", "step": 2, **ev([1, 1, 1, 97])}])
    write("C_lam0.02", [{"event": "start"}, {"event": "eval", "step": 1, **ev([0, 0, 0, 1])},
                        {"event": "eval", "step": 2, **ev([30, 20, 10, 40])}])
    assert gate_mod.main([str(tmp_path / n) for n in ("A", "B_lam0.0", "C_lam0.02")]) == 0
    assert capsys.readouterr().out.strip().splitlines()[-1] == "GATE PASS C_lam0.02"
