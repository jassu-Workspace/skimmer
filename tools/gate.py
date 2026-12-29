"""Phase 2 go/no-go gate (master plan): read each planner run's final eval and decide.

    python tools/gate.py runs/A runs/B_lam0.0 runs/C_lam0.0_lr0.0002 ...

The first run is Stage A: its final all-FULL val loss is the quality reference. Pass for a run: no planned mode above
90% of positions, LOCAL+FOCUS at least 30%, and the plan's val loss at most 1% above the Stage A model's (the author's
"same quality" rule; against Stage A, so a Stage C that degrades the whole model cannot hide it). The gate passes if
any run passes; the passing run with the most LOCAL+FOCUS is named. Last line: GATE PASS <run> or GATE FAIL: <reasons>.
"""

import json
import sys
from pathlib import Path

MAX_MODE_SHARE = 0.9
MIN_LOCAL_FOCUS = 0.3
MAX_LOSS_RATIO = 1.01
NAMES = ("LOCAL", "FOCUS", "GLOBAL", "FULL")


def gate(evals: dict[str, dict], ref: float) -> tuple[bool, list[str]]:
    """Run name -> final eval record; ref = Stage A's val loss. Returns the verdict, one line per run, then the verdict."""
    lines, passing = [], {}
    for name, ev in sorted(evals.items()):
        hist = ev["mode_hist"]
        share = [h / sum(hist) for h in hist]
        cheap = share[0] + share[1]
        loss = ev["val_loss_plan"] / ref - 1
        top = max(range(4), key=share.__getitem__)
        fails = []
        if share[top] > MAX_MODE_SHARE:
            fails.append(f"{NAMES[top]} {share[top]:.0%} > {MAX_MODE_SHARE:.0%}")
        if cheap < MIN_LOCAL_FOCUS:
            fails.append(f"LOCAL+FOCUS {cheap:.0%} < {MIN_LOCAL_FOCUS:.0%}")
        if loss > MAX_LOSS_RATIO - 1 + 1e-9:
            fails.append(f"loss {loss:+.1%} > +{MAX_LOSS_RATIO - 1:.0%}")
        if not fails:
            passing[name] = cheap
        lines.append(f"{name}: " + ("; ".join(fails) if fails else
                     f"pass (LOCAL+FOCUS {cheap:.0%}, loss {loss:+.1%}, kv_frac {ev.get('kv_frac', float('nan')):.3f})"))
    if passing:
        lines.append(f"GATE PASS {max(passing, key=passing.get)}")
    else:
        lines.append("GATE FAIL: " + " | ".join(lines))
    return bool(passing), lines


def final_eval(run: Path) -> dict:
    recs = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines() if line.strip()]
    return [r for r in recs if r["event"] == "eval"][-1]


def main(argv=None) -> int:
    a, *runs = [Path(p) for p in (sys.argv[1:] if argv is None else argv)]
    ref = final_eval(a)["val_loss"]
    evals = {r.name: final_eval(r) for r in runs}
    print(json.dumps({"run": a.name, "val_loss": ref}))
    for name, ev in sorted(evals.items()):
        print(json.dumps({"run": name, **{k: ev[k] for k in ("val_loss", "val_loss_plan", "mode_hist", "kv_frac")}}))
    ok, lines = gate(evals, ref)
    print("\n".join(lines), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
