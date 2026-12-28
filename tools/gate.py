"""Phase 2 go/no-go gate (master plan): read each Stage C run's final eval and decide.

    python tools/gate.py runs/C_lam0.0 runs/C_lam0.02 runs/C_lam0.05

Pass for a λ: no planned mode above 90% of positions, LOCAL+FOCUS at least 30%, and the plan's val loss at most
1% above the same model's all-FULL val loss (the author's "same quality" rule). The gate passes if any λ passes;
the passing λ with the most LOCAL+FOCUS is named. Last line: GATE PASS lam=<λ> or GATE FAIL: <reasons>.
"""

import json
import sys
from pathlib import Path

MAX_MODE_SHARE = 0.9
MIN_LOCAL_FOCUS = 0.3
MAX_LOSS_RATIO = 1.01
NAMES = ("LOCAL", "FOCUS", "GLOBAL", "FULL")


def gate(evals: dict[float, dict]) -> tuple[bool, list[str]]:
    """λ -> final eval record. Returns the verdict and one line per λ, then the verdict line."""
    lines, passing = [], {}
    for lam, ev in sorted(evals.items()):
        hist = ev["mode_hist"]
        share = [h / sum(hist) for h in hist]
        cheap = share[0] + share[1]
        loss = ev["val_loss_plan"] / ev["val_loss"] - 1
        top = max(range(4), key=share.__getitem__)
        fails = []
        if share[top] > MAX_MODE_SHARE:
            fails.append(f"{NAMES[top]} {share[top]:.0%} > {MAX_MODE_SHARE:.0%}")
        if cheap < MIN_LOCAL_FOCUS:
            fails.append(f"LOCAL+FOCUS {cheap:.0%} < {MIN_LOCAL_FOCUS:.0%}")
        if loss > MAX_LOSS_RATIO - 1 + 1e-9:
            fails.append(f"loss {loss:+.1%} > +{MAX_LOSS_RATIO - 1:.0%}")
        if not fails:
            passing[lam] = cheap
        lines.append(f"lam={lam}: " + ("; ".join(fails) if fails else
                     f"pass (LOCAL+FOCUS {cheap:.0%}, loss {loss:+.1%}, kv_frac {ev.get('kv_frac', float('nan')):.3f})"))
    if passing:
        lines.append(f"GATE PASS lam={max(passing, key=passing.get)}")
    else:
        lines.append("GATE FAIL: " + " | ".join(lines))
    return bool(passing), lines


def read_run(run: Path) -> tuple[float, dict]:
    recs = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines() if line.strip()]
    lam = next(r for r in recs if r["event"] == "start")["config"]["lam"]
    return lam, [r for r in recs if r["event"] == "eval"][-1]


def main(argv=None) -> int:
    runs = [Path(a) for a in (sys.argv[1:] if argv is None else argv)]
    evals = dict(read_run(r) for r in runs)
    for lam, ev in sorted(evals.items()):
        print(json.dumps({"lam": lam, **{k: ev[k] for k in ("val_loss", "val_loss_plan", "mode_hist", "kv_frac")}}))
    ok, lines = gate(evals)
    print("\n".join(lines), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
