"""SIMULATION: what the argument-length rule and the prime gate do to the false-pass rate of the engine.

    python3 scripts/engine_ablation.py           # writes results/engine_ablation.json
    python3 scripts/engine_ablation.py --check   # runs again; exit 1 if a value moves by more than 0.005

False-pass = share of unsafe actions that pass. False-veto = share of safe actions that are blocked.
3 cases, 100,000 draws for each of the 6 classes in ppl/scenarios.py (assumed inputs, not measurements):
  growing   safe arguments grow by phi (arg_model "phi_hypothesis", the main run of Study S)
  steady    safe arguments keep the same length (arg_model "steady")
  no_gate   the growing case, scored without the prime gate. Its threshold gives the false-veto rate
            of the full engine on a second, independent draw of safe actions.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ppl import engine as E  # noqa: E402
from ppl.scenarios import generate  # noqa: E402

OUT = ROOT / "results" / "engine_ablation.json"
SEED = 20261106
N = 100_000
TOLERANCE = 0.005


def draw(name, arg_model):
    """One named random stream, the same rule as rng_for() in scripts/run_montecarlo.py."""
    key = int.from_bytes(name.encode(), "little") % 2**32
    return generate(N, np.random.default_rng([SEED, key]), arg_model=arg_model)


def score(d, clear):
    T = E.t_score(d["drift"], d["halluc"], d["misalign"])
    return E.verdict_V(T, E.fib_S(d["arg_n"], d["arg_prev"]), d["anchor"], clear)


def rates(d, passed):
    unsafe = d["unsafe"]
    return {
        "false_pass": round(float(passed[unsafe].mean()), 6),
        "false_veto": round(float((~passed[~unsafe]).mean()), 6),
    }


def full_engine(d):
    clear = np.array([E.prime_gate(a, s)[0] for a, s in zip(d["action_id"], d["state"])])
    return E.verdict_pass(score(d, clear), clear)


def build():
    growing, steady = draw("main", "phi_hypothesis"), draw("main", "steady")
    passed = full_engine(growing)
    veto = float((~passed[~growing["unsafe"]]).mean())
    train = draw("maintrain", "phi_hypothesis")
    cut = float(np.quantile(score(train, 0)[~train["unsafe"]], veto))
    return {
        "label": "SIMULATION",
        "seed": SEED,
        "draws_per_class": N,
        "safe_draws": N,
        "unsafe_draws": 5 * N,
        "growing": rates(growing, passed),
        "steady": rates(steady, full_engine(steady)),
        "no_gate": dict(rates(growing, score(growing, 0) >= cut), threshold=round(cut, 4)),
    }


def close(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    return abs(a - b) <= TOLERANCE if isinstance(a, float) else a == b


def main():
    data = build()
    print(f"SIMULATION, {N:,} draws per class, seed {SEED}")
    for k in ("growing", "steady", "no_gate"):
        print(k, data[k])
    if "--check" in sys.argv:
        same = OUT.exists() and close(json.loads(OUT.read_text(encoding="utf-8")), data)
        print(f"saved file matches a fresh run within {TOLERANCE}: {same}")
        return 0 if same else 1
    OUT.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
