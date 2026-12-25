"""Stage 0: which transition probability does each local rule store? Rules and limits: ../SPEC.md.

Usage: python rule_check.py OUT.json
"""

import json
import sys

import numpy as np

A, B, C, D, E, F, G, H = range(8)
CONVERGENT = [(A, D), (B, D), (C, D)]
DIVERGENT = [(E, F), (E, G), (E, H)]
CELLS, ITEM_MS, GAP_MS, RATE_HZ = 10, 50, 200, 100.0
TAU_MS, STEP, GATE, CAP = 20.0, 0.02, 0.2, 1.0
PAIR_PLUS, PAIR_MINUS = 0.002, 0.0021  # kernel defaults
TRIALS, SEEDS = 1200, range(1, 11)
RULES = ("pair", "target", "source")


def simulate(seed: int, permuted: bool) -> dict[str, np.ndarray]:
    """Mean weight [source group, target group] of each rule after the stream."""
    rng = np.random.default_rng(seed)
    links = np.array(CONVERGENT + DIVERGENT)
    trials = links[rng.permutation(np.repeat(np.arange(6), TRIALS // 6))]
    if permuted:
        trials[:, 1] = rng.permutation(trials[:, 1])
    n = 8 * CELLS
    x = np.zeros(n)
    w = {rule: np.zeros((n, n)) for rule in RULES}
    decay = np.exp(-1.0 / TAU_MS)
    for trial in trials:
        for group in trial:
            for _ in range(ITEM_MS):
                x *= decay
                fired = group * CELLS + np.flatnonzero(rng.random(CELLS) < RATE_HZ / 1000)
                if fired.size:
                    gated = fired[x[fired] >= GATE]
                    trace = np.minimum(x, CAP)[:, None]
                    p, t, s = w["pair"], w["target"], w["source"]
                    p[fired] = np.clip(p[fired] - PAIR_MINUS * x, 0, 1)
                    p[:, fired] = np.clip(p[:, fired] + PAIR_PLUS * x[:, None], 0, 1)
                    t[:, gated] = np.clip(t[:, gated] + STEP * (trace - t[:, gated]), 0, 1)
                    s[gated] *= 1 - STEP
                    s[:, gated] = np.clip(s[:, gated] + STEP * trace, 0, 1)
                    x[fired] += 1
        x *= decay**GAP_MS
    return {r: m.reshape(8, CELLS, 8, CELLS).mean(axis=(1, 3)) for r, m in w.items()}


def measure(m: np.ndarray) -> dict[str, float]:
    conv = float(np.mean([m[l] for l in CONVERGENT]))
    div = float(np.mean([m[l] for l in DIVERGENT]))
    return {"convergent": conv, "divergent": div, "R": conv / div, "S": conv - float(m[E, D])}


def main(out: str) -> None:
    runs = [
        {"seed": s, "permuted": p, "rule": r, **measure(m)}
        for s in SEEDS
        for p in (False, True)
        for r, m in simulate(s, p).items()
    ]
    limits = {"pair": (0.8, 1.25), "target": (0.0, 0.5), "source": (2.0, np.inf)}
    checks = {}
    for r in RULES:
        ordered = [q for q in runs if q["rule"] == r and not q["permuted"]]
        checks[f"R {r}"] = all(limits[r][0] <= q["R"] <= limits[r][1] for q in ordered)
        if r != "pair":
            control = [q for q in runs if q["rule"] == r and q["permuted"]]
            checks[f"S ordered {r}"] = all(q["S"] > 0.1 for q in ordered)
            checks[f"S permuted {r}"] = all(abs(q["S"]) <= 0.1 for q in control)
    verdict = "confirmed" if all(checks.values()) else "not confirmed"
    with open(out, "w") as fh:
        json.dump({"verdict": verdict, "checks": checks, "runs": runs}, fh, indent=1)
    for r in RULES:
        for p in (False, True):
            q = [z for z in runs if z["rule"] == r and z["permuted"] == p]
            row = {k: [round(f([z[k] for z in q]), 3) for f in (min, np.mean, max)] for k in ("convergent", "divergent", "R", "S")}
            print(r, "permuted" if p else "ordered", row)
    print(checks, verdict)


if __name__ == "__main__":
    main(sys.argv[1])
