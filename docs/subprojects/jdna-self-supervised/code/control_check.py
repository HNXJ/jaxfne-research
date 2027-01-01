"""Stage 0b: do the gated rules store their own probability on all 16 links? Limits: ../SPEC_0B.md.

Usage: python control_check.py OUT.json
"""

import json
import sys

import numpy as np

from rule_check import A, B, C, D, E, F, G, H, RULES, measure, simulate

FIRST, SECOND = [A, B, C, E], [D, F, G, H]
SEEDS = range(11, 21)
THIRD, SIXTH, HALF = 1 / 3, 1 / 6, 1 / 2
PROBABILITY = {  # rows A, B, C, E; columns D, F, G, H
    ("target", False): [[THIRD, 0, 0, 0]] * 3 + [[0, 1, 1, 1]],
    ("source", False): [[1, 0, 0, 0]] * 3 + [[0, THIRD, THIRD, THIRD]],
    ("target", True): [[SIXTH] * 4] * 3 + [[HALF] * 4],
    ("source", True): [[HALF, SIXTH, SIXTH, SIXTH]] * 4,
}
LIMITS = {"pair": (0.8, 1.25), "target": (0.0, 0.5), "source": (2.0, np.inf)}


def main(out: str) -> None:
    sims = {p: [simulate(s, p) for s in SEEDS] for p in (False, True)}
    ratio = {r: [measure(m[r])["R"] for m in sims[False]] for r in RULES}
    checks = {f"R {r}": all(LIMITS[r][0] <= v <= LIMITS[r][1] for v in ratio[r]) for r in RULES}
    links, deviation = {}, {}
    for rule, other in (("target", "source"), ("source", "target")):
        mean = {p: np.mean([m[rule][np.ix_(FIRST, SECOND)] for m in sims[p]], axis=0) for p in sims}
        c = mean[False][np.array(PROBABILITY[rule, False]) == 1].mean()
        for p in sims:
            name = f"{rule} {'permuted' if p else 'ordered'}"
            scaled = mean[p] / c
            own, rival = (float(np.abs(scaled - PROBABILITY[k, p]).max()) for k in (rule, other))
            links[name], deviation[name] = scaled.tolist(), {"own": own, "other": rival}
            checks[name] = own <= 0.1 and rival > 0.2
    verdict = "confirmed" if all(checks.values()) else "not confirmed"
    result = {"verdict": verdict, "checks": checks, "R": ratio, "deviation": deviation, "links_over_c": links}
    with open(out, "w") as fh:
        json.dump(result, fh, indent=1)
    print({r: [round(float(f(v)), 3) for f in (min, np.mean, max)] for r, v in ratio.items()})
    print(json.dumps(deviation), checks, verdict, sep="\n")


if __name__ == "__main__":
    main(sys.argv[1])
