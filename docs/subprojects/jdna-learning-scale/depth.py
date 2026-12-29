"""Test 10 (SPEC_DEPTH.md): the rule with a resting weight in the small model that carries the learned input of 14 levels.

Everything but the depth, the inhibition and the seeds is taken from surrogate.py (tests 7 and 8).

usage: depth.py run ARM SEED --out OUT.json      ARM: paired | unpaired | untrained | weaker
       depth.py verdict OUT.json ... --out OUT.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import surrogate as su

DEPTH, SEEDS = 14, tuple(range(71, 83))
NEW, OLD = (0.45, 167.0), (0.3, 173.0)  # E->PV nS, PV current pA
ARMS = {
    "paired": (su.GATED, su.PAIRED, 60, NEW),
    "unpaired": (su.GATED, su.ALONE, 60, NEW),
    "untrained": (su.GATED, su.PAIRED, 0, NEW),
    "weaker": (su.GATED, su.PAIRED, 60, OLD),  # the inhibition of tests 7 to 9
}


def source() -> dict:
    """Commit of this study and of the simulator; no file in either may differ from its commit."""
    out = {}
    for name, folder in (("study", su.HERE), ("jaxfne", Path(su.fj.__file__).resolve().parent)):
        git = lambda *a: subprocess.run(["git", "-C", str(folder), *a], capture_output=True, text=True, check=True).stdout.strip()
        assert not git("status", "--porcelain", "--untracked-files=no"), f"uncommitted changes: {name}"
        out[name] = git("rev-parse", "HEAD")
    return out


def run(arm: str, seed: int) -> dict:
    su.DEPTH, su.ARMS, commits = DEPTH, ARMS, source()
    with tempfile.TemporaryDirectory() as folder:
        out = su.simulate(su.library(folder), arm, seed)
    assert source() == commits, "the code changed during the run"
    return dict(out, depth=DEPTH, pv_pA=ARMS[arm][3][1], source=commits)


def verdict(runs: list) -> dict:
    assert len({(r["arm"], r["seed"]) for r in runs}) == len(runs), "a network is given twice"
    assert all(r["depth"] == DEPTH and (r["e_pv"], r["pv_pA"]) == ARMS[r["arm"]][3] for r in runs), "a run of another test"
    assert len({json.dumps(r["source"], sort_keys=True) for r in runs}) == 1, "runs of different commits"
    by = {a: {r["seed"]: r for r in runs if r["arm"] == a} for a in ARMS}
    missing = [(a, s) for a in ARMS for s in SEEDS if s not in by[a]]
    assert not [(r["arm"], r["seed"]) for r in runs if r["seed"] not in SEEDS], "a seed of another test"
    if missing:
        return dict(verdict="no verdict", missing=missing)

    def mean(r, k):
        return float(np.mean([q[k] for q in r["after"]]))

    before = {s: mean(by["untrained"][s], "B") for s in SEEDS}
    misses = {s: su.failed(by["paired"][s], before[s]) for s in SEEDS}
    burst = [(a, s) for a in ("paired", "unpaired") for s in SEEDS if not su.quiet(by[a][s])]
    learned = []  # unpaired networks that hold or recall the pair
    for s in SEEDS:
        p, u = by["paired"][s], by["unpaired"][s]
        most = p["after"][0]["A_B"] / 4
        if any(q["A_B"] > most or q["into_B"] > most for q in u["after"]) or mean(u, "B") > mean(p, "B") / 2:
            learned.append(s)
    passed = sum(not m for m in misses.values())
    if passed <= 6 or len(burst) >= 3:
        label = "refuted"
    elif learned:
        label = "no verdict"
    else:
        label = "supported" if passed >= 10 and not burst else "undetermined"
    weaker = [s for s in SEEDS if not su.quiet(by["weaker"][s])]
    return dict(verdict=label, passed=passed, of=len(SEEDS), missed=misses, burst=burst, unpaired_that_learned=learned, B_before=before,
                B={s: mean(by["paired"][s], "B") for s in SEEDS}, weaker_bursts=weaker, inhibition_shown_needed=len(weaker) >= 10,
                weaker_bursts_at_32_s=[s for s in SEEDS if by["weaker"][s]["after"][-1]["sd"] > 1.0])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("run", "verdict"))
    p.add_argument("what", nargs="+")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.mode == "run":
        out = run(a.what[0], int(a.what[1]))
    else:
        runs = [json.loads(Path(f).read_text()) for f in a.what]
        out = verdict(runs)
        print(json.dumps(out, indent=1))
        out["runs"] = runs
    a.out.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
