"""Test 13 (SPEC_DEPTH.md): 14 levels with 57 learned inputs per cell and level, each 1/57 as strong, in the small model.

The network class of surrogate.py is taken over with K inputs per level instead of one; everything else that differs from test 10
is in the genome (genomes/HK57.json) and in the ceiling of the rule.

usage: many.py run ARM SEED --out OUT.json [--inputs K]      ARM: paired | unpaired | untrained | even
       many.py verdict OUT.json ... --out OUT.json
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

import depth
import surrogate as su

DEPTH, INPUTS, CEILING, SEEDS = 14, 57, 5.5, tuple(range(101, 113))
MOST = 64  # inputs of one placeholder connection
RULE = dict(su.GATED, ap=0.1 * CEILING / 255)
DRIVE = (0.45, 167.0)  # E->PV nS, PV current pA
ARMS = {
    "paired": (RULE, su.PAIRED, 60, DRIVE),
    "unpaired": (RULE, su.ALONE, 60, DRIVE),
    "untrained": (RULE, su.PAIRED, 0, DRIVE),
    "even": (RULE, su.PAIRED, 60, DRIVE),  # every PV cell gets the same current
}
SPREAD = {"paired": 0.25, "unpaired": 0.25, "untrained": 0.25, "even": 0.0}
PATCH = (
    ("extra = np.flatnonzero(conn == 3)", "extra = np.flatnonzero(conn >= 3)"),
    ("for c in range(DEPTH - TREE):", "for c in range((DEPTH - TREE) * K):"),
    ("o = by_post[c :: DEPTH - TREE]", "o = by_post[c :: (DEPTH - TREE) * K]"),
    ("level[o] = TREE - 1 + c\n", "level[o] = TREE - 1 + c // K\n"),
    ("np.where(np.isin(conn, (0, 3)), 5 + 5 * level", "np.where((conn == 0) | (conn >= 3), 5 + 5 * level"),
    ("plastic = np.isin(conn, (0, 3))", "plastic = (conn == 0) | (conn >= 3)"),
)


def compact(k: int, spread: float) -> dict:
    """The genome with k inputs per cell and level; at 57 it is genomes/HK57.json but for the depth and the seed."""
    raw = json.loads((su.HERE / "genomes" / "H.json").read_text())
    learned, _, onto_pv = raw["conns"]
    learned.update(k0=k, w_max_nS=learned["w_max_nS"] / k, weight_nS=learned["weight_nS"] / k)
    onto_pv["weight_nS"], raw["module"][1]["i_ext_pA"] = DRIVE
    raw["module"][1]["i_jitter"] = spread
    return raw


def prepare(k: int, spread: float) -> None:
    """Give surrogate.py the genome and the network class with k inputs per level."""
    def genome(seed, e_pv, pv_pA):
        assert (e_pv, pv_pA) == DRIVE
        raw = compact(k, spread)
        left = (DEPTH - su.TREE) * k
        while left:
            raw["conns"].append(dict(raw["conns"][0], k0=min(left, MOST), rho=0))
            left -= min(left, MOST)
        return su.fj.FractalGenome.from_dict({**raw, "d": su.TREE, "seed": seed})

    text = Path(su.__file__).read_text()
    text = text[text.index("class Net:"):text.index("def probe(")]
    for old, new in PATCH:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    su.DEPTH, su.K, su.ARMS, su.genome = DEPTH, k, ARMS, genome
    exec(compile(text, "Net of many.py", "exec"), su.__dict__)


def run(arm: str, seed: int, k: int) -> dict:
    commits = depth.source()
    stored = json.loads((su.HERE / "genomes" / "HK57.json").read_text())
    same = {**compact(57, 0.25), "name": "HK57", "a_plus": RULE["ap"], "instar_rate": RULE["h"], "instar_gate": RULE["gate"]}
    assert stored == same, "genomes/HK57.json is not the genome of this test"
    prepare(k, SPREAD[arm])
    with tempfile.TemporaryDirectory() as folder:
        lib = su.library(folder)
        count = np.bincount(su.Net(lib, seed, RULE, *DRIVE).level)
        assert len(count) == DEPTH + 1 and set(count.tolist()) == {4608 * k}, count
        out = su.simulate(lib, arm, seed)
    assert depth.source() == commits, "the code changed during the run"
    return dict(out, depth=DEPTH, inputs=k, pv_pA=DRIVE[1], spread=SPREAD[arm], source=commits)


def verdict(runs: list) -> dict:
    assert len({(r["arm"], r["seed"]) for r in runs}) == len(runs), "a network is given twice"
    for r in runs:
        same = (r["depth"], r["inputs"], r["spread"], r["e_pv"], r["pv_pA"]) == (DEPTH, INPUTS, SPREAD[r["arm"]], *DRIVE)
        assert same and r["rule"] == RULE and r["seed"] in SEEDS, "a run of another test"
    assert len({json.dumps(r["source"], sort_keys=True) for r in runs}) == 1, "runs of different commits"
    by = {a: {r["seed"]: r for r in runs if r["arm"] == a} for a in ARMS}
    missing = [(a, s) for a in ARMS for s in SEEDS if s not in by[a]]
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
    even = [s for s in SEEDS if not su.quiet(by["even"][s])]
    return dict(verdict=label, passed=passed, of=len(SEEDS), missed=misses, burst=burst, unpaired_that_learned=learned, B_before=before,
                B={s: mean(by["paired"][s], "B") for s in SEEDS}, even_bursts=even, spread_shown_needed=len(even) >= 10,
                even_bursts_at_32_s=[s for s in SEEDS if by["even"][s]["after"][-1]["sd"] > 1.0])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("run", "verdict"))
    p.add_argument("what", nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--inputs", type=int, default=INPUTS, help="another number is only for repeating exploratory runs")
    a = p.parse_args()
    if a.mode == "run":
        out = run(a.what[0], int(a.what[1]), a.inputs)
    else:
        runs = [json.loads(Path(f).read_text()) for f in a.what]
        out = verdict(runs)
        print(json.dumps(out, indent=1))
        out["runs"] = runs
    a.out.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
