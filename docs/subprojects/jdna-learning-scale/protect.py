"""Test 11 (SPEC_DEPTH.md): does a stored pair survive single cues if full-speed change needs two recent partner spikes?

The small model of test 10 (14 levels, 0.45 nS, 167 pA). Everything not named here is taken from surrogate.py.

usage: protect.py run ARM SEED --out OUT.json      ARM: protected | present | unpaired | untrained
       protect.py verdict OUT.json ... --out OUT.json
"""
from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import depth
import surrogate as su

SEEDS, CUES = tuple(range(83, 95)), 400
PRE, SLOW = 1.0, 0.001  # below this partner trace a byte moves at the rate SLOW instead of h
NEW, OLD = dict(su.GATED, ap=0.1 * 4 / 255), su.GATED  # ceiling 4 bytes, ceiling 5 bytes
ARMS = {  # rule, protected, cues of a round, rounds, single cues afterwards
    "protected": (NEW, True, su.PAIRED, 60, CUES),
    "present": (OLD, False, su.PAIRED, 60, CUES),
    "unpaired": (NEW, True, su.ALONE, 60, CUES),
    "untrained": (NEW, True, su.PAIRED, 0, 0),
}
OTHER = (12, 0, 1, 0, 2, 0)  # C+D, A, B: a second pair, learned after everything else (reported only)


def library(folder: str, protected: bool):
    code, line = (su.HERE / "surrogate.c").read_text(), "if(h>0) d-=h*W[f];"
    assert code.count(line) == 1
    if protected:
        code = code.replace(line, f"if(h>0){{ d-=h*W[f]; if(x[ipre[e]]<{PRE}f) d*={SLOW}f/h; }}")
    (Path(folder) / "rule.c").write_text(code)
    so = Path(folder) / "rule.so"
    subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", str(so), str(Path(folder) / "rule.c"), "-lm"], check=True)
    return ctypes.CDLL(str(so))


def run(arm: str, seed: int) -> dict:
    su.DEPTH, commits = depth.DEPTH, depth.source()
    rule, protected, cues, rounds, single = ARMS[arm]
    with tempfile.TemporaryDirectory() as folder:
        net = su.Net(library(folder, protected), seed, rule, *depth.NEW)

        def read(st, name):
            r = dict(net.bytes(st), **su.probe(net, st, 21000 + seed))
            print(arm, seed, name, {k: round(v, 3) for k, v in r.items()}, flush=True)
            return r

        def train(st, codes, n):
            return net.go(st, [c for q in codes for c in [q] * 10] * n, True)[0]

        def rest(st, s):
            return net.go(st, [0] * su.TICK * s, True)[0]

        st = train(net.go(net.init(), [0] * 120, True)[0], cues, rounds)
        st = rest(st, 1)
        out = dict(arm=arm, seed=seed, rule=rule, protected=protected, rounds=rounds, single=single, depth=su.DEPTH, trained=read(st, "trained"), after=[])
        # single cues to A, B, C and D in random order, equally many, one every 600 ms
        rng = np.random.default_rng(23000 + seed)
        order = [int(cue) for n in ((100, single - 100) if single else ()) for cue in rng.permutation([1, 2, 4, 8] * (n // 4))]
        if order:
            st = net.go(st, [q for cue in order for q in [0] * 110 + [cue] * 10], True)[0]
        last = 0
        for t in su.TIMES:
            st, last = rest(st, t - last), t
            out["after"].append(dict(s=t, **read(st, f"{t} s after {single} single cues")))
        if arm == "protected":
            out["second_pair"] = read(rest(train(st, OTHER, 60), 1), "after a second pair")
    assert depth.source() == commits, "the code changed during the run"
    return dict(out, source=commits)


def verdict(runs: list) -> dict:
    assert len({(r["arm"], r["seed"]) for r in runs}) == len(runs), "a network is given twice"
    assert all(r["seed"] in SEEDS and r["depth"] == depth.DEPTH and (r["rule"], r["protected"], r["single"]) == (ARMS[r["arm"]][0], ARMS[r["arm"]][1], ARMS[r["arm"]][4]) for r in runs), "a run of another test"
    assert len({json.dumps(r["source"], sort_keys=True) for r in runs}) == 1, "runs of different commits"
    by = {a: {r["seed"]: r for r in runs if r["arm"] == a} for a in ARMS}
    missing = [(a, s) for a in ARMS for s in SEEDS if s not in by[a]]
    if missing:
        return dict(verdict="no verdict", missing=missing)

    def mean(r, k):
        return float(np.mean([q[k] for q in r["after"]]))

    def kept(r):
        return r["after"][0]["A_B"] / r["trained"]["A_B"]

    def burst(r):
        return r["trained"]["sd"] > 1.0 or not su.quiet(r)

    misses = {}
    for s in SEEDS:
        r = by["protected"][s]
        m = su.failed(r, mean(by["untrained"][s], "B"))
        m += ["sd after training"] if r["trained"]["sd"] > 1.0 else []
        m += ["kept"] if kept(r) < 0.7 else []
        m += ["C-D"] if any(q["C_D"] > r["trained"]["A_B"] / 4 for q in r["after"]) else []
        misses[s] = m
    bursts = [(a, s) for a in ("protected", "unpaired") for s in SEEDS if burst(by[a][s])]
    learned = [s for s in SEEDS if any(q[k] > by["protected"][s]["trained"]["A_B"] / 4 for q in (by["unpaired"][s]["trained"], *by["unpaired"][s]["after"]) for k in ("A_B", "into_B"))
               or mean(by["unpaired"][s], "B") > mean(by["protected"][s], "B") / 2]
    lost = [s for s in SEEDS if kept(by["present"][s]) <= 0.5]
    passed = sum(not m for m in misses.values())
    if passed <= 6 or len(bursts) >= 3:
        label = "refuted"
    elif learned or len(lost) < 10:
        label = "no verdict"
    else:
        label = "supported" if passed >= 10 and not bursts else "undetermined"
    return dict(verdict=label, passed=passed, of=len(SEEDS), missed=misses, burst=bursts, unpaired_that_learned=learned, present_rule_loses=lost,
                kept={a: {s: kept(by[a][s]) for s in SEEDS} for a in ("protected", "present")}, B={a: {s: mean(by[a][s], "B") for s in SEEDS} for a in ARMS},
                second_pair_learned=[s for s in SEEDS if by["protected"][s]["second_pair"]["C_D"] > 2.0])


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
